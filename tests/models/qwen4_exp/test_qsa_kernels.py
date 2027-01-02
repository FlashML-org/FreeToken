"""The modified and original QSA Triton kernels against pure-torch references.

Only kernels FreeToken changed or wrote get unit tests: the block scoring (strided grid, checked through the expansion chain against the vLLM reference semantics), the fused prepare (against a torch transcription of the unfused ops it replaced), the index-write plan (against the torch plan it replaced) and the block selection (radix top-k fused with the expansion, checked against a torch reference with the fallback path's tie rule). attend.py is vendored from vLLM and is covered by the backend and e2e tests. attend_union.py (prefill rows sharing their K/V loads) is checked against a torch reference of per-row attention.
``_qsa_mqa_paged_reference`` / ``_qsa_relative_topk_reference`` / ``_expand_qsa_indices_reference``
are transcribed from ``vllm/tests/test_qsa_reference.py`` (Apache-2.0).
"""

from __future__ import annotations

import functools
import math

import pytest
import torch
import triton
import triton.language as tl

from freetoken.kernel.triton.qsa.score import _e4m3_operand

from .common import Fixture, requires_cuda, parsed_config

PAGE_SIZE = 64
RATIO = 4
BUDGET = 2048
INDEX_DIM = 128
CMP_PAGE = PAGE_SIZE // RATIO
# Score error bounds, as fractions of sum_h |q_h| . |k| / sqrt(d); relu is 1-Lipschitz, so a dot error bound is a score error bound.
# fp32 sums of <= 128 exact products in the kernel and in the reference, plus the head sum: 2 * (128 + 8) * 2^-24 < 2^-15.
FP32_DOT_ERROR = 2.0**-15
# The sm_89 e4m3 MMA aligns each 32-product k step and the running sum to the largest term and truncates to 13 fraction bits, so each of the 33 terms loses < 2^-13 of the largest.
# These errors mostly cancel: on random K = 32..256 dots the total stayed below 1.4e-3 x sum |q_i k_i| (exponents spread over 2^-6..2^6; 3.5e-4 x for normal values), under 2^-9 = 16 x 2^-13.
FP8_DOT_ERROR = 2.0**-9


@triton.jit
def e4m3_dot_kernel(a_ptr, b_ptr, out_ptr, M: tl.constexpr, N: tl.constexpr, K: tl.constexpr):
    m, n, k = tl.arange(0, M), tl.arange(0, N), tl.arange(0, K)
    a = _e4m3_operand(tl.load(a_ptr + m[:, None] * K + k[None, :]))
    b = _e4m3_operand(tl.load(b_ptr + k[:, None] * N + n[None, :]))
    tl.store(out_ptr + m[:, None] * N + n[None, :], tl.dot(a, b, out_dtype=tl.float32))


@functools.cache
def fp8_score_dot_is_exact() -> bool:
    """Whether the score kernel's e4m3 dot, in its tile shape and warp count, sums to fp32 accuracy on this GPU."""
    generator = torch.Generator(device="cuda").manual_seed(0)
    a = torch.randn(64, INDEX_DIM, device="cuda", generator=generator).to(torch.float8_e4m3fn)
    b = torch.randn(INDEX_DIM, 16, device="cuda", generator=generator).to(torch.float8_e4m3fn)
    out = torch.empty(64, 16, device="cuda")
    e4m3_dot_kernel[(1,)](a.view(torch.uint8), b.view(torch.uint8), out, 64, 16, INDEX_DIM, num_warps=2)
    exact = a.double() @ b.double()
    return bool(((out.double() - exact).abs() <= FP32_DOT_ERROR * (a.double().abs() @ b.double().abs())).all())


# --------------------------------------------------------------------------------------
# vLLM pure-torch references (tests/test_qsa_reference.py:87-227)
# --------------------------------------------------------------------------------------


def _qsa_mqa_paged_reference(q, k_cache, page_table, token_to_req, visible_lengths):
    pages = page_table.index_select(0, token_to_req.long()).long()
    keys = k_cache[pages, :, 0, :].flatten(1, 2)
    scores = torch.einsum("rhd,rnd->rnh", q.float(), keys.float())
    logits = torch.relu(scores).sum(dim=-1) / math.sqrt(q.shape[-1])
    positions = torch.arange(keys.shape[1], device=q.device).unsqueeze(0)
    return logits.masked_fill(positions >= visible_lengths.unsqueeze(1), -torch.inf)


def _qsa_relative_topk_reference(logits, row_starts, row_ends, topk):
    output = torch.full((logits.shape[0], topk), -1, dtype=torch.int32, device=logits.device)
    for row in range(logits.shape[0]):
        start = int(row_starts[row].item())
        length = int((row_ends[row] - row_starts[row]).item())
        width = min(length, topk)
        if width:
            output[row, :width] = torch.topk(
                logits[row, start : start + length], width
            ).indices.to(torch.int32)
    return output


def _expand_qsa_indices_reference(
    block_indices, query_positions, sequence_lengths, compress_ratio, token_topk
):
    rows = block_indices.shape[0]
    block_topk = token_topk // compress_ratio
    output_width = token_topk + compress_ratio - 1
    offsets = torch.arange(compress_ratio, device=block_indices.device)
    blocks = block_indices.long()
    expanded = blocks.unsqueeze(-1) * compress_ratio + offsets
    expanded = torch.where(
        blocks.unsqueeze(-1) >= 0, expanded, torch.full_like(expanded, -1)
    ).reshape(rows, block_topk * compress_ratio)
    expanded = expanded[:, :token_topk]
    expanded = torch.where(
        (expanded >= 0) & (expanded < sequence_lengths.unsqueeze(1)),
        expanded,
        torch.full_like(expanded, -1),
    )

    tail_offsets = torch.arange(compress_ratio - 1, device=block_indices.device)
    visible_tokens = query_positions + 1
    tail_start = visible_tokens // compress_ratio * compress_ratio
    tail = tail_start.unsqueeze(1) + tail_offsets.unsqueeze(0)
    tail_count = (visible_tokens - tail_start).unsqueeze(1)
    tail_valid = (tail_offsets.unsqueeze(0) < tail_count) & (
        tail < sequence_lengths.unsqueeze(1)
    )
    tail = torch.where(tail_valid, tail, torch.full_like(tail, -1))

    result = torch.cat((expanded, tail), dim=1)
    order = torch.arange(output_width, device=result.device).expand(rows, -1)
    sort_key = torch.where(result >= 0, order, order + output_width)
    return result.gather(1, torch.argsort(sort_key, dim=1, stable=True)).to(torch.int32)


class _Case:
    def __init__(self, **fields):
        self.__dict__.update(fields)


def _paged_case(length: int, bs: int, rows_per_req: int, seed: int, index_heads: int = 4, index_dim: int = INDEX_DIM):
    """Synthetic paged geometry: shuffled pages, the last ``rows_per_req`` queries per request."""
    device = torch.device("cuda")
    torch.manual_seed(seed)
    generator = torch.Generator(device=device).manual_seed(seed)
    pages_per_req = -(-length // PAGE_SIZE)
    total_pages = bs * pages_per_req
    block_table = (
        torch.randperm(total_pages, device=device).reshape(bs, pages_per_req).to(torch.int32)
    )
    q = torch.randn(
        bs * rows_per_req, index_heads, index_dim, device=device, dtype=torch.bfloat16,
        generator=generator,
    )
    token_to_req = torch.repeat_interleave(
        torch.arange(bs, device=device, dtype=torch.int32), rows_per_req
    )
    query_positions = torch.cat(
        [
            torch.arange(length - rows_per_req, length, device=device, dtype=torch.int32)
            for _ in range(bs)
        ]
    )
    seq_lens = torch.full((bs,), length, device=device, dtype=torch.int32)
    return _Case(
        device=device,
        generator=generator,
        length=length,
        bs=bs,
        pages_per_req=pages_per_req,
        total_pages=total_pages,
        block_table=block_table,
        q=q,
        token_to_req=token_to_req,
        query_positions=query_positions,
        seq_lens=seq_lens,
    )


def assert_near_tie_selection(blocks, expected_blocks, reference_logits, tolerance):
    """Check a selection made from inexact scores: it may differ from the exact top-k only by swaps of near-tied blocks."""
    live = blocks >= 0
    assert torch.equal(live.sum(1), (expected_blocks >= 0).sum(1))
    ordered = blocks.sort(-1).values
    assert not ((ordered[:, 1:] == ordered[:, :-1]) & (ordered[:, 1:] >= 0)).any(), "a block was selected twice"
    chosen, best = (
        reference_logits.gather(1, b.clamp_min(0).long()).masked_fill(b < 0, -math.inf).sort(-1, descending=True).values
        for b in (blocks, expected_blocks)
    )
    # The kernel takes block b over a only if r_a - r_b <= t_a + t_b, so the sorted reference scores differ by at most 2 max(t).
    band = 2 * tolerance.amax(1, keepdim=True)
    assert ((chosen - best).abs() <= band)[live.sort(-1, descending=True).values].all(), "a block outside the tie band was selected"
    kth = best.gather(1, (live.sum(1, keepdim=True) - 1).clamp_min(0))
    assert (chosen < kth).sum(1).max() <= 0.02 * (BUDGET // RATIO), "too many near-tie swaps"

@requires_cuda
@pytest.mark.parametrize("length", [20000])
@pytest.mark.parametrize("bs", [1, 3])
@pytest.mark.parametrize("torch_topk", [False, True])
@pytest.mark.parametrize("programs_per_sm", [None, 1], ids=["default-grid", "strided-grid"])
# verify rows: scored one program per row, or one program per request
@pytest.mark.parametrize("rows_per_req,grouped", [(4, False), (4, True), (3, True), (8, True), (16, True)], ids=["per-row", "grouped-4", "grouped-3", "grouped-8", "grouped-16"])
@pytest.mark.parametrize("index_fp8", [False, True], ids=["bf16-keys", "fp8-keys"])
# 16 is below the fp8 dot's minimum K of 32
@pytest.mark.parametrize("index_dim", [INDEX_DIM, 16])
def test_top_blocks_and_expansion_match_vllm_reference(length: int, bs: int, torch_topk: bool, programs_per_sm, rows_per_req: int, grouped: bool, index_fp8: bool, index_dim: int, monkeypatch):
    from freetoken.kernel.triton.qsa import expand_qsa_block_indices, qsa_mqa_paged
    from freetoken.kernel.triton.qsa import score

    if programs_per_sm is not None:
        # fewer programs than column chunks, so each program strides over several
        monkeypatch.setattr(score, "DECODE_PROGRAMS_PER_SM", programs_per_sm)

    config = parsed_config()
    fixture = Fixture(config, num_pages=4, max_running_req=2)
    case = _paged_case(length, bs, rows_per_req=rows_per_req, seed=7 * length + bs, index_dim=index_dim)
    cache = torch.randn(
        case.total_pages, CMP_PAGE, 1, index_dim, device=case.device,
        dtype=torch.bfloat16, generator=case.generator,
    )
    q = case.q
    if index_fp8:
        # e4m3 codes as the backend stores them; the reference scores their exact bf16 values
        q, cache = q.to(torch.float8_e4m3fn).view(torch.uint8), cache.to(torch.float8_e4m3fn).view(torch.uint8)
    q_ref, cache_ref = (q.view(torch.float8_e4m3fn).to(torch.bfloat16), cache.view(torch.float8_e4m3fn).to(torch.bfloat16)) if index_fp8 else (q, cache)
    rows, columns = case.q.shape[0], case.pages_per_req * CMP_PAGE
    # NaN, not empty: a freed block from an earlier case can hold the right scores for a column the kernel skipped
    logits = torch.full((rows, columns), float("nan"), dtype=torch.float32, device=case.device)
    visible = torch.empty(rows, dtype=torch.int32, device=case.device)
    qsa_mqa_paged(
        q, cache, case.block_table, case.token_to_req, case.query_positions,
        case.seq_lens, RATIO, logits, visible, rows_per_request=rows_per_req if grouped else 1,
    )
    expected_visible = torch.minimum((case.query_positions + 1) // RATIO, case.seq_lens.index_select(0, case.token_to_req.long()) // RATIO)
    assert torch.equal(visible, expected_visible)
    written = torch.arange(columns, device=case.device) < visible.unsqueeze(1)
    assert not logits[written].isnan().any(), "the score kernel left visible columns unwritten"
    blocks = torch.empty(rows, BUDGET // RATIO, dtype=torch.int32, device=case.device)
    reference_logits = _qsa_mqa_paged_reference(
        q_ref, cache_ref, case.block_table, case.token_to_req, visible
    )
    expected_blocks = _qsa_relative_topk_reference(
        reference_logits, torch.zeros_like(visible), visible, BUDGET // RATIO
    )
    row_seq_lens = case.seq_lens.index_select(0, case.token_to_req.long())
    exact = not index_fp8 or fp8_score_dot_is_exact()
    tolerance = (FP32_DOT_ERROR if exact else FP8_DOT_ERROR) * _qsa_mqa_paged_reference(
        q_ref.abs(), cache_ref.abs(), case.block_table, case.token_to_req, visible
    ).clamp_min(0)
    assert ((logits - reference_logits).abs() <= tolerance)[written].all()
    # Ties between equal scores may land on either index; the SET is what selection means.
    if torch_topk:
        fixture.backend._top_blocks(logits, visible, blocks)
        if exact:
            torch.testing.assert_close(blocks.sort(-1).values, expected_blocks.sort(-1).values)
        else:
            assert_near_tie_selection(blocks, expected_blocks, reference_logits, tolerance)
    else:
        selected = run_select(logits, case.block_table, case.token_to_req, case.query_positions, case.seq_lens, case.total_pages)
        expected_tokens = _expand_qsa_indices_reference(expected_blocks, case.query_positions, row_seq_lens, RATIO, BUDGET)
        if exact:
            torch.testing.assert_close(selected.sort(-1).values, expected_tokens.sort(-1).values)
        else:
            compressed = visible.unsqueeze(1) * RATIO
            tail, expected_tail = (torch.where(t >= compressed, t, -1).sort(-1).values for t in (selected, expected_tokens))
            assert torch.equal(tail, expected_tail), "the open group's tokens differ"
            # every selected block contributes its RATIO tokens, so its first token names it
            leads = (selected >= 0) & (selected < compressed) & (selected % RATIO == 0)
            selected_blocks = torch.where(leads, selected // RATIO, -1).sort(-1, descending=True).values[:, : BUDGET // RATIO]
            assert_near_tie_selection(selected_blocks, expected_blocks, reference_logits, tolerance)

    indices = torch.empty(rows, BUDGET + RATIO - 1, dtype=torch.int32, device=case.device)
    expand_qsa_block_indices(
        expected_blocks, case.query_positions, case.seq_lens, case.token_to_req,
        RATIO, BUDGET, indices,
    )
    expected = _expand_qsa_indices_reference(
        expected_blocks, case.query_positions, row_seq_lens, RATIO, BUDGET
    )
    torch.testing.assert_close(indices, expected)


# --------------------------------------------------------------------------------------
# Prepare (kernel/triton/qsa/prepare.py)
# --------------------------------------------------------------------------------------

PREPARE_CASES = {
    # (rows per request, first position per request, ring capacity)
    "decode-bs1": ([1], [1027], 4),
    "decode-bs4": ([1] * 4, [100, 203, 0, 4095], 4),
    "verify": ([4] * 4, [301, 64, 1022, 9], 8),
    # starts inside a group, so its first group mixes ring and raw rows; 37 rows take the qsa_store_rows ring store after the kernel
    "prefill": ([37, 1], [6, 77], 4),
    # the most rows per request the kernel's own ring store takes: groups straddle the ring while it is written
    "prefill-ring": ([5, 5, 1], [6, 13, 77], 8),
}


def norm_rope_reference(x, weight, eps, cos, sin, round_norm):
    """Zero-centered RMSNorm then NeoX rope on the first ``2 * half`` dims, fp32; cos / sin ``[rows, half]`` broadcast over heads."""
    x = x.float()
    y = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps) * (weight.float() + 1.0)
    if round_norm:
        y = y.to(torch.bfloat16).float()
    half = cos.shape[-1]
    lo, hi = y[..., :half], y[..., half : 2 * half]
    return torch.cat((lo * cos - hi * sin, hi * cos + lo * sin, y[..., 2 * half :]), dim=-1)


def index_codes_reference(x, fp8):
    x = x.to(torch.bfloat16)
    return x.float().clamp(-448, 448).to(torch.float8_e4m3fn).view(torch.uint8) if fp8 else x


def assert_within_one_step(got, want):
    """Equal up to one rounding step of the stored type (bf16 or e4m3 codes)."""
    bits = torch.int16 if got.dtype == torch.bfloat16 else torch.uint8
    diff = (got.contiguous().view(bits).int() - want.contiguous().view(bits).int()).abs()
    assert not (diff > 1).any(), f"{int((diff > 1).sum())} values off by more than one step"


@requires_cuda
@pytest.mark.parametrize("case", list(PREPARE_CASES))
@pytest.mark.parametrize("mrope", [False, True], ids=["rope", "mrope"])
@pytest.mark.parametrize("index_fp8", [False, True], ids=["bf16-index", "fp8-index"])
@pytest.mark.parametrize("kv_format", ["none", "fp8_per_token_head", "int8_per_token_head", "nvfp4"])
def test_prepare_matches_the_unfused_path(case, mrope, index_fp8, kv_format):
    """The fused prepare against a torch transcription of the unfused ops it replaced: copies, two norms, rope, store_kv, compress, index norm+rope, ring store."""
    from freetoken.kernel.triton.kv_rows import store_kv_rows
    from freetoken.kernel.triton.qsa import qsa_prepare, qsa_store_rows
    from freetoken.kvcache.format import KV_FORMATS

    lens, starts, ring_capacity = PREPARE_CASES[case]
    device, dtype = torch.device("cuda"), torch.bfloat16
    gen = torch.Generator(device=device).manual_seed(len(case) * 7 + mrope + 2 * index_fp8)
    num_q, num_kv, dim, index_heads, rotary, eps = 4, 2, 256, 4, 64, 1e-6
    rows, num_reqs, slots, max_pos = sum(lens), len(lens), 16 * 1024, 8192
    scratch_base = slots // RATIO

    def randn(*shape, scale=1.0):
        return (torch.randn(*shape, generator=gen, device=device) * scale).to(dtype)

    # page-scattered slots that keep position % page_size, as the allocator does
    pages = torch.randperm(slots // PAGE_SIZE, generator=gen, device=device)
    table_idx = torch.randperm(8, generator=gen, device=device)[:num_reqs].to(torch.int32)
    positions = torch.cat([torch.arange(s, s + n) for n, s in zip(lens, starts)]).to(device)
    token_to_req = torch.cat([torch.full((n,), r) for r, n in enumerate(lens)]).to(device, torch.int32)
    out_loc = (pages[token_to_req.long() * 4 + positions // PAGE_SIZE % 4] * PAGE_SIZE + positions % PAGE_SIZE).to(torch.int32)
    positions = positions.to(torch.int32)
    cu_seqlens = torch.tensor([0, *lens], device=device).cumsum(0).to(torch.int32)
    req_slot = table_idx.long()[token_to_req.long()]
    cmp_rows = torch.where(out_loc % RATIO == RATIO - 1, out_loc // RATIO, scratch_base + req_slot).to(torch.int32)
    ends = cu_seqlens.long()[token_to_req.long() + 1]
    row_ids = torch.arange(rows, device=device)
    ring_rows = torch.where(row_ids >= ends - ring_capacity, req_slot * ring_capacity + positions % ring_capacity, -1).to(torch.int32)

    qkv = randn(rows, 2 * (num_q + num_kv) * dim)
    index_qk = randn(rows, (index_heads + 1) * INDEX_DIM)
    index_q = index_qk[:, : index_heads * INDEX_DIM].view(rows, index_heads, INDEX_DIM)
    index_k = index_qk[:, index_heads * INDEX_DIM :]
    q_w, k_w, iq_w, ik_w = (randn(n, scale=0.2) for n in (dim, dim, INDEX_DIM, INDEX_DIM))
    cos_sin = torch.randn(max_pos, rotary, generator=gen, device=device)
    q_rope = k_rope = None
    if mrope:
        q_rope = torch.randn(rows, rotary, generator=gen, device=device)
        k_rope = torch.randn(rows, rotary, generator=gen, device=device)
    ring = randn(8, ring_capacity, INDEX_DIM)
    slab = torch.zeros(scratch_base + 8, INDEX_DIM, device=device, dtype=torch.uint8 if index_fp8 else dtype)

    fmt = KV_FORMATS[kv_format]
    elem = fmt.elem_dim(dim)
    k_cache = torch.zeros(slots, num_kv, elem, device=device, dtype=fmt.elem_tensor_dtype(dtype))
    v_cache = torch.zeros_like(k_cache)
    k_scale = v_scale = None
    if fmt.scale_dtype is not None:
        k_scale = torch.zeros(slots, num_kv, fmt.scale_dim(dim), device=device, dtype=fmt.scale_store_dtype)
        v_scale = torch.zeros_like(k_scale)

    def run(kv_name, caches):
        ring_out, slab_out = ring.clone(), slab.clone()
        q_index = torch.empty(rows, index_heads, INDEX_DIM, device=device, dtype=slab.dtype)
        store_ring = max(lens) <= ring_capacity - RATIO + 1
        q, gate = qsa_prepare(
            qkv, num_q, num_kv, q_w, k_w, eps, index_q, index_k, iq_w, ik_w, eps,
            positions, cos_sin, q_rope, k_rope, out_loc, token_to_req, cu_seqlens, table_idx,
            cmp_rows, ring_rows, ring_out, slab_out, q_index, RATIO, store_ring, kv_name, *caches,
        )
        if not store_ring:
            qsa_store_rows(ring_out, ring_rows, index_k)
        return q, gate, q_index, ring_out, slab_out

    # the post-rope K the pool's store_kv would receive, from a bf16 store
    bf16_k = torch.zeros(slots, num_kv, dim, device=device, dtype=dtype)
    run("none", (bf16_k, torch.zeros_like(bf16_k)))
    k_rows = bf16_k[out_loc.long()].view(rows, -1)
    q, gate, q_index, ring_out, slab_out = run(kv_format, (k_cache, v_cache, k_scale, v_scale))

    # main attention
    q_cs = q_rope if mrope else cos_sin[positions.long()]
    cos, sin = q_cs[:, None, : rotary // 2], q_cs[:, None, rotary // 2 :]
    qg = qkv.view(rows, num_q + num_kv, 2 * dim)[:, :num_q]
    q_ref = norm_rope_reference(qg[..., :dim], q_w, eps, cos, sin, True).to(dtype)
    kv = qkv[:, 2 * num_q * dim :].view(rows, 2, num_kv, dim)
    k_ref = norm_rope_reference(kv[:, 0], k_w, eps, cos, sin, True).to(dtype)
    v_rows = kv[:, 1].reshape(rows, -1)
    assert_within_one_step(q, q_ref)
    assert_within_one_step(k_rows, k_ref.reshape(rows, -1))
    assert torch.equal(gate, qg[..., dim:].reshape(rows, -1))
    if kv_format == "none":
        assert torch.equal(k_cache[out_loc.long()].view(rows, -1), k_rows)
        assert torch.equal(v_cache[out_loc.long()].view(rows, -1), v_rows)
    else:
        want = [torch.zeros_like(t) for t in (k_cache, v_cache, k_scale, v_scale)]
        store_kv_rows(fmt, k_rows, v_rows, out_loc, *want)
        for got, ref in zip((k_cache, v_cache, k_scale, v_scale), want):
            assert torch.equal(got, ref)

    # index queries
    iq_ref = norm_rope_reference(index_q, iq_w, eps, cos, sin, False)
    assert_within_one_step(q_index, index_codes_reference(iq_ref, index_fp8))

    # compressed keys: members before this forward come from the ring as it was before the call
    k_cs = k_rope if mrope else cos_sin[(positions.long() - RATIO + 1).clamp_min(0)]
    pooled = torch.zeros(rows, INDEX_DIM, device=device)
    for row in range(rows):
        req, pos = int(token_to_req[row]), int(positions[row])
        chunk_start = starts[req]
        acc = torch.zeros(INDEX_DIM, device=device)
        for member in range(pos - RATIO + 1, pos + 1):
            if pos < RATIO - 1:
                continue
            if member >= chunk_start:
                acc += index_k[int(cu_seqlens[req]) + member - chunk_start].float()
            else:
                acc += ring[int(table_idx[req]), member % ring_capacity].float()
        pooled[row] = (acc / RATIO).to(dtype).float()
    slab_ref = index_codes_reference(
        norm_rope_reference(pooled, ik_w, eps, k_cs[:, : rotary // 2], k_cs[:, rotary // 2 :], False), index_fp8
    )
    closing = out_loc % RATIO == RATIO - 1
    assert_within_one_step(slab_out[cmp_rows[closing].long()], slab_ref[closing])
    # an open row goes to its request's scratch row; with several open rows the writes race, so check single writers only
    single = ~closing & (torch.bincount(token_to_req[~closing].long(), minlength=num_reqs)[token_to_req.long()] == 1)
    assert_within_one_step(slab_out[cmp_rows[single].long()], slab_ref[single])

    # the ring keeps each request's last ring_capacity raw keys
    ring_ref = ring.clone()
    live = ring_rows >= 0
    ring_ref.view(-1, INDEX_DIM)[ring_rows[live].long()] = index_k[live]
    assert torch.equal(ring_out, ring_ref)


# --------------------------------------------------------------------------------------
# Index-write plan (kernel/triton/qsa/plan.py)
# --------------------------------------------------------------------------------------


def _plan_reference(out_loc, positions, token_to_req, ring_slots, cu_seqlens, ring_capacity, scratch_base, rope_positions, slot_positions, cos_sin, section_table):
    """The torch plan the kernels replaced: slab rows, ring rows and, with mrope, the q / k rope rows."""
    from freetoken.layers.rotary import mrope_cos_sin_rows

    out_loc, positions = out_loc.long(), positions.long()
    rope = None
    if rope_positions is not None:
        if rope_positions.dim() == 1:
            rope_positions = rope_positions.unsqueeze(0).expand(3, -1)
        rope_positions = rope_positions.to(torch.int32)
        slot_positions.index_copy_(0, out_loc, rope_positions.t().contiguous())
        first = slot_positions.index_select(0, out_loc - out_loc % RATIO).t()
        rope = mrope_cos_sin_rows(cos_sin, rope_positions, section_table), mrope_cos_sin_rows(cos_sin, first, section_table)
    rows = torch.arange(out_loc.numel(), device=out_loc.device)
    req = token_to_req.long()
    slots = ring_slots.long().index_select(0, req)
    cmp_rows = torch.where(out_loc % RATIO == RATIO - 1, out_loc // RATIO, scratch_base + slots)
    ends = cu_seqlens.long().index_select(0, req + 1)
    ring_rows = torch.where(rows >= ends - ring_capacity, slots * ring_capacity + positions % ring_capacity, -1)
    return cmp_rows.to(torch.int32), ring_rows.to(torch.int32), rope


@requires_cuda
@pytest.mark.parametrize(
    "lens,starts",
    [([1] * 16, [100 + 7 * i for i in range(16)]), ([4] * 16, [201 + 5 * i for i in range(16)]), ([300], [0]), ([1, 37, 4, 100], [513, 0, 62, 1000])],
    ids=["decode", "verify", "prefill", "mixed"],
)
@pytest.mark.parametrize("rope", ["none", "1d", "3d"])
def test_index_write_plan_matches_torch(lens, starts, rope):
    """Verify and prefill rows often start their group inside the same batch, so k-rope reads slot positions this forward wrote."""
    from freetoken.kernel.triton.qsa import qsa_plan_index_writes
    from freetoken.layers.rotary import build_section_table

    device = torch.device("cuda")
    torch.manual_seed(0)
    ring_capacity, scratch_base, slots, max_pos = 8, 5000, 64 * 1024, 9000
    pages = torch.randperm(slots // PAGE_SIZE)
    out_loc, positions, token_to_req = [], [], []
    for request, (length, start) in enumerate(zip(lens, starts)):
        p = torch.arange(start, start + length)
        out_loc.append(pages[request * 32 : request * 32 + 32][p // PAGE_SIZE] * PAGE_SIZE + p % PAGE_SIZE)
        positions.append(p)
        token_to_req.append(torch.full((length,), request))
    out_loc = torch.cat(out_loc).to(device)
    positions = torch.cat(positions).to(device, torch.int32)
    token_to_req = torch.cat(token_to_req).to(device, torch.int32)
    ring_slots = torch.randperm(32)[: len(lens)].to(device, torch.int32)
    cu_seqlens = torch.tensor([0, *lens]).cumsum(0).to(device, torch.int32)
    args = (out_loc, positions, token_to_req, ring_slots, cu_seqlens)
    n = out_loc.numel()
    mrope = {}
    if rope != "none":
        other_axes = torch.randint(0, max_pos, (2, n), dtype=torch.int32, device=device)
        mrope = dict(
            rope_positions=positions if rope == "1d" else torch.cat([positions[None], other_axes]),
            cos_sin=torch.randn(max_pos, 64, device=device),
            section_table=build_section_table((11, 11, 10), "interleaved").to(device),
        )
    slot_ref = torch.randint(0, max_pos, (slots, 3), dtype=torch.int32, device=device)
    slot_new = slot_ref.clone()
    cmp_ref, ring_ref, rope_ref = _plan_reference(*args, ring_capacity, scratch_base, mrope.get("rope_positions"), slot_ref, mrope.get("cos_sin"), mrope.get("section_table"))
    cmp_rows, ring_rows, q_rope, k_rope = qsa_plan_index_writes(*args, RATIO, ring_capacity, scratch_base, slot_positions=slot_new if mrope else None, **mrope)

    assert torch.equal(cmp_rows, cmp_ref) and torch.equal(ring_rows, ring_ref)
    if mrope:
        assert torch.equal(q_rope, rope_ref[0]) and torch.equal(k_rope, rope_ref[1])
        assert torch.equal(slot_new, slot_ref)
    else:
        assert q_rope is None and k_rope is None


# --------------------------------------------------------------------------------------
# Block selection (kernel/triton/qsa/topk.py) against the torch fallback path
# --------------------------------------------------------------------------------------

TOPK = BUDGET // RATIO
SELECT_WIDTH = BUDGET + RATIO - 1


def fallback_selection(logits, block_table, token_to_req, positions, seq_lens, num_pages):
    """Torch reference of the selection with the fallback path's tie rule: highest score first, lowest block among equal scores.

    A row with at most TOPK visible blocks keeps every block on a valid page, whatever its logits hold.
    """
    from freetoken.kernel.triton.qsa import expand_qsa_block_indices

    rows, columns = logits.shape
    visible = torch.minimum((positions + 1) // RATIO, seq_lens[token_to_req.long()] // RATIO).clamp(0, columns)
    column = torch.arange(columns, device=logits.device)
    page = block_table[token_to_req.long()].gather(1, (column // CMP_PAGE).clamp(max=block_table.shape[1] - 1).expand(rows, -1))
    alive = (column < visible.unsqueeze(1)) & (page >= 0) & (page < num_pages)
    short = (visible <= TOPK).unsqueeze(1)
    masked = torch.where(alive, torch.where(short, 0.0, logits), -float("inf"))
    take = min(TOPK, columns)
    order = masked.argsort(dim=-1, descending=True, stable=True)[:, :take]
    blocks = torch.where(masked.gather(1, order) > -float("inf"), order, columns + 1)
    blocks = blocks.sort(-1).values
    blocks = torch.where(blocks > columns, -1, blocks).to(torch.int32)
    if take < TOPK:
        blocks = torch.cat([blocks, blocks.new_full((rows, TOPK - take), -1)], 1)
    out = torch.empty(rows, SELECT_WIDTH, dtype=torch.int32, device=logits.device)
    expand_qsa_block_indices(blocks, positions, seq_lens, token_to_req, RATIO, BUDGET, out)
    return out


def run_select(logits, block_table, token_to_req, positions, seq_lens, num_pages):
    from freetoken.kernel.triton.qsa import qsa_select, qsa_select_scratch_width

    rows, columns = logits.shape
    out = torch.full((rows, SELECT_WIDTH), -7, dtype=torch.int32, device=logits.device)
    width = qsa_select_scratch_width(columns, TOPK)
    scratch = torch.zeros(rows, width, dtype=torch.int32, device=logits.device) if width else None
    qsa_select(logits, block_table, token_to_req, positions, seq_lens, num_pages, CMP_PAGE, RATIO, BUDGET, out, scratch)
    if width:
        assert not scratch[:, -1].any(), "the split counters must be back at zero"
    return out


def synthetic_select_case(lengths, rows_per_req, columns, mode, seed):
    """Random block scores over ``columns``; rows at most TOPK blocks wide hold NaN, since nothing may read them."""
    device = torch.device("cuda")
    generator = torch.Generator(device=device).manual_seed(seed)
    bs = len(lengths)
    pages = -(-columns // CMP_PAGE)
    num_pages = bs * pages
    block_table = torch.randperm(num_pages, device=device, generator=generator).view(bs, pages).to(torch.int32)
    if mode == "dead":
        block_table[:, 1] = -1
        block_table[:, pages // 2] = num_pages
    token_to_req = torch.arange(bs, dtype=torch.int32, device=device).repeat_interleave(rows_per_req)
    seq_lens = torch.tensor(lengths, dtype=torch.int32, device=device)
    positions = torch.cat([torch.arange(n - rows_per_req, n, dtype=torch.int32, device=device) for n in lengths])
    rows = bs * rows_per_req
    if mode == "ties":
        logits = torch.randint(0, 3, (rows, columns), device=device, generator=generator).float()
    elif mode == "boundary":
        # every winner past the first TOPK - 212 is a tie that starts 100 blocks before a chunk boundary
        from freetoken.kernel.triton.qsa.topk import SELECT_CHUNK

        logits = torch.zeros(rows, columns, device=device)
        logits[:, : TOPK - 212] = 2.0
        logits[:, SELECT_CHUNK - 100 :] = 1.0
    else:
        logits = torch.randn(rows, columns, device=device, generator=generator)
    page = block_table[token_to_req.long()].gather(1, (torch.arange(columns, device=device) // CMP_PAGE).expand(rows, -1))
    logits = logits.masked_fill((page < 0) | (page >= num_pages), -float("inf"))
    visible = torch.minimum((positions + 1) // RATIO, seq_lens[token_to_req.long()] // RATIO)
    logits[visible <= TOPK] = float("nan")
    return logits, block_table, token_to_req, positions, seq_lens, num_pages


# Lengths in tokens: below, at and just past the 512-block budget, one 8192-block tile, two chunks.
SELECT_LENGTHS = {
    "below": [5, 1000, 2047],
    "at-budget": [2048, 2051],
    "past-budget": [2052, 2200, 9000],
    "one-tile": [32768, 32771],
    "two-chunks": [32772, 40000],
}


@requires_cuda
@pytest.mark.parametrize("lengths", list(SELECT_LENGTHS.values()), ids=list(SELECT_LENGTHS))
@pytest.mark.parametrize("rows_per_req", [1, 4])
@pytest.mark.parametrize("mode", ["random", "ties", "dead"])
def test_select_matches_the_fallback_path(lengths, rows_per_req: int, mode: str):
    columns = 65552 if max(lengths) > 32768 else 8192 + 16
    case = synthetic_select_case(lengths, rows_per_req, columns, mode, seed=sum(lengths) + rows_per_req + len(mode))
    assert torch.equal(run_select(*case), fallback_selection(*case))


@requires_cuda
@pytest.mark.parametrize("columns,lengths", [(65552, [200001, 70000]), (262160, [600001, 300001, 1000])], ids=["9-splits", "33-splits"])
@pytest.mark.parametrize("mode", ["random", "boundary", "ties"])
def test_select_split_path_matches_the_fallback_path(columns: int, lengths, mode: str):
    # 33 splits leave more candidates than the merge holds in registers, so it streams them; the 300001-token row has 10 live chunks and merges in registers
    case = synthetic_select_case(lengths, 1, columns, mode, seed=columns + len(mode))
    assert torch.equal(run_select(*case), fallback_selection(*case))


@requires_cuda
@pytest.mark.parametrize("index_fp8", [False, True], ids=["bf16-keys", "fp8-keys"])
@pytest.mark.parametrize("rows_per_req", [1, 4])
def test_scored_selection_matches_the_fallback_path(index_fp8: bool, rows_per_req: int):
    """Score with the short-row skip and select, against the fallback path over every row's scores."""
    from freetoken.kernel.triton.qsa import qsa_mqa_paged

    lengths = [700, 2049, 2052, 9000, 40000]
    case = _paged_case(max(lengths), len(lengths), rows_per_req=rows_per_req, seed=11 + rows_per_req)
    seq_lens = torch.tensor(lengths, dtype=torch.int32, device=case.device)
    positions = torch.cat([torch.arange(n - rows_per_req, n, dtype=torch.int32, device=case.device) for n in lengths])
    cache = torch.randn(case.total_pages, CMP_PAGE, 1, INDEX_DIM, device=case.device, dtype=torch.bfloat16, generator=case.generator)
    q = case.q
    if index_fp8:
        q, cache = q.to(torch.float8_e4m3fn).view(torch.uint8), cache.to(torch.float8_e4m3fn).view(torch.uint8)
    rows, columns = q.shape[0], case.pages_per_req * CMP_PAGE
    visible = torch.empty(rows, dtype=torch.int32, device=case.device)
    scored = torch.empty(rows, columns, device=case.device)
    full = torch.empty(rows, columns, device=case.device)
    args = (q, cache, case.block_table, case.token_to_req, positions, seq_lens, RATIO)
    qsa_mqa_paged(*args, scored, visible, rows_per_request=rows_per_req, min_scored=TOPK)
    qsa_mqa_paged(*args, full, visible, rows_per_request=rows_per_req)
    table_args = (case.block_table, case.token_to_req, positions, seq_lens, case.total_pages)
    assert torch.equal(run_select(scored, *table_args), fallback_selection(full, *table_args))


@requires_cuda
def test_select_replays_in_a_cuda_graph():
    """One capture serves every later length, short and split rows alike, and leaves the counters at zero."""
    from freetoken.kernel.triton.qsa import qsa_select, qsa_select_scratch_width

    lengths = [40000, 1000, 9000, 2048]
    logits, block_table, token_to_req, positions, seq_lens, num_pages = synthetic_select_case(lengths, 1, 65552, "random", seed=5)
    out = torch.empty(len(lengths), SELECT_WIDTH, dtype=torch.int32, device=logits.device)
    scratch = torch.zeros(len(lengths), qsa_select_scratch_width(65552, TOPK), dtype=torch.int32, device=logits.device)
    args = (logits, block_table, token_to_req, positions, seq_lens, num_pages)

    def run():
        qsa_select(*args, CMP_PAGE, RATIO, BUDGET, out, scratch)

    side = torch.cuda.Stream()
    side.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(side):
        run()
    torch.cuda.current_stream().wait_stream(side)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        run()

    for new_lengths in ([2052, 200000, 33000, 5], [1, 2, 3, 4], [262000, 262000, 2100, 32768]):
        seq_lens.copy_(torch.tensor(new_lengths, dtype=torch.int32))
        positions.copy_(seq_lens - 1)
        logits.normal_()
        out.fill_(-7)
        graph.replay()
        assert torch.equal(out, fallback_selection(*args))
        assert not scratch[:, -1].any()


@requires_cuda
def test_select_split_cost_tracks_live_blocks():
    """A wide buffer with a short row must not pay for the chunks past its visible tail."""
    from freetoken.kernel.triton.qsa import qsa_select, qsa_select_scratch_width
    from freetoken.kernel.triton.qsa.topk import SELECT_CHUNK

    # enough rows that the live chunks fill the card, so their work outweighs the launch floor
    rows, columns = 8, 262160
    logits, block_table, token_to_req, positions, seq_lens, num_pages = synthetic_select_case([columns * RATIO] * rows, 1, columns, "random", seed=3)
    out = torch.empty(rows, SELECT_WIDTH, dtype=torch.int32, device=logits.device)
    scratch = torch.zeros(rows, qsa_select_scratch_width(columns, TOPK), dtype=torch.int32, device=logits.device)

    def run():
        qsa_select(logits, block_table, token_to_req, positions, seq_lens, num_pages, CMP_PAGE, RATIO, BUDGET, out, scratch)

    side = torch.cuda.Stream()
    side.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(side):
        run()
    torch.cuda.current_stream().wait_stream(side)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        for _ in range(20):
            run()

    def replay_us(blocks: int) -> float:
        seq_lens.fill_(blocks * RATIO)
        positions.fill_(blocks * RATIO - 1)
        best = float("inf")
        for _ in range(5):
            start, stop = torch.cuda.Event(True), torch.cuda.Event(True)
            start.record()
            graph.replay()
            stop.record()
            torch.cuda.synchronize()
            best = min(best, start.elapsed_time(stop) * 1000.0 / 20)
        return best

    full, short = replay_us(columns), replay_us(2 * SELECT_CHUNK)
    assert full > 2.0 * short, f"{columns} live {full:.1f}us vs {2 * SELECT_CHUNK} live {short:.1f}us"


def test_torch_topk_env_picks_the_fallback(monkeypatch):
    from freetoken.attention.qsa_sparse import TORCH_TOPK_ENV, _resolve_block_topk

    assert _resolve_block_topk() is not None
    monkeypatch.setenv(TORCH_TOPK_ENV, "1")
    assert _resolve_block_topk() is None


@requires_cuda
def test_capture_graph_provisions_the_select_scratch():
    from freetoken.kernel.triton.qsa import qsa_select_scratch_width

    fixture = Fixture(parsed_config(), num_pages=640, max_running_req=2)
    backend = fixture.backend
    table_width = fixture.page_table.shape[1]
    columns = table_width // PAGE_SIZE * CMP_PAGE
    width = qsa_select_scratch_width(columns, backend.block_topk)
    assert width > 0, "the fixture must be wide enough to reach the split path"

    backend.init_capture_graph(table_width, [2])
    static = backend._graph["select_scratch"]
    assert static.shape[1] == width and not static.any()
    assert backend.select_scratch_rows(2, columns).data_ptr() == static.data_ptr()


@requires_cuda
@pytest.mark.parametrize("fmt_name", ["fp8_per_token_head", "int8_per_token_head"])
def test_sparse_attention_reads_quantized_kv(fmt_name: str):
    from freetoken.kernel.triton.kv_rows import store_kv_rows
    from freetoken.kernel.triton.qsa import qsa_sparse_paged_attention
    from freetoken.kvcache.format import KV_FORMATS

    torch.manual_seed(13)
    device = torch.device("cuda")
    fmt = KV_FORMATS[fmt_name]
    pages, kv_heads, q_heads, dim, rows, topk = 8, 2, 32, 64, 3, 96
    slots = pages * PAGE_SIZE
    # rows of different magnitude, so a scale read from the wrong slot changes the result
    gain = torch.logspace(-1, 1, slots, device=device)[:, None]
    k = (torch.randn(slots, kv_heads * dim, device=device) * gain).to(torch.bfloat16)
    v = (torch.randn(slots, kv_heads * dim, device=device) * gain.flip(0)).to(torch.bfloat16)
    k_cache = torch.zeros(slots, kv_heads, dim, device=device, dtype=fmt.elem_store_dtype)
    v_cache = torch.zeros_like(k_cache)
    k_scale = torch.zeros(slots, kv_heads, 1, device=device, dtype=fmt.scale_store_dtype)
    v_scale = torch.zeros_like(k_scale)
    store_kv_rows(fmt, k, v, torch.arange(slots, device=device, dtype=torch.int32), k_cache, v_cache, k_scale, v_scale)

    block_table = torch.randperm(pages, device=device).to(torch.int32).view(1, pages)
    token_to_req = torch.zeros(rows, device=device, dtype=torch.int32)
    indices = torch.stack([torch.randperm(slots, device=device)[:topk] for _ in range(rows)]).to(torch.int32)
    indices[:, -5:] = -1
    q = torch.randn(rows, q_heads, dim, device=device, dtype=torch.bfloat16)

    out = qsa_sparse_paged_attention(
        q, k_cache.view(pages, PAGE_SIZE, kv_heads, dim), v_cache.view(pages, PAGE_SIZE, kv_heads, dim),
        indices, block_table, token_to_req, kv_format=fmt, k_scale=k_scale, v_scale=v_scale,
    )

    def dequantize(codes, scale):
        if fmt_name == "fp8_per_token_head":
            return codes.cpu().view(torch.float8_e4m3fn).float().to(device) * scale
        return codes.float() * scale

    k_ref, v_ref = dequantize(k_cache, k_scale), dequantize(v_cache, v_scale)
    safe = indices.clamp_min(0).long()
    physical = block_table[0, safe // PAGE_SIZE].long() * PAGE_SIZE + safe % PAGE_SIZE
    group = q_heads // kv_heads
    expected = torch.empty(rows, q_heads, dim, device=device, dtype=torch.float32)
    for row in range(rows):
        live = physical[row][indices[row] >= 0]
        for head in range(q_heads):
            keys = k_ref[live, head // group]
            logits = (q[row, head].float() @ keys.T) * dim**-0.5
            expected[row, head] = logits.softmax(-1) @ v_ref[live, head // group]
    torch.testing.assert_close(out.float(), expected, atol=2e-2 * expected.abs().max().item(), rtol=2e-2)


@requires_cuda
@pytest.mark.parametrize("fmt_name", ["none", "fp8_per_token_head", "int8_per_token_head"])
def test_union_attention_matches_per_row_reference(fmt_name: str):
    """Rows of a group must attend to their own tokens only: selections overlap but differ, one request ends inside a group, and open-block tails leave unselected tokens in the union."""
    from freetoken.kernel.triton.kv_rows import store_kv_rows
    from freetoken.kernel.triton.qsa import qsa_sparse_paged_attention_union
    from freetoken.kvcache.format import KV_FORMATS

    torch.manual_seed(17)
    device = torch.device("cuda")
    fmt = KV_FORMATS[fmt_name]
    pages_per_req, kv_heads, q_heads, dim, block_budget = 8, 2, 16, 64, 24
    lengths = [301, 450]  # 301 is not a multiple of the group size, so the last group of request 0 also holds rows of request 1
    pages = pages_per_req * len(lengths)
    slots = pages * PAGE_SIZE
    # rows of different magnitude, so reading a neighbour's token or a wrong scale changes the result
    gain = torch.logspace(-1, 1, slots, device=device)[:, None]
    k = (torch.randn(slots, kv_heads * dim, device=device) * gain).to(torch.bfloat16)
    v = (torch.randn(slots, kv_heads * dim, device=device) * gain.flip(0)).to(torch.bfloat16)
    if fmt.quantized:
        k_cache = torch.zeros(slots, kv_heads, dim, device=device, dtype=fmt.elem_store_dtype)
        v_cache = torch.zeros_like(k_cache)
        k_scale = torch.zeros(slots, kv_heads, 1, device=device, dtype=fmt.scale_store_dtype)
        v_scale = torch.zeros_like(k_scale)
        store_kv_rows(fmt, k, v, torch.arange(slots, device=device, dtype=torch.int32), k_cache, v_cache, k_scale, v_scale)
        if fmt_name == "fp8_per_token_head":
            k_ref = k_cache.cpu().view(torch.float8_e4m3fn).float().to(device) * k_scale
            v_ref = v_cache.cpu().view(torch.float8_e4m3fn).float().to(device) * v_scale
        else:
            k_ref, v_ref = k_cache.float() * k_scale, v_cache.float() * v_scale
    else:
        k_cache, v_cache, k_scale, v_scale = k.view(slots, kv_heads, dim), v.view(slots, kv_heads, dim), None, None
        k_ref, v_ref = k_cache.float(), v_cache.float()

    block_table = torch.randperm(pages, device=device).to(torch.int32).view(len(lengths), pages_per_req)
    width = block_budget * RATIO + RATIO - 1
    rows = sum(lengths)
    indices = torch.full((rows, width), -1, dtype=torch.int32)
    token_to_req = torch.empty(rows, dtype=torch.int32)
    row = 0
    for req, length in enumerate(lengths):
        affinity = torch.rand(length // RATIO + 1)  # shared by the request's rows, so neighbours pick mostly the same blocks
        for position in range(length):
            complete = (position + 1) // RATIO
            scores = affinity[:complete] + 0.2 * torch.rand(complete)
            blocks = scores.topk(min(block_budget, complete)).indices.sort().values
            tokens = (blocks[:, None] * RATIO + torch.arange(RATIO)).flatten()
            tokens = torch.cat([tokens, torch.arange(complete * RATIO, position + 1)])
            indices[row, : tokens.numel()] = tokens.to(torch.int32)
            token_to_req[row] = req
            row += 1
    indices, token_to_req = indices.to(device), token_to_req.to(device)
    q = torch.randn(rows, q_heads, dim, device=device, dtype=torch.bfloat16)

    out = qsa_sparse_paged_attention_union(
        q, k_cache.view(pages, PAGE_SIZE, kv_heads, dim), v_cache.view(pages, PAGE_SIZE, kv_heads, dim),
        indices, block_table, token_to_req, max(lengths), RATIO, kv_format=fmt, k_scale=k_scale, v_scale=v_scale,
    )

    group = q_heads // kv_heads
    expected = torch.empty(rows, q_heads, dim, device=device, dtype=torch.float32)
    for row in range(rows):
        live = indices[row][indices[row] >= 0].long()
        physical = block_table[token_to_req[row], live // PAGE_SIZE].long() * PAGE_SIZE + live % PAGE_SIZE
        for kv_head in range(kv_heads):
            heads = slice(kv_head * group, (kv_head + 1) * group)
            logits = (q[row, heads].float() @ k_ref[physical, kv_head].T) * dim**-0.5
            expected[row, heads] = logits.softmax(-1) @ v_ref[physical, kv_head]
    torch.testing.assert_close(out.float(), expected, atol=2e-2 * expected.abs().max().item(), rtol=2e-2)
