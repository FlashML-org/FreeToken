"""The modified and original QSA Triton kernels against pure-torch references.

Only kernels FreeToken changed or wrote get unit tests: the block scoring (strided grid, checked through the expansion chain against the vLLM reference semantics), the fused prepare (against a torch transcription of the unfused ops it replaced), the index-write plan (against the torch plan it replaced) and the block selection (radix top-k fused with the expansion, checked against a torch reference with the fallback path's tie rule). attend.py is vendored from vLLM and is covered by the backend and e2e tests.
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


# --------------------------------------------------------------------------------------
# Prefill staging window over a host-placed pool (kernel/triton/qsa/stage.py, attention/qsa_host_prefill.py)
# --------------------------------------------------------------------------------------


@requires_cuda
def test_stage_marks_and_plan_match_torch_unique():
    """Each request marks the unique pages of its rows' selections, and the plan stages each of them once."""
    from freetoken.kernel.triton.qsa.stage import plan_stage, qsa_mark_pages

    device = torch.device("cuda")
    generator = torch.Generator(device=device).manual_seed(0)
    pages_per_req, rows_per_req = 48, (5, 3)
    block_table = torch.randperm(2 * pages_per_req, device=device, generator=generator).view(2, pages_per_req).to(torch.int32)
    rows = []
    for request, count in enumerate(rows_per_req):
        for _ in range(count):
            # whole ratio groups from a dozen of the request's pages, ascending, -1 padded like the selection
            pages = torch.randperm(pages_per_req // (request + 1), device=device, generator=generator)[:12]
            groups = torch.randperm(PAGE_SIZE // RATIO, device=device, generator=generator)[:10]
            tokens = (pages[:, None, None] * PAGE_SIZE + groups[None, :, None] * RATIO + torch.arange(RATIO, device=device)).flatten().sort().values
            rows.append(torch.cat([tokens, tokens.new_full((SELECT_WIDTH - tokens.numel(),), -1)]))
    indices = torch.stack(rows).to(torch.int32)
    # the torch.topk fallback does not order its blocks
    indices[1] = indices[1][torch.randperm(SELECT_WIDTH, device=device, generator=generator)]
    token_to_req = torch.tensor([0] * rows_per_req[0] + [1] * rows_per_req[1], dtype=torch.int32, device=device)

    marks = torch.zeros(2, pages_per_req, dtype=torch.int32, device=device)
    qsa_mark_pages(indices, token_to_req, marks, PAGE_SIZE)
    for request in range(2):
        selected = indices[token_to_req == request]
        expected = torch.unique(selected[selected >= 0] // PAGE_SIZE).long()
        assert torch.equal(marks[request].nonzero().flatten(), expected)
        assert expected.numel() < pages_per_req, "some pages must stay unmarked"

    rank, pages, count = plan_stage(marks, block_table)
    marked = marks.bool()
    assert count == int(marked.sum())
    assert (rank[~marked] == -1).all()
    assert torch.equal(rank[marked].sort().values, torch.arange(count, dtype=torch.int32, device=device))
    assert torch.equal(pages[rank[marked].long()], block_table[marked])
    assert (pages[count:] == -1).all() and pages[:count].unique().numel() == count


@requires_cuda
@pytest.mark.parametrize("fmt_name", ["none", "fp8_per_token_head", "int8_per_token_head", "nvfp4"])
@pytest.mark.parametrize("windows", [1, 3])
def test_stage_prefill_attend_matches_the_in_place_read(fmt_name: str, windows: int):
    """One window holds the host pages' exact bytes and attends bit for bit like the in-place read; three fold to it within bf16 rounding."""
    from freetoken.attention.qsa_host_prefill import prefill_attend
    from freetoken.kernel.triton.qsa import qsa_sparse_paged_attention
    from freetoken.kernel.triton.qsa.stage import plan_stage
    from freetoken.kvcache.format import KV_FORMATS

    device = torch.device("cuda")
    generator = torch.Generator(device=device).manual_seed(windows)
    fmt = KV_FORMATS[fmt_name]
    config = parsed_config(num_layers=8)  # two QSA layers: the second checks the per-layer host pointers
    layer_id = 7
    lengths, rows_per_req = (40 * PAGE_SIZE - 7, 9 * PAGE_SIZE), (6, 3)
    token_to_req = torch.tensor([0] * rows_per_req[0] + [1] * rows_per_req[1], dtype=torch.int32, device=device)
    selections = []
    for length, rows in zip(lengths, rows_per_req):
        for _ in range(rows):
            pages = torch.randperm(-(-length // PAGE_SIZE), device=device, generator=generator)[:8]
            tokens = (pages[:, None] * PAGE_SIZE + torch.randperm(PAGE_SIZE, device=device, generator=generator)[:40]).flatten()
            tokens = tokens[tokens < length].sort().values
            selections.append(torch.cat([tokens, tokens.new_full((SELECT_WIDTH - tokens.numel(),), -1)]))
    indices = torch.stack(selections).to(torch.int32)
    row_pages = [torch.unique(row[row >= 0] // PAGE_SIZE).long() for row in indices]
    union = sum(torch.unique(torch.cat([p for p, r in zip(row_pages, token_to_req.tolist()) if r == request])).numel() for request in range(2))
    capacity = -(-union // windows)
    assert -(-union // capacity) == windows

    fixture = Fixture(
        config, num_pages=64, max_running_req=2,
        pool_kwargs=dict(kv_format=fmt, placement="host", stage_tokens=capacity * PAGE_SIZE, num_qo_heads=config.num_qo_heads, max_forward_rows=16),
    )
    pool, tier = fixture.pool, fixture.pool.host_tier
    fixture._free = torch.randperm(64, generator=torch.Generator().manual_seed(windows)).tolist()  # scattered physical pages
    reqs = []
    for table_idx, (length, rows) in enumerate(zip(lengths, rows_per_req)):
        req = fixture.req(table_idx, 0, length)
        req.cached_len, req.extend_len = length - rows, rows
        reqs.append(req)
    slots = torch.cat([fixture.page_table[r.table_idx, : r.device_len] for r in reqs])
    width = config.num_kv_heads * config.head_dim
    k, v = (torch.randn(slots.numel(), width, device=device, generator=generator).bfloat16() for _ in range(2))
    pool.store_kv(k, v, slots, layer_id)
    batch = fixture.batch(reqs, "prefill")
    md = batch.attn_metadata
    q = torch.randn(indices.shape[0], config.num_qo_heads, config.head_dim, device=device, generator=generator).bfloat16()

    # the in-place read as the base backend's qsa_attend runs it, live-prefix trim included
    scales = dict(kv_format=fmt, k_scale=pool.k_scale(layer_id), v_scale=pool.v_scale(layer_id), positions=batch.positions)
    expected = qsa_sparse_paged_attention(q, pool.k_cache(layer_id), pool.v_cache(layer_id), indices, md.block_table, md.token_to_req, **scales)
    out = prefill_attend(fixture.backend, tier, q, indices, layer_id, md, batch)

    marks = torch.zeros(md.block_table.shape, dtype=torch.int32, device=device)
    for pages, request in zip(row_pages, token_to_req.tolist()):
        marks[request, pages] = 1
    rank, staged, count = plan_stage(marks, md.block_table)
    assert count == union
    if windows == 1:
        assert torch.equal(out, expected)
        banks = [(tier.stage_k, pool.k_cache(layer_id)), (tier.stage_v, pool.v_cache(layer_id))]
        if fmt.quantized:
            banks += [(tier.stage_k_scale, pool.k_scale(layer_id)), (tier.stage_v_scale, pool.v_scale(layer_id))]
        for window, host in banks:
            window_pages = window.view(torch.uint8).reshape(capacity, -1)
            host_pages = host.view(torch.uint8).reshape(tier.num_pool_pages, -1)
            assert torch.equal(window_pages[:count], host_pages[staged[:count].long()])
    else:
        windows_read = [rank[request, pages].div(capacity, rounding_mode="floor").unique().numel() for pages, request in zip(row_pages, token_to_req.tolist())]
        assert max(windows_read) >= 2, "no row reads two windows, so nothing folds"
        torch.testing.assert_close(out.float(), expected.float(), rtol=2**-7, atol=2**-6)


# --------------------------------------------------------------------------------------
# Attend kernel: hot-slab source and log2-sum-exp output, and folding passes (kernel/triton/qsa/attend.py)
# --------------------------------------------------------------------------------------

ATTEND_Q_HEADS, ATTEND_KV_HEADS, ATTEND_DIM = 16, 2, 256


@requires_cuda
@pytest.mark.parametrize("rows", [3, 300], ids=["split", "no-split"])
@pytest.mark.parametrize("fmt_name", ["none", "fp8_per_token_head", "int8_per_token_head", "nvfp4"])
def test_attend_hot_slab_reads_like_the_pool(fmt_name: str, rows: int):
    """Pages moved into the hot slab give the all-in-pool output and lse bit for bit.

    The pool's own copies of the moved pages are overwritten, so a hot read that lands in the pool, or in the wrong slot or scale row, changes the result.
    """
    from freetoken.kernel.triton.kv_rows import store_kv_rows
    from freetoken.kernel.triton.qsa.attend import qsa_sparse_paged_attention
    from freetoken.kvcache.format import KV_FORMATS

    fmt = KV_FORMATS[fmt_name]
    device = torch.device("cuda")
    generator = torch.Generator(device=device).manual_seed(rows + len(fmt_name))
    pages, slots, bs, width = 12, 6, 2, 300
    heads, dim = ATTEND_KV_HEADS, ATTEND_DIM

    def kv(num_pages):
        """K, V and their scale rows over ``num_pages`` pages, laid out like the pool."""
        tokens = num_pages * PAGE_SIZE
        # rows of different magnitude, so a scale read from the wrong row changes the result
        gain = torch.logspace(-1, 1, tokens, device=device)[:, None]
        k, v = ((torch.randn(tokens, heads * dim, device=device, generator=generator) * g).bfloat16() for g in (gain, gain.flip(0)))
        if not fmt.quantized:
            return [k.view(num_pages, PAGE_SIZE, heads, dim), v.view(num_pages, PAGE_SIZE, heads, dim), None, None]
        codes = [torch.zeros(tokens, heads, fmt.elem_dim(dim), device=device, dtype=fmt.elem_store_dtype) for _ in range(2)]
        scales = [torch.zeros(tokens, heads, fmt.scale_dim(dim), device=device, dtype=fmt.scale_store_dtype) for _ in range(2)]
        store_kv_rows(fmt, k, v, torch.arange(tokens, device=device, dtype=torch.int32), *codes, *scales)
        return [c.view(num_pages, PAGE_SIZE, heads, -1) for c in codes] + scales

    pool, decoy, hot = kv(pages), kv(pages), kv(slots)
    hot_pool = [None if t is None else t.clone() for t in pool]
    block_table = torch.randperm(pages, device=device, generator=generator).view(bs, pages // bs).to(torch.int32)
    hot_table = block_table.clone()
    # pages of both requests; the first and last slots are used, slot 1 holds only decoy data
    for page, slot in zip(block_table.flatten()[[0, 2, 5, 7, 9]].tolist(), [0, 5, 2, 4, 3]):
        hot_table[block_table == page] = pages + slot
        for bank in (0, 1):
            hot[bank][slot] = pool[bank][page]
            hot_pool[bank][page] = decoy[bank][page]
        if fmt.quantized:
            page_rows, slot_rows = (slice(p * PAGE_SIZE, (p + 1) * PAGE_SIZE) for p in (page, slot))
            for bank in (2, 3):
                hot[bank][slot_rows] = pool[bank][page_rows]
                hot_pool[bank][page_rows] = decoy[bank][page_rows]
    # an entry just past the slab reads nothing, like an unmapped page
    block_table[1, -1] = -1
    hot_table[1, -1] = pages + slots

    q = torch.randn(rows, ATTEND_Q_HEADS, dim, device=device, generator=generator).bfloat16()
    token_to_req = (torch.arange(rows, device=device) % bs).to(torch.int32)
    indices = torch.randint(0, pages // bs * PAGE_SIZE, (rows, width), device=device, generator=generator).to(torch.int32)
    indices[:, ::7] = -1

    def attend(caches, table, **kwargs):
        return qsa_sparse_paged_attention(q, caches[0], caches[1], indices, table, token_to_req, kv_format=fmt, k_scale=caches[2], v_scale=caches[3], **kwargs)

    expected_lse = torch.empty(rows, ATTEND_Q_HEADS, device=device)
    expected = attend(pool, block_table, lse=expected_lse)
    assert torch.equal(attend(pool, block_table), expected), "writing the lse changed the output"
    lse = torch.empty_like(expected_lse)
    out = attend(hot_pool, hot_table, lse=lse, hot=tuple(hot))
    assert torch.equal(out, expected)
    assert torch.equal(lse, expected_lse)


@requires_cuda
@pytest.mark.parametrize("rows", [3, 300], ids=["split", "no-split"])
def test_fold_passes_over_disjoint_pages_equal_one_pass(rows: int):
    """Two attend passes over disjoint pages, folded by the lse they report, give the pass over all pages.

    Row 0 reads nothing at all and row 1 nothing in the first pass: the fold must keep both exact.
    """
    from freetoken.kernel.triton.qsa.attend import fold_attention_pass, qsa_sparse_paged_attention

    device = torch.device("cuda")
    generator = torch.Generator(device=device).manual_seed(rows)
    pages, split_page, width = 8, 3, 300
    heads, dim, group = ATTEND_KV_HEADS, ATTEND_DIM, ATTEND_Q_HEADS // ATTEND_KV_HEADS
    k_cache, v_cache = (torch.randn(pages, PAGE_SIZE, heads, dim, device=device, generator=generator).bfloat16() for _ in range(2))
    q = torch.randn(rows, ATTEND_Q_HEADS, dim, device=device, generator=generator).bfloat16()
    indices = torch.randint(0, pages * PAGE_SIZE, (rows, width), device=device, generator=generator).to(torch.int32)
    indices[0] = -1
    indices[1] = torch.randint(split_page * PAGE_SIZE, pages * PAGE_SIZE, (width,), device=device, generator=generator)
    block_table = torch.arange(pages, dtype=torch.int32, device=device).unsqueeze(0)
    token_to_req = torch.zeros(rows, dtype=torch.int32, device=device)

    def attend(table):
        lse = torch.empty(rows, ATTEND_Q_HEADS, device=device)
        return qsa_sparse_paged_attention(q, k_cache, v_cache, indices, table, token_to_req, lse=lse), lse

    whole, whole_lse = attend(block_table)
    keys = k_cache.view(-1, heads, dim)[indices.clamp_min(0).long()].float()
    grouped = q.float().view(rows, heads, group, dim)
    live = (indices >= 0)[:, None, None, :]
    log2_scale = dim**-0.5 / math.log(2.0)
    scores = (torch.einsum("rkgd,rnkd->rkgn", grouped, keys) * log2_scale).masked_fill(~live, -math.inf)
    reference_lse = (torch.logsumexp(scores * math.log(2.0), dim=-1) / math.log(2.0)).view(rows, ATTEND_Q_HEADS)
    # fp32 sums of 256 exact bf16 products in the kernel and here: each score is off by < 2^-15 of its |products| sum
    magnitude = (torch.einsum("rkgd,rnkd->rkgn", grouped.abs(), keys.abs()) * log2_scale).masked_fill(~live, 0)
    tolerance = 2.0**-15 * magnitude.amax(-1).view(rows, ATTEND_Q_HEADS) + 1e-6
    assert ((whole_lse - reference_lse).abs() <= tolerance)[1:].all()
    assert (whole_lse[0] == -math.inf).all() and not whole[0].any()

    first = torch.where(block_table < split_page, block_table, -1)
    second = torch.where(block_table >= split_page, block_table, -1)
    (part, part_lse), (last, last_lse) = attend(first), attend(second)
    assert (part_lse[:2] == -math.inf).all()
    # NaN: an accumulator nothing was folded into yet must not be read
    total = torch.full(q.shape, math.nan, device=device)
    total_lse = torch.full_like(part_lse, -math.inf)
    fold_attention_pass(total, total_lse, part, part_lse)
    folded, folded_lse = total.clone(), total_lse.clone()
    fold_attention_pass(folded, folded_lse, last, last_lse)

    # the passes and the whole each round to bf16 once: 2^-9 of a value no larger than max |v|
    atol = 2.0**-7 * v_cache.abs().max().item()
    torch.testing.assert_close(folded, whole.float(), rtol=0, atol=atol)
    assert ((folded_lse - whole_lse).abs() <= 2 * tolerance)[1:].all()
    assert (folded_lse[0] == -math.inf).all() and not folded[0].any()

    # the last pass may fold into its own output instead, leaving the accumulator as it was
    before, before_lse = total.clone(), total_lse.clone()
    fold_attention_pass(total, total_lse, last, last_lse, result=last)
    torch.testing.assert_close(last.float(), whole.float(), rtol=0, atol=atol)
    assert torch.equal(last[:2], whole[:2])
    assert torch.equal(total, before) and torch.equal(total_lse, before_lse)


# --------------------------------------------------------------------------------------
# Decode hot cache over a host-placed pool (kernel/triton/qsa/residency.py, attention/qsa_host_decode.py)
# --------------------------------------------------------------------------------------

HOT_PAGE_BITS = (1 << 32) - 1


def hot_tag(page: int, step: int) -> int:
    return (step << 32) | (page + 1)


def hot_tokens(pages, offsets=(1, 3)) -> list[int]:
    """Ascending token indices, a few per logical page, like the selection's output."""
    return [page * PAGE_SIZE + offset for page in sorted(pages) for offset in offsets]


def hot_lanes(rows, block_table, seq_lens, pool_pages: int, warm: bool):
    """Each lookup the resolve kernel makes: (request, logical page, physical page, in the pool, cacheable).

    One per run of same-page tokens in a row; a page is cacheable when it lies wholly below the
    request's final length (``seq_len`` less this forward's rows, or all of it after a prefill)."""
    from collections import Counter

    rows_per_req = Counter(request for request, _ in rows)
    lanes = []
    for request, tokens in rows:
        final = seq_lens[request] if warm else max(seq_lens[request] - rows_per_req[request], 0)
        previous = -1
        for token in tokens:
            page = token // PAGE_SIZE
            if token >= 0 and (previous < 0 or previous // PAGE_SIZE != page) and page < len(block_table[request]):
                physical = block_table[request][page]
                in_pool = 0 <= physical < pool_pages
                lanes.append((request, page, physical, in_pool, in_pool and page < final // PAGE_SIZE))
            previous = token
    return lanes


def check_hot_step(lanes, pre, post, pool_pages: int, budget: int) -> dict:
    """Check one resolve launch against the table rules, allowing only what its races allow.

    Lane order decides which of several pages missing on one free slot claims it and which claims
    fit the budget; a slot that is hit and also claimed by another page in one launch may be
    reported as a hit or not. Everything else is determined. Returns what the launch did."""
    from collections import defaultdict

    slots, step = len(pre["tag"]), pre["step"]
    allowed, hits, misses = {}, defaultdict(list), defaultdict(set)
    for request, page, physical, in_pool, cacheable in lanes:
        if not cacheable:
            allowed[(request, page)] = {physical if in_pool else -1}
            continue
        slot = physical % slots
        word = pre["tag"][slot]
        if (word & HOT_PAGE_BITS) == physical + 1 and (word >> 32) != step:
            hits[slot].append((request, page))
            allowed[(request, page)] = {pool_pages + slot}
        else:
            misses[slot].add(physical)
            allowed[(request, page)] = {physical}

    def free(slot: int) -> bool:
        word = pre["tag"][slot]
        return word == 0 or (pre["used"][slot] < step - 1 and (word >> 32) != step)

    candidates = {slot for slot in misses if free(slot) and pre["claim"][slot] == 0}
    racing = candidates & hits.keys()
    claims = post["count"] - pre["count"]
    assert len(candidates - racing) <= claims <= len(candidates), f"{claims} claims for free slots {candidates}"
    admitted = max(0, min(post["count"], budget) - pre["count"])
    changed = {slot: post["tag"][slot] for slot in range(slots) if post["tag"][slot] != pre["tag"][slot]}
    assert len(changed) == admitted, f"{len(changed)} slots retagged for {admitted} admitted claims"
    for slot, word in changed.items():
        assert slot in candidates and (word >> 32) == step and (word & HOT_PAGE_BITS) - 1 in misses[slot], f"slot {slot}"
        assert post["claim"][slot] >= 1
    if post["count"] <= budget:
        assert candidates - racing <= changed.keys(), "a free slot with a miss was not claimed"
    start = min(pre["count"], budget)
    plan = set(zip(post["plan_src"][start : start + admitted], post["plan_dst"][start : start + admitted]))
    assert plan == {((word & HOT_PAGE_BITS) - 1, slot) for slot, word in changed.items()}, "move list"
    for slot in range(slots):
        assert post["used"][slot] == (step if slot in hits or slot in changed else pre["used"][slot]), f"used[{slot}]"
        if slot not in misses:
            assert post["claim"][slot] == pre["claim"][slot]
    for slot in changed.keys() & hits.keys():
        for key in hits[slot]:
            allowed[key].add((pre["tag"][slot] & HOT_PAGE_BITS) - 1)

    xlat, expected = {}, pre["xlat"].clone()
    for (request, page), values in allowed.items():
        xlat[(request, page)] = expected[request, page] = int(post["xlat"][request, page])
        assert xlat[(request, page)] in values, f"xlat[{request}, {page}] = {xlat[(request, page)]}, allowed {values}"
    assert torch.equal(post["xlat"], expected), "an xlat entry no row selected changed"

    queried, hit_count, loads = (after - before for before, after in zip(pre["stats"], post["stats"]))
    sure_hits = sum(len(keys) for slot, keys in hits.items() if slot not in changed)
    assert queried == sum(lane[3] for lane in lanes) and loads == admitted
    assert sure_hits <= hit_count <= sure_hits + sum(len(hits[slot]) for slot in changed.keys() & hits.keys())
    return {
        "xlat": xlat,
        "claims": claims,
        "changed": changed,
        "evicted": sum(1 for slot in changed if pre["tag"][slot]),
        "hits": sum(value >= pool_pages for value in xlat.values()),
        "step": step,
    }


class HotHarness:
    """The last layer of a real QSAHostTier over random host bytes, stepped like decode forwards.

    Every ``hot_begin_forward`` is checked against :meth:`begun`, every resolve against
    ``check_hot_step``, and after every fill each tagged slot must hold its page's host bytes."""

    def __init__(self, block_table, hot_pages: int, pool_pages: int, fmt_name: str = "none", width: int = 64, layers: int = 2):
        from freetoken.kernel.pinned import alloc_pinned_tensor, mapped_cuda_view
        from freetoken.kvcache.format import KV_FORMATS
        from freetoken.kvcache.qsa_host_tier import QSAHostTier

        device = self.device = torch.device("cuda")
        fmt = KV_FORMATS[fmt_name]
        heads, head_dim = 2, 64
        self.generator = torch.Generator().manual_seed(0)
        kv = alloc_pinned_tensor(2, layers, pool_pages, PAGE_SIZE, heads, fmt.elem_dim(head_dim), dtype=fmt.elem_tensor_dtype(torch.bfloat16))
        scale = None
        if fmt.quantized:
            scale = alloc_pinned_tensor(2, layers, pool_pages * PAGE_SIZE, heads, fmt.scale_dim(head_dim), dtype=fmt.scale_store_dtype)
        self.kv_bytes = kv.view(torch.uint8)
        self.scale_bytes = None if scale is None else scale.view(torch.uint8)
        for host in [b for b in (self.kv_bytes, self.scale_bytes) if b is not None]:
            host.copy_(torch.randint(0, 256, host.shape, dtype=torch.uint8, generator=self.generator))
        # the tier keeps raw addresses, so the aliases (which hold the host tensors) must outlive it
        self.kv_alias = mapped_cuda_view(kv, device)
        self.scale_alias = None if scale is None else mapped_cuda_view(scale, device)
        self.tier = QSAHostTier(
            self.kv_alias, self.scale_alias, fmt, head_dim=head_dim, hot_pages=hot_pages, stage_pages=0,
            num_qo_heads=0, max_forward_rows=0, dtype=torch.bfloat16, device=device,
        )
        # the last layer: a wrong per-layer descriptor would copy another layer's bytes
        self.layer = layers - 1
        self.pool_pages, self.width, self.table_rows = pool_pages, width, block_table
        self.block_table = torch.tensor(block_table, dtype=torch.int32, device=device)
        self.xlat = torch.full(self.block_table.shape, -7, dtype=torch.int32, device=device)
        self.plan_src = torch.full((hot_pages,), -7, dtype=torch.int32, device=device)
        self.plan_dst = torch.full((hot_pages,), -7, dtype=torch.int32, device=device)
        self.copy_len = torch.zeros(1, dtype=torch.int64, device=device)
        self.graph = None

    def state(self) -> dict:
        tier, layer = self.tier, self.layer
        return {
            "tag": tier.tagword[layer].tolist(),
            "used": tier.used[layer].tolist(),
            "claim": tier.claimcnt[layer].tolist(),
            "count": int(tier.count[layer]),
            "step": int(tier.step),
            "tags": tier.tagword.tolist(),
            "claims": tier.claimcnt.tolist(),
            "counts": tier.count.tolist(),
            "plan_src": self.plan_src.tolist(),
            "plan_dst": self.plan_dst.tolist(),
            "xlat": self.xlat.cpu(),
            "stats": tier.stats[layer].tolist(),
        }

    def begun(self, before: dict, out_loc) -> dict:
        """What ``hot_begin_forward`` must leave: the next step, no claims, no entry for a page the forward writes."""
        tags = [list(row) for row in before["tags"]]
        for loc in out_loc:
            page = loc // PAGE_SIZE
            for row in tags:
                if (row[page % len(row)] & HOT_PAGE_BITS) == page + 1:
                    row[page % len(row)] = 0
        layers, slots = len(tags), len(tags[0])
        return dict(
            before, tag=tags[self.layer], tags=tags, step=before["step"] + 1, count=0, counts=[0] * layers,
            claim=[0] * slots, claims=[[0] * slots for _ in range(layers)],
        )

    def write_host(self, out_loc) -> None:
        """This forward's K/V stores: fresh bytes in every layer and bank of each written token row."""
        if not len(out_loc):
            return
        locs = torch.tensor(out_loc)
        pages, offsets = locs // PAGE_SIZE, locs % PAGE_SIZE
        rows = self.kv_bytes[:, :, pages, offsets]
        self.kv_bytes[:, :, pages, offsets] = torch.randint(0, 256, rows.shape, dtype=torch.uint8, generator=self.generator)
        if self.scale_bytes is not None:
            rows = self.scale_bytes[:, :, locs]
            self.scale_bytes[:, :, locs] = torch.randint(0, 256, rows.shape, dtype=torch.uint8, generator=self.generator)

    def inputs(self, rows, seq_lens) -> tuple:
        indices = torch.full((len(rows), self.width), -1, dtype=torch.int32)
        for row, (_, tokens) in enumerate(rows):
            indices[row, : len(tokens)] = torch.tensor(tokens, dtype=torch.int32)
        requests = [request for request, _ in rows]
        assert requests == sorted(requests), "rows are grouped by request"
        cu_seqlens = [0]
        for request in range(len(self.table_rows)):
            cu_seqlens.append(cu_seqlens[-1] + requests.count(request))
        def on_device(values):
            return torch.tensor(values, dtype=torch.int32).to(self.device)

        return indices.to(self.device), on_device(requests), on_device(seq_lens), on_device(cu_seqlens)

    def resolve(self, indices, token_to_req, seq_lens, cu_seqlens, budget: int, warm: bool = False) -> None:
        from freetoken.kernel.triton.qsa.residency import qsa_hot_resolve

        tier, layer = self.tier, self.layer
        qsa_hot_resolve(
            indices, token_to_req, self.block_table, seq_lens, cu_seqlens,
            tier.tagword[layer], tier.used[layer], tier.claimcnt[layer], tier.step,
            self.xlat, self.plan_src, self.plan_dst, tier.count[layer : layer + 1],
            num_pool_pages=self.pool_pages, page_size=PAGE_SIZE, budget=budget, warm=warm, stats=tier.stats[layer],
        )

    def fill(self, budget: int) -> None:
        from freetoken.attention.qsa_host_decode import hot_fill

        hot_fill(self.tier, self.layer, self.plan_src, self.plan_dst, self.copy_len, budget)

    def capture(self, rows: int, tokens: int, budget: int) -> None:
        """Replay every later step from one captured graph of begin, resolve and fill over static inputs."""
        from freetoken.kernel.triton.qsa.residency import hot_begin_forward

        int32 = dict(dtype=torch.int32, device=self.device)
        bs = len(self.table_rows)
        self.static = {
            "indices": torch.full((rows, self.width), -1, **int32),
            "token_to_req": torch.zeros(rows, **int32),
            "seq_lens": torch.zeros(bs, **int32),
            "cu_seqlens": torch.zeros(bs + 1, **int32),
            "out_loc": torch.full((tokens,), -1, **int32),
        }
        static = self.static

        def run():
            hot_begin_forward(self.tier, static["out_loc"])
            self.resolve(static["indices"], static["token_to_req"], static["seq_lens"], static["cu_seqlens"], budget)
            self.fill(budget)

        side = torch.cuda.Stream()
        side.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(side):
            run()
        torch.cuda.current_stream().wait_stream(side)
        torch.cuda.synchronize()
        self.tier.reset()
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph):
            run()

    def step(self, rows, seq_lens, out_loc=(), budget: int = 2, warm: bool = False, begin: bool = True, fill: bool = True) -> dict:
        from freetoken.kernel.triton.qsa.residency import hot_begin_forward

        self.write_host(out_loc)
        before = self.state()
        inputs = self.inputs(rows, seq_lens)
        if self.graph is not None:
            assert begin and fill and not warm
            for name, value in zip(("indices", "token_to_req", "seq_lens", "cu_seqlens"), inputs):
                self.static[name].copy_(value)
            self.static["out_loc"].fill_(-1)
            self.static["out_loc"][: len(out_loc)] = torch.tensor(out_loc, dtype=torch.int32)
            self.graph.replay()
            pre = self.begun(before, out_loc)
        else:
            pre = before
            if begin:
                hot_begin_forward(self.tier, torch.tensor(out_loc, dtype=torch.int32, device=self.device))
                pre = self.state()
                expected = self.begun(before, out_loc)
                for key in ("tags", "claims", "counts", "step"):
                    assert pre[key] == expected[key], f"hot_begin_forward left {key} wrong"
            self.resolve(*inputs, budget, warm)
        post = self.state()
        others = [row for layer, row in enumerate(post["tags"]) if layer != self.layer]
        assert others == [row for layer, row in enumerate(pre["tags"]) if layer != self.layer], "resolve wrote another layer"
        result = check_hot_step(hot_lanes(rows, self.table_rows, seq_lens, self.pool_pages, warm), pre, post, self.pool_pages, budget)
        if fill:
            if self.graph is None:
                self.fill(budget)
            assert int(self.copy_len) == min(post["count"], budget)
            self.assert_slots_hold_their_pages()
        return result

    def assert_slots_hold_their_pages(self) -> None:
        tier, layer, slots = self.tier, self.layer, self.tier.hot_pages
        banks = [(tier.hot_k[layer], self.kv_bytes[0, layer]), (tier.hot_v[layer], self.kv_bytes[1, layer])]
        if self.scale_bytes is not None:
            banks += [(tier.hot_k_scale[layer], self.scale_bytes[0, layer]), (tier.hot_v_scale[layer], self.scale_bytes[1, layer])]
        filled = [(slot, (word & HOT_PAGE_BITS) - 1) for slot, word in enumerate(tier.tagword[layer].tolist()) if word]
        for hot, host in banks:
            hot_pages = hot.cpu().view(torch.uint8).reshape(slots, -1)
            host_pages = host.reshape(self.pool_pages, -1)
            for slot, page in filled:
                assert torch.equal(hot_pages[slot], host_pages[page]), f"slot {slot} does not hold page {page}'s bytes"


@requires_cuda
def test_hot_resolve_follows_the_claim_rules():
    """Hit, miss, the decode row's page, a slot hit last step, an idle one, one claim for a page two
    rows share, one for two pages on one slot, and the budget; each launch also passes check_hot_step."""
    pool = 320
    # logical page p of either request sits on slot p % 8, so the same page of both requests collides
    table = [[8 * (p + 1) + p % 8 for p in range(16)], [128 + 9 * p for p in range(16)]]
    h = HotHarness(table, hot_pages=8, pool_pages=pool)

    seq = [3 * PAGE_SIZE + 5, 6 * PAGE_SIZE + 1]
    rows = [(0, hot_tokens([0, 1, 2, 3])), (1, hot_tokens([4]))]
    first = h.step(rows, seq, budget=4)
    # request 0's page 3 holds its decode row: read in place, never cached, although its slot is free
    assert first["changed"] == {0: hot_tag(8, first["step"]), 1: hot_tag(17, first["step"]), 2: hot_tag(26, first["step"]), 4: hot_tag(164, first["step"])}
    assert first["xlat"] == {(0, 0): 8, (0, 1): 17, (0, 2): 26, (0, 3): 35, (1, 4): 164}

    again = h.step(rows, seq, budget=4)
    assert again["claims"] == 0
    assert again["xlat"] == {(0, 0): pool, (0, 1): pool + 1, (0, 2): pool + 2, (0, 3): 35, (1, 4): pool + 4}

    # slot 1 was hit last step: request 1's page 1 reads in place, then takes the slot once it sat idle a step
    rows = [(0, hot_tokens([0])), (1, hot_tokens([1]))]
    kept = h.step(rows, seq, budget=4)
    assert kept["claims"] == 0 and kept["xlat"] == {(0, 0): pool, (1, 1): 137}
    taken = h.step(rows, seq, budget=4)
    assert taken["changed"] == {1: hot_tag(137, taken["step"])}
    # a slot claimed last step is kept too
    held = h.step([(0, hot_tokens([1])), (1, hot_tokens([1]))], seq, budget=4)
    assert held["claims"] == 0 and held["xlat"] == {(0, 1): 17, (1, 1): pool + 1}

    # two verify rows share request 1's page 5; request 0's pages 6 and 14 collide on slot 6
    seq = [15 * PAGE_SIZE + 5, 6 * PAGE_SIZE + 5]
    shared = h.step([(0, hot_tokens([6, 14])), (1, hot_tokens([5])), (1, hot_tokens([5, 6]))], seq, budget=4)
    assert shared["claims"] == 2 and shared["changed"][5] == hot_tag(173, shared["step"])
    assert (shared["changed"][6] & HOT_PAGE_BITS) - 1 in (62, 126)
    assert shared["xlat"] == {(0, 6): 62, (0, 14): 126, (1, 5): 173, (1, 6): 182}

    # four free slots miss under a budget of two: all four claim, two load
    capped = h.step([(0, hot_tokens([3, 7, 10, 12]))], [16 * PAGE_SIZE + 5, 0], budget=2)
    assert capped["claims"] == 4 and len(capped["changed"]) == 2


@requires_cuda
@pytest.mark.parametrize("fmt_name", ["none", "nvfp4"])
@pytest.mark.parametrize("graph", [False, True], ids=["eager", "graph"])
def test_hot_cache_tracks_the_reference_over_many_steps(fmt_name: str, graph: bool):
    """Four slots and a budget of two for 30 steps: 12 of three requests contending, then a new owner
    rewrites one request's pages, then 18 where one request at a time selects three pages, so every
    switch evicts the last one's slots. Every launch matches check_hot_step and every filled slot
    holds its page's host bytes, also under graph replay."""
    import random

    rng = random.Random(7)
    bs, pages, pool = 3, 12, 48
    table = torch.randperm(pool, generator=torch.Generator().manual_seed(7))[: bs * pages].view(bs, pages).tolist()
    # wide enough that a dense row crosses the kernel's 512-column tiles
    h = HotHarness(table, hot_pages=4, pool_pages=pool, fmt_name=fmt_name, width=1100)
    if graph:
        h.capture(rows=2 * bs, tokens=pages * PAGE_SIZE + 2 * bs, budget=2)
    seq = [rng.randrange(9 * PAGE_SIZE + 1, 10 * PAGE_SIZE)] + [rng.randrange(3 * PAGE_SIZE, 6 * PAGE_SIZE) for _ in range(bs - 1)]
    hits = evicted = 0
    focus = [[] for _ in range(bs)]
    for step in range(30):
        out_loc = []
        if step == 12:
            # request 2's pages go to a new owner, whose prefill rewrites all of them
            seq[2] = rng.randrange(2 * PAGE_SIZE, 3 * PAGE_SIZE)
            out_loc += [table[2][p] * PAGE_SIZE + offset for p in range(pages) for offset in range(PAGE_SIZE)]
        phase = (step - 12) // 3 if step >= 12 else None
        rows = []
        for request in range(bs):
            count = 2 if graph else rng.randint(1, 3)
            seq[request] += count
            out_loc += [table[request][pos // PAGE_SIZE] * PAGE_SIZE + pos % PAGE_SIZE for pos in range(seq[request] - count, seq[request])]
            live = -(-seq[request] // PAGE_SIZE)
            if phase is None and (step % 3 == 0 or not focus[request]):
                focus[request] = rng.sample(range(live), min(live, 5))
            if phase is not None and (step - 12) % 3 == 0:
                # only the active request selects cached pages; the others read their decode page in place
                final = range(max(live - 2, 1))
                focus[request] = rng.sample(final, min(len(final), 3)) if phase % bs == request else [live - 1]
            for row in range(count):
                if phase is None and request == 0 and row == 0 and step % 4 == 0:
                    # 60 tokens of each of nine full pages: a page's run straddles column 512
                    chosen = sorted(rng.sample(range(live - 1), 9))
                    tokens = [p * PAGE_SIZE + offset for p in chosen for offset in range(60)]
                else:
                    chosen = set(focus[request])
                    if phase is None:
                        chosen = set(focus[request][: rng.randint(1, len(focus[request]))]) | set(rng.sample(range(live), min(live, 2)))
                    tokens = []
                    for p in sorted(chosen):
                        room = min(PAGE_SIZE, seq[request] - p * PAGE_SIZE)
                        tokens += [p * PAGE_SIZE + offset for offset in sorted(rng.sample(range(room), rng.randint(1, room)))]
                rows.append((request, tokens))
        result = h.step(rows, seq, out_loc, budget=2)
        hits += result["hits"]
        evicted += result["evicted"] if phase is not None else 0
    assert evicted >= 4 and hits >= 10, (evicted, hits)


@requires_cuda
def test_hot_write_invalidates_the_page():
    """A cached page that a forward writes (a freed page's new owner) misses from that forward on and is loaded again with its new bytes."""
    h = HotHarness([[5, 6, 7]], hot_pages=4, pool_pages=16)
    rows, seq = [(0, hot_tokens([0, 1]))], [2 * PAGE_SIZE + 1]
    h.step(rows, seq)
    assert h.step(rows, seq)["xlat"] == {(0, 0): 16 + 1, (0, 1): 16 + 2}
    rewritten = h.step(rows, seq, out_loc=[5 * PAGE_SIZE + 9])
    assert rewritten["xlat"] == {(0, 0): 5, (0, 1): 16 + 2}
    assert rewritten["changed"] == {1: hot_tag(5, rewritten["step"])}


@requires_cuda
def test_hot_entry_loaded_this_step_is_not_a_hit():
    """A slot claimed earlier in a forward gets its bytes only at that layer's fill, so a later lookup in the same forward reads in place."""
    h = HotHarness([[5, 6, 7]], hot_pages=4, pool_pages=16)
    rows, seq = [(0, hot_tokens([0]))], [2 * PAGE_SIZE + 1]
    first = h.step(rows, seq, fill=False)
    assert first["changed"] == {1: hot_tag(5, first["step"])}
    # a second launch in the same forward, like the next warm-up segment
    second = h.step(rows, seq, begin=False)
    assert second["xlat"] == {(0, 0): 5} and second["claims"] == 0
    assert h.step(rows, seq)["xlat"] == {(0, 0): 16 + 1}


@requires_cuda
def test_hot_warmup_prefers_the_newest_rows():
    """A finished prefill warms the cache newest rows first: where an older row's page shares a slot
    with a newer row's, the newer page is loaded; rows before the last 512, and a request whose
    prefill goes on, load nothing."""
    from types import SimpleNamespace

    from freetoken.attention.qsa_host_decode import warm_from_prefill
    from freetoken.kernel.triton.qsa.residency import hot_begin_forward

    # request 0's pages 0..3 sit on slots 1, 1, 2, 3; request 1's page 0 on slot 0
    table = [[5, 9, 10, 7, 16, 17, 18, 19, 20, 21], [12, 22, 23, 24, 25, 26, 27, 28, 29, 30]]
    h = HotHarness(table, hot_pages=4, pool_pages=32, width=8)
    # rows of request 0, oldest first: 88 before the last 512, then the oldest 256, 192 more, the newest 64
    pages = [3] * 88 + [2] * 256 + [1] * 192 + [0] * 64 + [0] * 100
    indices = torch.tensor([hot_tokens([p]) + [-1] * 6 for p in pages], dtype=torch.int32, device=h.device)
    token_to_req = torch.tensor([0] * 600 + [1] * 100, dtype=torch.int32, device=h.device)
    md = SimpleNamespace(
        qo_indptr_cpu=torch.tensor([0, 600, 700], dtype=torch.int32),
        block_table=h.block_table,
        seq_lens=torch.tensor([600, 100], dtype=torch.int32, device=h.device),
        cu_seqlens=torch.tensor([0, 600, 700], dtype=torch.int32, device=h.device),
        token_to_req=token_to_req,
    )
    pool = SimpleNamespace(_dense=lambda layer_id: layer_id, k_cache=lambda layer_id: h.kv_alias[0, layer_id])
    backend = SimpleNamespace(kvcache=pool, page_size=PAGE_SIZE)
    batch = SimpleNamespace(reqs=[SimpleNamespace(can_decode=True), SimpleNamespace(can_decode=False)])

    hot_begin_forward(h.tier, torch.empty(0, dtype=torch.int32, device=h.device))
    warm_from_prefill(backend, h.tier, indices, h.layer, md, batch)
    step = int(h.tier.step)
    assert h.tier.tagword[h.layer].tolist() == [0, hot_tag(5, step), hot_tag(10, step), 0]
    h.assert_slots_hold_their_pages()
