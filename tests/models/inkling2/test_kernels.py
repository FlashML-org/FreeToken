"""Inkling 2 kernels against eager references written from the Hugging Face model
(transformers PR #51050, ``modeling_inkling2_loop.py``): the attention with its distance bias,
per-token sinks and output gate; the short convolutions with their inputs carried across prefill
chunks and decode steps; the attention residual."""

from __future__ import annotations

import math

import pytest
import torch
import torch.nn.functional as F

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")

from freetoken.kernel.triton.inkling2 import (  # noqa: E402
    EPI_L2_CLIP,
    EPI_RESIDUAL,
    EPI_RMS_NORM,
    attn_res,
    decode_attention,
    decode_bias,
    extend_attention,
    short_conv,
)
from freetoken.kernel.triton.kv_rows import store_kv_rows  # noqa: E402
from freetoken.kvcache.format import KV_FORMATS  # noqa: E402

DEV = "cuda"
HQ, HKV, D, E = 24, 8, 128, 1024


def _ref_attention(q, k, v, gate, bias, sinks, q_pos, window):
    """One request: q [T, Hq, D] at positions q_pos, keys/values [S, Hkv, D] at positions 0..S-1."""
    S = k.shape[0]
    kk = k.float().repeat_interleave(HQ // HKV, dim=1)
    vv = v.float().repeat_interleave(HQ // HKV, dim=1)
    scores = torch.einsum("thd,shd->hts", q.float(), kk) * D**-0.5
    dist = q_pos[:, None] - torch.arange(S, device=DEV)[None, :]
    inside = (dist >= 0) & (dist < E)
    rel = torch.gather(bias.float(), 2, dist.clamp(0, E - 1)[:, None, :].expand(-1, HQ, -1))
    scores = scores + torch.where(inside[:, None, :], rel, 0.0).transpose(0, 1)
    allowed = dist >= 0
    if window is not None:
        allowed &= dist < window
    scores = scores.masked_fill(~allowed[None], float("-inf"))
    logits = torch.cat([scores, sinks.float().t()[:, :, None]], dim=-1)
    probs = logits.softmax(-1)[..., :-1]
    out = torch.einsum("hts,shd->thd", probs, vv).reshape(q.shape[0], -1)
    return (out.bfloat16().float() * torch.sigmoid(gate.float())).bfloat16()


def _paged(S, kv_format="none"):
    """K/V rows scattered over a larger pool through a shuffled slot list and stored in ``kv_format``: ``(slots, k_cache, v_cache, the kernels' format arguments, the K / V rows they decode, the bf16 K / V rows)``.

    Pool rows outside the slot list, row 0 among them, hold NaN, as recycled memory may, so a read past a request's keys shows up in the output."""
    pool = S + 37
    perm = torch.randperm(pool - 1, device=DEV) + 1
    slots, unused = perm[:S].int(), torch.cat([perm.new_zeros(1), perm[S:]])
    k = torch.randn(pool, HKV, D, device=DEV).bfloat16()
    v = torch.randn(pool, HKV, D, device=DEV).bfloat16()
    k[unused] = v[unused] = float("nan")
    fmt = KV_FORMATS[kv_format]
    if not fmt.quantized:
        return slots, k, v, {}, k, v, k, v
    k_cache, v_cache = (torch.zeros(pool, HKV, D, dtype=fmt.elem_store_dtype, device=DEV) for _ in range(2))
    k_scale, v_scale = (torch.zeros(pool, HKV, 1, dtype=fmt.scale_store_dtype, device=DEV) for _ in range(2))
    store_kv_rows(fmt, k.view(pool, -1), v.view(pool, -1), torch.arange(pool, device=DEV), k_cache, v_cache, k_scale, v_scale)
    k_scale[unused] = v_scale[unused] = float("nan")

    def decoded(codes, scale):
        elems = codes.view(fmt.elem_dtype) if fmt.elem_dtype != codes.dtype else codes
        return elems.float() * scale

    quant = dict(kv_format=fmt, k_scale=k_scale, v_scale=v_scale)
    return slots, k_cache, v_cache, quant, decoded(k_cache, k_scale), decoded(v_cache, v_scale), k, v


@pytest.mark.parametrize("kv_format", ["none", "fp8_per_token_head", "int8_per_token_head"])
@pytest.mark.parametrize("window", [None, 300])
# a long prefix ends in keys past the bias extent; a long chunk also attends to its own keys past it
@pytest.mark.parametrize("prefix, T", [(1100, 333), (200, 1500)])
def test_extend_attention_over_a_cached_prefix(window, kv_format, prefix, T):
    torch.manual_seed(0)
    S = prefix + T
    slots, k_cache, v_cache, quant, k_rows, v_rows, k, v = _paged(S, kv_format)
    # this chunk's own keys come from its K/V rows, only the prefix from the cache
    chunk = slots[prefix:].long()
    quant.update(k_extend=k[chunk], v_extend=v[chunk])
    k_rows, v_rows = k_rows.float(), v_rows.float()
    k_rows[chunk], v_rows[chunk] = k[chunk].float(), v[chunk].float()
    q = torch.randn(T, HQ, D, device=DEV).bfloat16()
    gate = torch.randn(T, HQ * D, device=DEV).bfloat16()
    bias = torch.randn(T, HQ, E, device=DEV).bfloat16()
    sinks = torch.randn(T, HQ, device=DEV) + 6
    out = torch.empty(T, HQ * D, device=DEV, dtype=torch.bfloat16)
    i32 = dict(dtype=torch.int32, device=DEV)
    # two bias windows: the second launch must only write its own rows
    for lo, hi in ((0, 200), (200, T)):
        extend_attention(
            q, k_cache, v_cache, gate, bias[lo:hi].contiguous(), sinks, torch.tensor([0, T], **i32), torch.tensor([0, S], **i32),
            slots, torch.tensor([prefix], **i32), T, D**-0.5, window, E, out, row_lo=lo, row_hi=hi, **quant,
        )
    want = _ref_attention(q, k_rows[slots.long()], v_rows[slots.long()], gate, bias, sinks, prefix + torch.arange(T, device=DEV), window)
    torch.testing.assert_close(out.float(), want.float(), atol=2e-2, rtol=2e-2)


@pytest.mark.parametrize("kv_format", ["none", "fp8_per_token_head", "int8_per_token_head"])
@pytest.mark.parametrize("window", [None, 300])
@pytest.mark.parametrize("splits", [(), (60, 100)])
def test_extend_attention_batches_requests(window, kv_format, splits):
    torch.manual_seed(4)
    # (prefix, chunk): a fresh prompt, a chunk shorter than one 42-token tile, a long prefix
    reqs = [(0, 50), (5, 17), (1100, 90)]
    lens = [p + t for p, t in reqs]
    slots, k_cache, v_cache, quant, k_rows, v_rows, k, v = _paged(sum(lens), kv_format)
    i32 = dict(dtype=torch.int32, device=DEV)
    kv_indptr = torch.tensor([0, *torch.tensor(lens).cumsum(0).tolist()], **i32)
    qo_indptr = torch.tensor([0, *torch.tensor([t for _, t in reqs]).cumsum(0).tolist()], **i32)
    chunk = torch.cat([slots[kv_indptr[i] + p : kv_indptr[i + 1]] for i, (p, _) in enumerate(reqs)]).long()
    quant.update(k_extend=k[chunk], v_extend=v[chunk])
    k_rows, v_rows = k_rows.float(), v_rows.float()
    k_rows[chunk], v_rows[chunk] = k[chunk].float(), v[chunk].float()
    T = int(qo_indptr[-1])
    q = torch.randn(T, HQ, D, device=DEV).bfloat16()
    gate = torch.randn(T, HQ * D, device=DEV).bfloat16()
    bias = torch.randn(T, HQ, E, device=DEV).bfloat16()
    sinks = torch.randn(T, HQ, device=DEV) + 6
    out = torch.empty(T, HQ * D, device=DEV, dtype=torch.bfloat16)
    # request 0 (rows 0..49) ends inside a tile that reaches past split 60; split 100 cuts request 2
    bounds = [0, *splits, T]
    for lo, hi in zip(bounds[:-1], bounds[1:]):
        extend_attention(
            q, k_cache, v_cache, gate, bias[lo:hi].clone(), sinks, qo_indptr, kv_indptr, slots,
            torch.tensor([p for p, _ in reqs], **i32), max(t for _, t in reqs), D**-0.5, window, E, out,
            row_lo=lo, row_hi=hi, **quant,
        )
    for i, (p, t) in enumerate(reqs):
        rows = slots[kv_indptr[i] : kv_indptr[i + 1]].long()
        lo, hi = int(qo_indptr[i]), int(qo_indptr[i + 1])
        want = _ref_attention(q[lo:hi], k_rows[rows], v_rows[rows], gate[lo:hi], bias[lo:hi], sinks[lo:hi],
                              p + torch.arange(t, device=DEV), window)
        torch.testing.assert_close(out[lo:hi].float(), want.float(), atol=2e-2, rtol=2e-2)


def wide_pairs():
    """[33, 600] pairs that make the 4-request decode batch at least as wide as a wave of 4-warp stage 1 CTAs per KV head, so every full-layer request takes one split."""
    props = torch.cuda.get_device_properties(DEV)
    return -(-props.multi_processor_count * (props.max_threads_per_multi_processor // 128) // HKV // 2)


@pytest.mark.parametrize("kv_format", ["none", "fp8_per_token_head", "int8_per_token_head"])
@pytest.mark.parametrize("window", [None, 300])
@pytest.mark.parametrize("wide", [False, True])
# query rows per request, as a verify step's k + 1; the one-key request keeps one
@pytest.mark.parametrize("rows", [1, 2, 8])
def test_decode_attention_splits_match_the_reference(window, kv_format, wide, rows):
    torch.manual_seed(1)
    lens = [1, 290, 1500, 4000]
    if wide:
        lens += [33, 600] * wide_pairs()
    q_lens = [min(rows, n) for n in lens]
    B, T = len(lens), sum(q_lens)
    slots, k_cache, v_cache, quant, k_rows, v_rows, _, _ = _paged(sum(lens), kv_format)
    i32 = dict(dtype=torch.int32, device=DEV)
    indptr = torch.tensor([0, *torch.tensor(lens).cumsum(0).tolist()], **i32)
    qo_indptr = torch.tensor([0, *torch.tensor(q_lens).cumsum(0).tolist()], **i32)
    q = torch.randn(T, HQ, D, device=DEV).bfloat16()
    gate = torch.randn(T, HQ * D, device=DEV).bfloat16()
    rel = torch.randn(T, HQ, 16, device=DEV).bfloat16()
    rel_proj = (torch.randn(16, E, device=DEV) / 4).bfloat16()
    bias = (rel.float() @ rel_proj.float()).bfloat16()
    sinks = torch.randn(T, HQ, device=DEV) + 6
    out = torch.empty(T, HQ * D, device=DEV, dtype=torch.bfloat16)
    multi = dict(qo_indptr=qo_indptr, max_q_len=rows) if rows > 1 else {}
    rows_bias = decode_bias(rel, rel_proj, indptr, window, **multi)
    decode_attention(q, k_cache, v_cache, gate, rows_bias, sinks, indptr, slots, D**-0.5, window, E, out, **quant, **multi)
    # a request's rows are its newest keys
    pos = torch.cat([torch.arange(n - t, n, device=DEV) for n, t in zip(lens, q_lens)])
    for b in range(B):
        keys = slots[indptr[b] : indptr[b + 1]].long()
        lo, hi = int(qo_indptr[b]), int(qo_indptr[b + 1])
        want = _ref_attention(q[lo:hi], k_rows[keys], v_rows[keys], gate[lo:hi], bias[lo:hi], sinks[lo:hi], pos[lo:hi], window)
        torch.testing.assert_close(out[lo:hi].float(), want.float(), atol=2e-2, rtol=2e-2)
    if rows == 1:
        return
    # one-row decodes of the same cache, each seeing the keys up to its own row
    req = torch.repeat_interleave(torch.arange(B), torch.tensor(q_lens)).tolist()
    seen = torch.cat([slots[int(indptr[b]) : int(indptr[b]) + p + 1] for b, p in zip(req, pos.tolist())])
    single = torch.empty_like(out)
    single_indptr = torch.cat([pos.new_zeros(1), (pos + 1).cumsum(0)]).int()
    decode_attention(q, k_cache, v_cache, gate, decode_bias(rel, rel_proj, single_indptr, window), sinks, single_indptr, seen,
                     D**-0.5, window, E, single, **quant)
    torch.testing.assert_close(out.float(), single.float(), atol=2e-2, rtol=2e-2)
    if kv_format == "none":
        # the prefill path over the same keys, the rows' own taken from the cache
        own = torch.cat([slots[indptr[b + 1] - t : indptr[b + 1]] for b, t in enumerate(q_lens)]).long()
        ext = torch.empty_like(out)
        extend_attention(q, k_cache, v_cache, gate, bias, sinks, qo_indptr, indptr, slots,
                         torch.tensor([n - t for n, t in zip(lens, q_lens)], **i32), rows, D**-0.5, window, E, ext,
                         k_extend=k_cache[own], v_extend=v_cache[own])
        torch.testing.assert_close(out.float(), ext.float(), atol=2e-2, rtol=2e-2)


def _ref_conv(x, weight, scale, dyn=None, head_dim=128):
    """``(sum_lag w[c, lag] x[t - lag] + x) * scale`` over a whole sequence starting from zeros, bf16-rounded."""
    xf = x.float()
    T, C = xf.shape
    padded = F.pad(xf.t(), (weight.shape[1] - 1, 0))
    windows = padded.unfold(-1, weight.shape[1], 1).flip(-1)  # [C, T, lag]
    taps = weight[:, None, :].expand(C, T, -1)
    if dyn is not None:
        taps = taps + dyn.float().repeat_interleave(head_dim, dim=1).transpose(0, 1)
    return ((windows * taps).sum(-1).t() + xf).mul(scale).bfloat16()


class _Rows:
    """Per-token conv rows behind full slots, as the KV pool keeps them: a request gets rows only
    where its cache manager gives them, every other slot maps to row 0, filled with NaN so a read
    the cache did not plan shows up in the output."""

    def __init__(self, C, num_slots=128, num_rows=64):
        self.rows = torch.full((num_rows, C), float("nan"), device=DEV).bfloat16()
        self.row_map = torch.zeros(num_slots + 1, dtype=torch.int64, device=DEV)
        self.next = 1

    def give(self, slots):
        n = slots.numel()
        self.row_map[slots.long()] = torch.arange(self.next, self.next + n, device=DEV)
        self.next += n


@pytest.mark.parametrize("dynamic", [False, True])
def test_short_conv_carries_its_inputs_across_chunks_and_decode(dynamic):
    torch.manual_seed(2)
    T, C, K = 40, 1024, 4
    scale = 1 / math.sqrt((2 * K if dynamic else K) + 1)
    x = torch.randn(T, C, device=DEV).bfloat16()
    w = torch.randn(C, K, device=DEV) * 0.4
    dyn = torch.randn(T, C // 128, K, device=DEV).bfloat16() if dynamic else None
    want = _ref_conv(x, w, scale, dyn)
    # two requests in one batch: request 0 prefills x in two chunks then decodes, request 1 is a fresh short prompt
    i32 = dict(dtype=torch.int32, device=DEV)
    rows = _Rows(C)
    perm = torch.randperm(128, device=DEV).int()
    slots0, slots1 = perm[:T], perm[T : T + 5]
    got = []
    for lo, hi in ((0, 2), (2, 30)):
        n = hi - lo
        rows.give(slots0[max(lo, hi - (K - 1)) : hi])  # only the chunk's tail, which the next chunk reads
        xs = torch.cat([x[lo:hi], x[:5]])
        ds = torch.cat([dyn[lo:hi], dyn[:5]]) if dynamic else None
        y = short_conv(xs, w, rows.rows, rows.row_map, torch.cat([slots0[:hi], slots1]), torch.tensor([0, hi, hi + 5], **i32),
                       torch.tensor([lo, 0], **i32), scale, decode=False, q_to_req=torch.tensor([0] * n + [1] * 5, **i32),
                       cu_q=torch.tensor([0, n, n + 5], **i32), dynamic=ds)
        got.append(y[:n])
        torch.testing.assert_close(y[n:].float(), want[:5].float(), atol=1e-2, rtol=1e-2)
    for t in range(30, T):
        rows.give(slots0[t : t + 1])
        got.append(short_conv(x[t : t + 1], w, rows.rows, rows.row_map, slots0[: t + 1], torch.tensor([0, t + 1], **i32),
                              torch.tensor([t], **i32), scale, decode=True, dynamic=dyn[t : t + 1] if dynamic else None))
    torch.testing.assert_close(torch.cat(got).float(), want.float(), atol=1e-2, rtol=1e-2)


@pytest.mark.parametrize("dynamic", [False, True])
def test_short_conv_verify_rows_match_decode_steps(dynamic):
    """A verify step runs each request's k + 1 rows as one chunk: bit for bit what k + 1 decode steps give. After a rollback
    the next step reads inputs from the middle of the step before (its accepted tokens), where a prefill's next chunk only
    reads the tail of the chunk before it."""
    torch.manual_seed(5)
    C, K, R, n = 1024, 4, 8, 3  # rows per request, accepted rows of the first step
    scale = 1 / math.sqrt((2 * K if dynamic else K) + 1)
    w = torch.randn(C, K, device=DEV) * 0.4
    i32 = dict(dtype=torch.int32, device=DEV)
    prompts = (13, 6)
    # each request's inputs: its prompt, the n accepted tokens, then the next step's R tokens
    xs = [torch.randn(p + n + R, C, device=DEV).bfloat16() for p in prompts]
    dyns = [torch.randn(p + n + R, C // 128, K, device=DEV).bfloat16() if dynamic else None for p in prompts]
    # the first step's rejected drafts
    bad_x = torch.randn(2, R - n, C, device=DEV).bfloat16()
    bad_dyn = torch.randn(2, R - n, C // 128, K, device=DEV).bfloat16()
    rows = _Rows(C)
    perm = torch.randperm(128, device=DEV).int()
    tables = [perm[: prompts[0] + R], perm[prompts[0] + R : sum(prompts) + 2 * R]]
    fresh = perm[sum(prompts) + 2 * R :]

    def layout(tables, lens):
        return torch.cat([t[:m] for t, m in zip(tables, lens)]), torch.tensor([0, lens[0], sum(lens)], **i32)

    def verify(tables, starts, x, dyn):
        kv, indptr = layout(tables, [s + R for s in starts])
        return short_conv(x, w, rows.rows, rows.row_map, kv, indptr, torch.tensor(starts, **i32), scale, decode=False,
                          q_to_req=torch.tensor([0] * R + [1] * R, **i32), cu_q=torch.tensor([0, R, 2 * R], **i32), dynamic=dyn)

    def decode_steps(tables, starts, x, dyn, buf):
        kv, indptr = layout(tables, [s + R for s in starts])
        out = [short_conv(x[[r, R + r]], w, buf, rows.row_map, kv, indptr, torch.tensor([s + r for s in starts], **i32), scale,
                          decode=True, dynamic=None if dyn is None else dyn[[r, R + r]]) for r in range(R)]
        return torch.stack(out, 1).flatten(0, 1)

    # the prompts, with rows for their tails only, as the cache gives them
    for t, p in zip(tables, prompts):
        rows.give(t[p - (K - 1) : p])
    kv, indptr = layout(tables, prompts)
    y = short_conv(torch.cat([x[:p] for x, p in zip(xs, prompts)]), w, rows.rows, rows.row_map, kv, indptr,
                   torch.tensor([0, 0], **i32), scale, decode=False, q_to_req=torch.tensor([0] * prompts[0] + [1] * prompts[1], **i32),
                   cu_q=indptr, dynamic=torch.cat([d[:p] for d, p in zip(dyns, prompts)]) if dynamic else None)
    got = [[y[: prompts[0]]], [y[prompts[0] :]]]
    # the decode steps keep their rows apart, so they read only what they wrote themselves
    step_rows = rows.rows.clone()

    # step 1: every verify row gets a row; n of R accepted
    for t, p in zip(tables, prompts):
        rows.give(t[p : p + R])
    x1 = torch.cat([torch.cat([x[p : p + n], bad_x[b]]) for b, (x, p) in enumerate(zip(xs, prompts))])
    d1 = torch.cat([torch.cat([d[p : p + n], bad_dyn[b]]) for b, (d, p) in enumerate(zip(dyns, prompts))]) if dynamic else None
    y1 = verify(tables, prompts, x1, d1)
    torch.testing.assert_close(y1, decode_steps(tables, prompts, x1, d1, step_rows), atol=0, rtol=0)
    for b in range(2):
        got[b].append(y1[b * R : b * R + n])

    # the rollback drops the rejected positions' rows; step 2 starts after the accepted ones, on new slots
    for t, p in zip(tables, prompts):
        rows.row_map[t[p + n : p + R].long()] = 0
    tables = [torch.cat([t[: p + n], fresh[b * R : (b + 1) * R]]) for b, (t, p) in enumerate(zip(tables, prompts))]
    starts = [p + n for p in prompts]
    for t, s in zip(tables, starts):
        rows.give(t[s : s + R])
    x2 = torch.cat([x[s : s + R] for x, s in zip(xs, starts)])
    d2 = torch.cat([d[s : s + R] for d, s in zip(dyns, starts)]) if dynamic else None
    y2 = verify(tables, starts, x2, d2)
    torch.testing.assert_close(y2, decode_steps(tables, starts, x2, d2, step_rows), atol=0, rtol=0)
    for b in range(2):
        got[b].append(y2[b * R : (b + 1) * R])
        torch.testing.assert_close(torch.cat(got[b]).float(), _ref_conv(xs[b], w, scale, dyns[b]).float(), atol=1e-2, rtol=1e-2)


def test_short_conv_epilogues():
    torch.manual_seed(3)
    T, C, K = 24, 1024, 4
    x = torch.randn(T, C, device=DEV).bfloat16() * 4
    w = torch.randn(C, K, device=DEV) * 0.4
    i32 = dict(dtype=torch.int32, device=DEV)
    rows = _Rows(C)
    meta = dict(decode=False, q_to_req=torch.zeros(T, **i32), cu_q=torch.tensor([0, T], **i32))
    args = (rows.rows, rows.row_map, torch.arange(T, **i32), torch.tensor([0, T], **i32), torch.tensor([0], **i32))
    conv = _ref_conv(x, w, 0.5).float().view(T, -1, 128)
    norm = conv.norm(dim=-1, keepdim=True)
    clipped = short_conv(x, w, *args, 0.5, epilogue=EPI_L2_CLIP, epi_arg=3.0, **meta)
    torch.testing.assert_close(clipped.float().view(T, -1, 128), conv * (3.0 / (norm + 1e-6)).clamp(max=1.0), atol=2e-2, rtol=2e-2)
    normed = short_conv(x, w, *args, 0.5, epilogue=EPI_RMS_NORM, epi_arg=1e-6, **meta)
    torch.testing.assert_close(normed.float().view(T, -1, 128), conv * torch.rsqrt(conv.square().mean(-1, keepdim=True) + 1e-6), atol=2e-2, rtol=2e-2)
    r1, r2 = torch.randn(T, C, device=DEV).bfloat16(), torch.randn(T, C, device=DEV).bfloat16()
    added = short_conv(x, w, *args, 0.5, epilogue=EPI_RESIDUAL, residual=r1, residual2=r2, **meta)
    torch.testing.assert_close(added.float(), (r1.float() + r2.float() + conv.view(T, C)).bfloat16().float(), atol=0, rtol=0)


def _ref_attn_res(sources, queries):
    stacked = torch.stack([s.float() for s in sources], dim=1)
    n = stacked * torch.rsqrt(stacked.square().mean(-1, keepdim=True) + 1e-6)
    p = torch.einsum("tsh,qh->tqs", n, queries).mul(n.shape[-1] ** -0.5).softmax(-1)
    return torch.einsum("tqs,tsh->qth", p, n)


@pytest.mark.parametrize("num_blocks", [0, 1, 4])
def test_attn_res_mixes_normalized_sources(num_blocks):
    torch.manual_seed(4)
    T, H = 37, 2304
    blocks = torch.randn(T, 4, H, device=DEV).bfloat16() * 3
    x, h = torch.randn(T, H, device=DEV).bfloat16(), torch.randn(T, H, device=DEV).bfloat16()
    queries = torch.randn(3, H, device=DEV) * 0.05
    weight = torch.randn(3, H, device=DEV).bfloat16()
    sources = [blocks[:, i] for i in range(num_blocks)] + [x.float() + h.float()]
    want = _ref_attn_res(sources, queries)
    got = attn_res(blocks, num_blocks, x, queries, partial2=h)
    torch.testing.assert_close(got, want, atol=1e-4, rtol=1e-4)
    normed = attn_res(blocks, num_blocks, x, queries, partial2=h, norm_weight=weight, out_dtype=torch.bfloat16)
    want_n = want * torch.rsqrt(want.square().mean(-1, keepdim=True) + 1e-6) * weight.float()[:, None]
    torch.testing.assert_close(normed.float(), want_n.bfloat16().float(), atol=2e-2, rtol=2e-2)


def prologue_pool(kv_format, C, num_slots, num_rows):
    """A real hybrid pool with one window (layer 0) and one global (layer 1) visit and the conv state rows beside them."""
    from freetoken.distributed import set_tp_info, try_get_tp_info
    from freetoken.kvcache.hybrid_swa_pool import HybridSWAKVCache
    from freetoken.models.config import KVCacheGroupSpec, WindowStateSpec

    if try_get_tp_info() is None:
        set_tp_info(rank=0, size=1)
    pool = HybridSWAKVCache(
        groups=(KVCacheGroupSpec("full", (1,), HKV, D, None), KVCacheGroupSpec("swa", (0,), HKV, D, E)),
        num_layers=2, num_full_pages=num_slots, page_size=1, dtype=torch.bfloat16, device=torch.device(DEV),
        num_swa_tokens=num_slots // 2, kv_format=KV_FORMATS[kv_format],
        window_states=(WindowStateSpec("conv", (2 * C + 64,), (0, 1), 3, torch.bfloat16),), num_state_rows=(num_rows,),
    )
    rows, _ = pool.state_rows("conv")
    rows.fill_(float("nan"))
    for buf in (pool.full_kv_pool.buffer, pool.swa_kv_pool.buffer):
        buf.view(torch.uint8).fill_(0xFF)
    return pool


@pytest.mark.parametrize("kv_format", ["none", "fp8_per_token_head", "int8_per_token_head"])
@pytest.mark.parametrize("window", [True, False])
# one row per request is a decode step, more a verify step's k + 1
# requests past the bias extent, past 8192 where the log scaling starts, a fresh one and several 8-row tiles; or one request alone
@pytest.mark.parametrize("rows, prefixes", [(r, [1, 6, 9000, 1500] + list(range(20, 27))) for r in (1, 2, 4, 8)] + [(8, [9000])],
                         ids=["1", "2", "4", "8", "8-alone"])
def test_attention_prologue_matches_the_unfused_kernels(window, kv_format, rows, prefixes):
    """The fused prologue of two decode or verify steps, with a rollback between the verify steps, gives the bits of
    q_prep, both short_conv, the pool's store_kv and decode_bias: q, bias, sinks, every KV slot and every conv row."""
    from freetoken.kernel.triton.inkling2 import q_prep
    from freetoken.kernel.triton.inkling2_prologue import attention_prologue

    torch.manual_seed(6)
    C, K, DR, R = HKV * D, 4, 16, rows
    layer = 0 if window else 1
    i32 = dict(dtype=torch.int32, device=DEV)
    B = len(prefixes)
    num_slots = 2 * sum(prefixes) + 4 * B * R + 64
    pool = prologue_pool(kv_format, C, num_slots, num_rows=B * (K - 1 + 3 * R) + 8)
    state, row_map = pool.state_rows("conv")
    k_rows, v_rows = state[layer, :, :C], state[layer, :, C : 2 * C]
    perm = (torch.randperm(num_slots - 1, device=DEV) + 1).int()
    tables, used = [], 0
    for p in prefixes:
        tables.append(perm[used : used + p])
        used += p
        # the tail a decode step reads, as the cache keeps it
        tail = tables[-1][max(0, p - (K - 1)) :]
        pool.alloc_window(2, tail)
        state[:, row_map[tail.long()]] = torch.randn(len(tail), state.shape[-1], device=DEV).bfloat16()

    q_scale = (torch.rand(HQ, 1, device=DEV) * 3 + 0.5).expand(HQ, D).bfloat16().contiguous()
    rel_scale = (torch.rand(HQ, 1, device=DEV) * 3 + 0.5).expand(HQ, DR).bfloat16().contiguous()
    rel_proj = torch.randn(DR, E, device=DEV).bfloat16()
    k_conv, v_conv = torch.randn(C, K, device=DEV) * 0.4, torch.randn(C, K, device=DEV) * 0.4
    dyn = 0 if window else HKV * K
    scale = 1 / math.sqrt((K if window else 2 * K) + 1)
    rel_off, sink_off = HQ * D, HQ * D + HQ * DR + HQ * D
    args = dict(q_clip=22.627416997969522, rel_clip=8.0, log_scaling=None if window else (8192.0, 0.1))
    fmt = KV_FORMATS[kv_format]
    k_cache, v_cache = pool.k_cache(layer).view(-1, HKV, D), pool.v_cache(layer).view(-1, HKV, D)
    swa_map = pool.full_to_swa_index_mapping if window else None
    tracked = [state, pool.full_kv_pool.buffer, pool.swa_kv_pool.buffer]
    tracked += [s for s in (pool.full_kv_pool.scale_buffer, pool.swa_kv_pool.scale_buffer) if s is not None]

    def step(starts):
        T = B * R
        new = [perm[used + b * R : used + (b + 1) * R] for b in range(B)]
        for b in range(B):
            tables[b] = torch.cat([tables[b][: starts[b]], new[b]])
        out_loc = torch.cat(new)
        pool.alloc_swa(out_loc)
        pool.alloc_window(2, out_loc)
        indices = torch.cat(tables)
        indptr = torch.tensor([0, *torch.tensor([s + R for s in starts]).cumsum(0).tolist()], **i32)
        prefix_lens = torch.tensor(starts, **i32)
        positions = torch.cat([torch.arange(s, s + R, **i32) for s in starts])
        meta = dict(decode=R == 1, q_to_req=torch.arange(B, **i32).repeat_interleave(R), cu_q=torch.arange(B + 1, **i32) * R)
        # large rows clip, small ones do not
        mag = torch.rand(T, 1, device=DEV) * 3 + 0.2
        qs = (torch.randn(T, sink_off + HQ, device=DEV) * mag).bfloat16()
        ks = (torch.randn(T, C + dyn, device=DEV) * mag * 4).bfloat16()
        vs = (torch.randn(T, C + dyn, device=DEV) * mag).bfloat16()
        before = [t.clone() for t in tracked]

        q, rel, sinks = q_prep(qs, q_scale, rel_scale, positions, rel_off=rel_off, sink_off=sink_off, **args)
        conv = dict(decode=R == 1, q_to_req=meta["q_to_req"], cu_q=meta["cu_q"], head_dim=D)
        k = short_conv(ks[:, :C], k_conv, k_rows, row_map, indices, indptr, prefix_lens, scale, epilogue=EPI_L2_CLIP,
                       epi_arg=args["q_clip"], dynamic=None if window else ks[:, C:].view(T, HKV, K), **conv)
        v = short_conv(vs[:, :C], v_conv, v_rows, row_map, indices, indptr, prefix_lens, scale, epilogue=EPI_RMS_NORM,
                       epi_arg=1e-6, dynamic=None if window else vs[:, C:].view(T, HKV, K), **conv)
        pool.store_kv(k, v, out_loc, layer)
        bias = decode_bias(rel, rel_proj, indptr, E if window else None, **({} if R == 1 else dict(qo_indptr=meta["cu_q"], max_q_len=R)))
        want = [q, bias, sinks] + [t.clone() for t in tracked]

        for t, b in zip(tracked, before):
            t.copy_(b)
        got = attention_prologue(
            qs, ks, vs, q_scale, rel_scale, rel_proj, k_conv, v_conv, positions, k_rows, v_rows, row_map, indices, indptr,
            prefix_lens, out_loc, k_cache, v_cache, swa_map=swa_map, kv_format=fmt, k_scale=pool.k_scale(layer),
            v_scale=pool.v_scale(layer), rel_off=rel_off, sink_off=sink_off, conv_scale=scale, v_eps=1e-6, dynamic=not window,
            max_q_len=R, sliding_window=E if window else None, **meta, **args,
        )
        for name, a, b in zip(["q", "bias", "sinks", "conv rows", "full kv", "swa kv", "scales", "scales"], list(got) + tracked, want):
            assert torch.equal(a.view(torch.uint8), b.view(torch.uint8)), name
        return new

    starts = prefixes
    new = step(starts)
    used += B * R
    # the rollback keeps n of each request's R rows; the next step reads from the middle of this block
    accepted = [(b % R) + 1 if R > 1 else 1 for b in range(B)]
    for b, n in enumerate(accepted):
        rejected = new[b][n:]
        pool.free_window(2, rejected)
        pool.free_swa(rejected)
    step([s + n for s, n in zip(starts, accepted)])
