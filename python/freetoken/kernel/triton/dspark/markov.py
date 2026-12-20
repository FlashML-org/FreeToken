"""One step of the recurrent Markov head of a DSpark draft: the GRU gate after the step GEMM, and the step's softcapped logits or their argmax."""

from __future__ import annotations

import functools

import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice

from freetoken.kernel.triton.bf16_linear import pdl_enabled

NO_INDEX = tl.constexpr(2147483647)
LOGITS_BLOCK = 1024
# the folded bias GEMV: tl.dot needs 16 rows, and narrow vocab blocks spread the weight reads over the SMs
FOLD_ROW_TILE = 16
FOLD_BLOCK = 128
FOLD_BLOCK_R = 64


@triton.jit
def round_to(x, DTYPE: tl.constexpr):
    return x.to(DTYPE).to(tl.float32)


@triton.jit
def markov_gate_kernel(proj_ptr, context_ptr, context_stride, state_ptr, state_stride, latent_ptr, RANK: tl.constexpr, PDL_TRIGGER: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    if PDL_TRIGGER:
        # the fold kernel launches now and prefetches its weight while this grid runs
        tl.extra.cuda.gdc_launch_dependents()
    c = tl.arange(0, RANK)
    dtype = latent_ptr.dtype.element_ty
    proj = proj_ptr + row * 3 * RANK + c
    context = context_ptr + row * context_stride + c
    gate = round_to(tl.load(context) + tl.load(proj), dtype)
    cand = round_to(tl.load(context + RANK) + tl.load(proj + RANK), dtype)
    out = round_to(tl.load(context + 2 * RANK) + tl.load(proj + 2 * RANK), dtype)
    state = tl.load(state_ptr + row * state_stride + c)
    gate = round_to(tl.div_rn(1.0, 1.0 + libdevice.exp(-gate)), dtype)
    cand = round_to(libdevice.tanh(cand), dtype)
    keep = round_to(gate * state, dtype)
    update = round_to(round_to(1.0 - gate, dtype) * cand, dtype)
    tl.store(state_ptr + row * state_stride + c, round_to(keep + update, dtype))
    tl.store(latent_ptr + row * RANK + c, libdevice.tanh(out).to(dtype))


def markov_gate(proj: torch.Tensor, context: torch.Tensor, state: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
    """GRU gate of ``raw = dtype(context + proj)`` (both fp32 ``[bs, 3*rank]``: gate, candidate, output), rounding each op to ``dtype``.

    ``state`` is fp32 ``[bs, rank]`` holding ``dtype`` values and takes the new state in place; returns ``tanh(output)`` in ``dtype``.
    """
    bs, rank = state.shape
    assert proj.is_contiguous() and proj.shape == (bs, 3 * rank) and context.stride(1) == 1 and state.stride(1) == 1
    assert proj.dtype == context.dtype == state.dtype == torch.float32
    latent = torch.empty(bs, rank, dtype=dtype, device=state.device)
    if bs:
        # NOTE: no fp fusion, so every product rounds like the torch ops this matches bit for bit
        markov_gate_kernel[(bs,)](
            proj, context, context.stride(0), state, state.stride(0), latent, RANK=rank, PDL_TRIGGER=pdl_enabled(), num_warps=4, enable_fp_fusion=False,
        )
    return latent


@triton.jit
def load_fold_tile(fold_weight_ptr, i, i_ok, r0, resident, RANK: tl.constexpr, BLOCK_R: tl.constexpr):
    k = r0 + tl.arange(0, BLOCK_R)
    w_ptr = fold_weight_ptr + i[None, :].to(tl.int64) * RANK + k[:, None]
    # the first blocks stay in L2 for the next step, the rest stream through it
    if resident:
        w = tl.load(w_ptr, mask=i_ok[None, :], other=0.0, eviction_policy="evict_last")
    else:
        w = tl.load(w_ptr, mask=i_ok[None, :], other=0.0, eviction_policy="evict_first")
    return w


@triton.jit
def markov_logits_kernel(
    base_ptr, base_stride, bias_ptr, bias_stride, latent_ptr, latent_stride, fold_weight_ptr, fold_bias_ptr,
    out_ptr, out_stride, part_val_ptr, part_idx_ptr, num_rows, vocab, num_parts, resident_parts, inv_softcap, softcap,
    RANK: tl.constexpr, ROW_TILE: tl.constexpr, BLOCK: tl.constexpr, BLOCK_R: tl.constexpr,
    FOLD: tl.constexpr, STORE: tl.constexpr, SELECT: tl.constexpr, PDL_WAIT: tl.constexpr, PDL_TRIGGER: tl.constexpr,
):
    part = tl.program_id(0)
    i = part * BLOCK + tl.arange(0, BLOCK)
    i_ok = i < vocab
    rows = tl.program_id(1) * ROW_TILE + tl.arange(0, ROW_TILE)
    r_ok = rows < num_rows
    rows = rows.to(tl.int64)
    mask = r_ok[:, None] & i_ok[None, :]
    dtype = base_ptr.dtype.element_ty
    if FOLD:
        resident = part < resident_parts
        w_first = load_fold_tile(fold_weight_ptr, i, i_ok, 0, resident, RANK, BLOCK_R)
        fold_bias = tl.load(fold_bias_ptr + i, mask=i_ok, other=0.0).to(tl.float32)
    if PDL_WAIT:
        # NOTE: only the load-time fold tables above may be read before the wait; the latent, base and bias come from earlier kernels
        tl.extra.cuda.gdc_wait()
    if PDL_TRIGGER:
        tl.extra.cuda.gdc_launch_dependents()
    if FOLD:
        acc = tl.zeros((ROW_TILE, BLOCK), dtype=tl.float32)
        for r0 in tl.static_range(0, RANK, BLOCK_R):
            k = r0 + tl.arange(0, BLOCK_R)
            latent = tl.load(latent_ptr + rows[:, None] * latent_stride + k[None, :], mask=r_ok[:, None], other=0.0)
            if r0 == 0:
                w = w_first
            else:
                w = load_fold_tile(fold_weight_ptr, i, i_ok, r0, resident, RANK, BLOCK_R)
            acc = tl.dot(latent, w, acc)
        bias = round_to(acc + fold_bias[None, :], dtype)
    else:
        bias = tl.load(bias_ptr + rows[:, None] * bias_stride + i[None, :], mask=mask, other=0.0).to(tl.float32)
    x = round_to(tl.load(base_ptr + rows[:, None] * base_stride + i[None, :], mask=mask, other=0.0).to(tl.float32) + bias, dtype)
    y = round_to(libdevice.tanh(x * inv_softcap) * softcap, dtype)
    if STORE:
        tl.store(out_ptr + rows[:, None] * out_stride + i[None, :], y.to(dtype), mask=mask)
    if SELECT:
        y = tl.where(mask, y, float("-inf"))
        best = tl.max(y, axis=1)
        index = tl.min(tl.where(y == best[:, None], i[None, :], NO_INDEX), axis=1)
        tl.store(part_val_ptr + rows * num_parts + part, best, mask=r_ok)
        tl.store(part_idx_ptr + rows * num_parts + part, index, mask=r_ok)


@triton.jit
def markov_argmax_finish_kernel(
    part_val_ptr, part_idx_ptr, num_parts, vocab, tokens_ptr, tokens_stride, embed_ptr, inputs_ptr, inputs_stride,
    RANK: tl.constexpr, BLOCK_P: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    p = tl.arange(0, BLOCK_P)
    p_ok = p < num_parts
    vals = tl.load(part_val_ptr + row * num_parts + p, mask=p_ok, other=float("-inf"))
    idx = tl.load(part_idx_ptr + row * num_parts + p, mask=p_ok, other=NO_INDEX)
    token = tl.min(tl.where(vals == tl.max(vals, axis=0), idx, NO_INDEX), axis=0).to(tl.int64)
    # NOTE: NaN logits match no lane, so clamp before the embedding read
    token = tl.minimum(token, vocab - 1)
    tl.store(tokens_ptr + row * tokens_stride, token)
    c = tl.arange(0, RANK)
    tl.store(inputs_ptr + row * inputs_stride + RANK + c, tl.load(embed_ptr + token * RANK + c).to(tl.float32))


def inverse_softcap(softcap: float) -> float:
    # torch divides by a python scalar as a multiply by its fp32 reciprocal
    return float(torch.tensor(1.0, dtype=torch.float32) / torch.tensor(softcap, dtype=torch.float32))


@functools.cache
def l2_cache_bytes(device_index: int) -> int:
    return torch.cuda.get_device_properties(device_index).L2_cache_size


def fold_in_kernel(fold_weight: torch.Tensor) -> bool:
    """Whether the argmax kernel computes the bias GEMV itself: only for a weight that does not stay in L2 between steps, where cuBLAS reads it from DRAM every step."""
    return fold_weight.numel() * fold_weight.element_size() > 0.8 * l2_cache_bytes(fold_weight.device.index)


def markov_logits(base: torch.Tensor, bias: torch.Tensor, softcap: float) -> torch.Tensor:
    """``dtype(softcap * tanh(dtype(base + bias) / softcap))`` of two ``[bs, vocab]`` logit rows."""
    bs, vocab = base.shape
    assert base.stride(1) == bias.stride(1) == 1 and bias.dtype == base.dtype
    out = torch.empty(bs, vocab, dtype=base.dtype, device=base.device)
    if bs:
        markov_logits_kernel[(triton.cdiv(vocab, LOGITS_BLOCK), bs)](
            base, base.stride(0), bias, bias.stride(0), base, 0, base, base,
            out, out.stride(0), out, out, bs, vocab, 1, 0, inverse_softcap(softcap), softcap,
            RANK=1, ROW_TILE=1, BLOCK=LOGITS_BLOCK, BLOCK_R=1, FOLD=False, STORE=True, SELECT=False, PDL_WAIT=False, PDL_TRIGGER=False,
            num_warps=4, enable_fp_fusion=False,
        )
    return out


def markov_argmax(
    base: torch.Tensor, latent: torch.Tensor, fold_weight: torch.Tensor, fold_bias: torch.Tensor, softcap: float,
    tokens: torch.Tensor, embed: torch.Tensor, inputs: torch.Tensor,
) -> None:
    """Argmax of the step logits ``markov_logits(base, addmm(fold_bias, latent, fold_weight^T), softcap)``, lowest index on ties.

    Writes the token of each row into ``tokens [bs]`` and its ``embed`` row, in fp32, into ``inputs[:, rank:]``, the next step GEMM's input.
    """
    bs, vocab = base.shape
    rank = latent.shape[1]
    assert base.stride(1) == 1 and latent.is_contiguous() and embed.is_contiguous() and inputs.stride(1) == 1
    assert fold_weight.is_contiguous() and fold_weight.shape == (vocab, rank) and inputs.shape[1] == 2 * rank
    if bs == 0:
        return
    inv = inverse_softcap(softcap)
    pdl = pdl_enabled()
    # NOTE: launch as a programmatic dependent only behind a kernel that triggers early (markov_gate); behind cuBLAS it measured slower
    if fold_in_kernel(fold_weight):
        block, row_tile = FOLD_BLOCK, FOLD_ROW_TILE
        parts = triton.cdiv(vocab, block)
        resident = int(0.8 * l2_cache_bytes(base.device.index)) // (block * rank * fold_weight.element_size())
        part_val = torch.empty(bs, parts, dtype=torch.float32, device=base.device)
        part_idx = torch.empty(bs, parts, dtype=torch.int32, device=base.device)
        markov_logits_kernel[(parts, triton.cdiv(bs, row_tile))](
            base, base.stride(0), base, 0, latent, latent.stride(0), fold_weight, fold_bias,
            base, 0, part_val, part_idx, bs, vocab, parts, resident, inv, softcap,
            RANK=rank, ROW_TILE=row_tile, BLOCK=block, BLOCK_R=FOLD_BLOCK_R, FOLD=True, STORE=False, SELECT=True,
            PDL_WAIT=pdl, PDL_TRIGGER=pdl, num_warps=4, enable_fp_fusion=False, **({"launch_pdl": True} if pdl else {}),
        )
    else:
        bias = torch.addmm(fold_bias, latent, fold_weight.T)
        parts = triton.cdiv(vocab, LOGITS_BLOCK)
        part_val = torch.empty(bs, parts, dtype=torch.float32, device=base.device)
        part_idx = torch.empty(bs, parts, dtype=torch.int32, device=base.device)
        markov_logits_kernel[(parts, bs)](
            base, base.stride(0), bias, bias.stride(0), latent, 0, base, base,
            base, 0, part_val, part_idx, bs, vocab, parts, 0, inv, softcap,
            RANK=1, ROW_TILE=1, BLOCK=LOGITS_BLOCK, BLOCK_R=1, FOLD=False, STORE=False, SELECT=True, PDL_WAIT=False, PDL_TRIGGER=False,
            num_warps=4, enable_fp_fusion=False,
        )
    markov_argmax_finish_kernel[(bs,)](
        part_val, part_idx, parts, vocab, tokens, tokens.stride(0), embed, inputs, inputs.stride(0),
        RANK=rank, BLOCK_P=triton.next_power_of_2(parts), num_warps=4,
    )
