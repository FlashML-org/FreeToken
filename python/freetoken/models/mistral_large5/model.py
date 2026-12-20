"""Mistral Large 5 decoder (NemoChonk-Nano-95B-A7B-Preview bring-up).

P0 scope: text-only inference with the checkpoint's own arithmetic. Dense and
shared linears are plain bf16 ``torch.matmul`` over private fused buffers, the
mxfp4 routed experts run on the engine's offload expert banks (host banks plus
the GPU slot cache, ``moe/fused_crelu2`` for the compute), and the lightning
indexer / MTP / vision tower are skipped (``weight.py`` filters their keys).
The GDP recurrence runs through the engine fla kernels expanded into
``num_householder`` gated-delta-rule steps per token; the MQA blocks attend
densely through the engine attention backend (the BSA index pool does not pair
with hybrid-linear models yet).
"""

from __future__ import annotations

import os
from typing import Any

import torch
import torch.nn.functional as F

from freetoken.attention.linear import build_fla_metadata
from freetoken.core import get_global_ctx
from freetoken.kernel.causal_conv1d import causal_conv1d_decode, causal_conv1d_varlen
from freetoken.kernel.fla import chunk_gated_delta_rule, rms_norm_gated
from freetoken.kernel.fla.fused_recurrent import fused_recurrent_gated_delta_rule
from freetoken.kernel.triton.dsv4.indexer import indexer_logits
from freetoken.kernel.triton.ml5_sparse_mqa import ml5_sparse_mqa
from freetoken.layers import (
    BaseOP,
    OPList,
    ParallelLMHead,
    RMSNorm,
    VocabParallelEmbedding,
    iter_ops,
    make_moe_layer,
)
from freetoken.layers.quantization.configs import Mxfp4Config
from freetoken.models.blocks import BaseLLMModel, embed_input_ids

from .config import MistralLarge5Args
from .vision import VisionEncoder

# ML5_DENSE=1 forces the dense MQA path (indexer bypassed) for A/B debugging
_ML5_DENSE = os.environ.get("ML5_DENSE", "") == "1"


class ParamBag(BaseOP):
    """Named tensor bundle so checkpoint key paths map onto attribute paths."""

    weight: torch.Tensor
    A_log: torch.Tensor
    dt_bias: torch.Tensor

    def __init__(self, **params: torch.Tensor):
        super().__init__()
        for name, tensor in params.items():
            setattr(self, name, tensor)

    def forward(self) -> None:  # pragma: no cover - data holder
        raise NotImplementedError


class _FFNBody(BaseOP):
    """Two-matrix clamped relu^2 FFN body: w1 up, w2 down, no gate multiply."""

    def __init__(self, hidden: int, inter: int):
        super().__init__()
        self.w1 = ParamBag(weight=torch.empty(inter, hidden, dtype=torch.bfloat16))
        self.w2 = ParamBag(weight=torch.empty(hidden, inter, dtype=torch.bfloat16))


def _crelu2(x: torch.Tensor, body: _FFNBody, clamp: float) -> torch.Tensor:
    h = torch.matmul(x, body.w1.weight.t())
    h = torch.clamp(h.float(), 0.0, clamp).square_().to(x.dtype)
    return torch.matmul(h, body.w2.weight.t())


def _read_streams(streams: torch.Tensor, factors: torch.Tensor) -> torch.Tensor:
    """Weighted sum over the residual-stream dim, one stream at a time.

    Materializing streams.float() costs a full fp32 copy of the
    [T, n, hidden] wide residual on every read; accumulating per stream
    keeps the transient at one [T, hidden] fp32 buffer.
    """
    acc = streams[:, 0].float() * factors[0]
    for i in range(1, streams.shape[1]):
        acc = acc + streams[:, i].float() * factors[i]
    return acc


class WideReader(BaseOP):
    def __init__(self, n: int):
        super().__init__()
        self.n = n
        self.read_logit = torch.empty(n, dtype=torch.float32)

    def forward(self, streams: torch.Tensor) -> torch.Tensor:
        return _read_streams(streams, torch.sigmoid(self.read_logit.float())).to(streams.dtype)


class WideDiscount(BaseOP):
    def __init__(self, n: int):
        super().__init__()
        self.retention_logit = torch.empty(n, dtype=torch.float32)

    def forward(self) -> None:  # pragma: no cover - data holder
        raise NotImplementedError


class WideWriter(BaseOP):
    def __init__(self, n: int):
        super().__init__()
        self.write_logit = torch.empty(n, dtype=torch.float32)
        self.discount = WideDiscount(n)

    def forward(self) -> None:  # pragma: no cover - data holder
        raise NotImplementedError


class WideConnection(BaseOP):
    """Per-stream sigmoid read / write / retention of the wide residual."""

    def __init__(self, n: int, max_forget: float):
        super().__init__()
        self.n = n
        self.max_forget = max_forget
        self.reader = WideReader(n)
        self.writer = WideWriter(n)

    def unpack(self, streams: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        total, _ = streams.shape
        x = self.reader.forward(streams.view(total, self.n, -1))
        return x, streams

    def write(
        self, streams: torch.Tensor, update: torch.Tensor, extra: torch.Tensor | None = None
    ) -> torch.Tensor:
        total, _ = streams.shape
        dim = update.shape[1]
        flat = streams.view(total, self.n, dim)
        retention = 1.0 - self.max_forget * torch.sigmoid(
            -self.writer.discount.retention_logit.float()
        )
        write = 2.0 * torch.sigmoid(self.writer.write_logit.float())
        if extra is not None:
            update = update + extra
        out = (
            flat.float() * retention[None, :, None]
            + update.float()[:, None, :] * write[None, :, None]
        )
        return out.to(streams.dtype).reshape(total, self.n * dim)


class GatedDeltaProduct(BaseOP):
    """Gated DeltaProduct mixer: wqkv|gate GEMM -> depthwise conv -> nh
    householder gated-delta steps per token -> gated RMSNorm -> o_proj."""

    def __init__(self, args: MistralLarge5Args, layer_id: int):
        super().__init__()
        self.layer_id = layer_id
        self.hidden = args.hidden_size
        self.hk = args.linear_num_key_heads
        self.hv = args.linear_num_value_heads
        self.dk = args.linear_key_head_dim
        self.dv = args.linear_value_head_dim
        self.nh = args.linear_num_householder
        self.conv_k = args.linear_conv_kernel_dim
        self.eps = args.linear_norm_eps
        h, hk, hv, dk, dv, nh = self.hidden, args.linear_num_key_heads, args.linear_num_value_heads, args.linear_key_head_dim, args.linear_value_head_dim, args.linear_num_householder
        self.q_dim, self.k_dim, self.v_dim = hk * dk, hk * nh * dk, hv * nh * dv
        self.gate_dim = hv * dv

        self.wq = ParamBag(weight=torch.empty(self.q_dim, h, dtype=torch.bfloat16))
        self.wk = ParamBag(weight=torch.empty(self.k_dim, h, dtype=torch.bfloat16))
        self.wv = ParamBag(weight=torch.empty(self.v_dim, h, dtype=torch.bfloat16))
        self.wo_gate = ParamBag(weight=torch.empty(self.gate_dim, h, dtype=torch.bfloat16))
        self.wo = ParamBag(weight=torch.empty(h, self.gate_dim, dtype=torch.bfloat16))
        self.q_conv1d = ParamBag(weight=torch.empty(self.q_dim, self.conv_k, dtype=torch.bfloat16))
        self.k_conv1d = ParamBag(weight=torch.empty(self.k_dim, self.conv_k, dtype=torch.bfloat16))
        self.v_conv1d = ParamBag(weight=torch.empty(self.v_dim, self.conv_k, dtype=torch.bfloat16))
        self.o_norm = ParamBag(weight=torch.empty(hv * dv, dtype=torch.bfloat16))
        self.w_decay = ParamBag(weight=torch.empty(hv, h, dtype=torch.bfloat16))
        self.w_beta = ParamBag(weight=torch.empty(hv * nh, h, dtype=torch.bfloat16))
        self.decay = ParamBag(
            A_log=torch.empty(hv, dtype=torch.bfloat16),
            dt_bias=torch.empty(hv, dtype=torch.bfloat16),
        )

    def _finalize(self) -> None:
        self._wqkv_gate = torch.cat(
            [self.wq.weight, self.wk.weight, self.wv.weight, self.wo_gate.weight], dim=0
        )
        self._conv_w = torch.cat(
            [self.q_conv1d.weight, self.k_conv1d.weight, self.v_conv1d.weight], dim=0
        ).contiguous()  # [conv_dim, kernel]: the causal_conv1d kernels want the weight 2D
        self._decay_beta = torch.cat([self.w_decay.weight, self.w_beta.weight], dim=0)
        self._a_log = self.decay.A_log.float()
        self._dt_bias = self.decay.dt_bias.float()
        self._wo = self.wo.weight

    def forward(self, x: torch.Tensor, pool: Any) -> torch.Tensor:
        batch = get_global_ctx().batch
        total, device = x.shape[0], x.device
        hk, hv, dk, dv, nh = self.hk, self.hv, self.dk, self.dv, self.nh
        if batch.phase == "verify":
            raise NotImplementedError("mistral_large5 GDP does not support spec decode yet")
        fla = batch.fla_metadata
        if fla is None:
            fla = build_fla_metadata(batch, device, pool)
            batch.fla_metadata = fla
        li = pool.local_index(self.layer_id)

        qkvg = torch.matmul(x, self._wqkv_gate.t())
        mixed_full, gate = torch.split(
            qkvg, [self.q_dim + self.k_dim + self.v_dim, self.gate_dim], dim=-1
        )
        if batch.is_prefill:
            mixed = causal_conv1d_varlen(
                mixed_full.transpose(0, 1).contiguous(), self._conv_w, pool.conv_states[li],
                fla.cu_seqlens, fla.cache_indices, fla.has_initial_state,
            ).transpose(0, 1)
        else:
            mixed = causal_conv1d_decode(
                mixed_full, pool.conv_states[li], self._conv_w, fla.cache_indices
            )

        qf, kf, vf = torch.split(mixed, [self.q_dim, self.k_dim, self.v_dim], dim=-1)
        q = qf.reshape(total, hk, dk)
        k = kf.reshape(total, hk, nh, dk)
        v = vf.reshape(total, hv, nh, dv)
        decay_beta = torch.matmul(x, self._decay_beta.t())
        a_raw, b_raw = torch.split(decay_beta, [hv, hv * nh], dim=-1)
        g = -self._a_log.exp() * F.softplus(a_raw.float() + self._dt_bias)  # [T, hv]
        beta = b_raw.float().sigmoid().reshape(total, hv, nh)  # [T, hv, nh]

        # householder expansion: nh delta-rule steps per token, laid out as
        # [tokens, steps, heads, dim] then flattened to [tokens*steps, ...]; only the
        # last step reads the state with q, only the first step applies the decay.
        q_e = q.new_zeros(total, nh, hk, dk)
        q_e[:, -1] = q
        k_e = k.transpose(1, 2)  # [total, nh, hk, dk]: one key per step
        v_e = v.transpose(1, 2)  # [total, nh, hv, dv]
        g_e = torch.zeros(total, nh, hv, dtype=torch.float32, device=device)
        g_e[:, 0] = g
        b_e = beta.transpose(1, 2)  # [total, nh, hv]

        if batch.is_prefill:
            if fla.fresh_state_indices is not None:
                pool.recurrent_states[li].index_fill_(0, fla.fresh_state_indices, 0.0)
            o, _, h = chunk_gated_delta_rule(
                q=q_e.reshape(1, total * nh, hk, dk),
                k=k_e.reshape(1, total * nh, hk, dk),
                v=v_e.reshape(1, total * nh, hv, dv),
                g=g_e.reshape(1, total * nh, hv),
                beta=b_e.reshape(1, total * nh, hv),
                scale=dk**-0.5,
                initial_state=pool.recurrent_states[li],
                initial_state_indices=fla.cache_indices.to(torch.int32),
                cu_seqlens=fla.cu_seqlens.to(torch.int64) * nh,
                head_first=False,
                use_qk_l2norm_in_kernel=True,
            )
            core = o[0].reshape(total, nh, hv, dv)[:, -1]
            if fla.track_dst is not None:
                rec = pool.recurrent_states[li]
                rec.index_copy_(0, fla.track_dst, h[0, fla.track_h_row].to(rec.dtype))
                conv_win = mixed_full[fla.track_conv_src].transpose(-1, -2).contiguous()
                pool.conv_states[li].index_copy_(
                    0, fla.track_dst, conv_win.to(pool.conv_states[li].dtype)
                )
        else:
            core = fused_recurrent_gated_delta_rule(
                q=q_e.reshape(1, total * nh, hk, dk),
                k=k_e.reshape(1, total * nh, hk, dk),
                v=v_e.reshape(1, total * nh, hv, dv),
                g=g_e.reshape(1, total * nh, hv),
                beta=b_e.reshape(1, total * nh, hv),
                scale=dk**-0.5,
                initial_state=pool.recurrent_states[li],
                inplace_final_state=True,
                cu_seqlens=fla.cu_seqlens.to(torch.int64) * nh,
                # the kernel indexes this per householder step (i_t runs over steps
                # since cu_seqlens is step-scaled); one slot per token must repeat
                ssm_state_indices=fla.cache_indices.view(-1, 1).repeat_interleave(nh, dim=1),
                use_qk_l2norm_in_kernel=True,
            )[0].reshape(total, nh, hv, dv)[:, -1]

        core = core.reshape(total, hv * dv)
        gated = rms_norm_gated(
            x=core, weight=self.o_norm.weight, bias=None, z=gate,
            eps=self.eps, group_size=dv, norm_before_gate=False,
            is_rms_norm=True, activation="silu",
        )
        return torch.matmul(gated, self._wo.t())


class _IndexerLayerNorm(BaseOP):
    """Plain LayerNorm with the checkpoint's own weight/bias parameter names."""

    def __init__(self, dim: int, eps: float = 1e-5):
        super().__init__()
        self.dim = dim
        self.eps = eps
        self.weight = torch.ones(dim, dtype=torch.bfloat16)
        self.bias = torch.zeros(dim, dtype=torch.bfloat16)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.layer_norm(x, (self.dim,), self.weight, self.bias, self.eps)


class Indexer(BaseOP):
    """Lightning indexer of one full-attention block (checkpoint keys under
    ``attention.indexer.``). Only leader blocks own one; ``shared`` blocks reuse the
    leader's picks and ``off`` blocks never call it."""

    def __init__(self, hidden: int, n_heads: int, head_dim: int, norm_eps: float):
        super().__init__()
        self.n_heads = n_heads
        self.head_dim = head_dim
        self.q_input_norm = _IndexerLayerNorm(hidden)
        self.wq_b = ParamBag(weight=torch.empty(n_heads * head_dim, hidden, dtype=torch.bfloat16))
        self.wk = ParamBag(weight=torch.empty(head_dim, hidden, dtype=torch.bfloat16))
        self.k_norm = _IndexerLayerNorm(head_dim, eps=norm_eps)
        self.weights_proj = ParamBag(weight=torch.empty(n_heads, hidden, dtype=torch.bfloat16))
        # folded into the per-head gate so indexer_logits needs no extra scale
        self._wscale = 1.0 / (head_dim * n_heads) ** 0.5

    def _finalize(self) -> None:
        self._wq_b = self.wq_b.weight
        self._wk = self.wk.weight
        self._wproj = self.weights_proj.weight

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        q = self.q_input_norm.forward(x)
        q_idx = torch.matmul(q, self._wq_b.t()).view(-1, self.n_heads, self.head_dim)
        k_idx = self.k_norm.forward(torch.matmul(x, self._wk.t()))
        w = torch.matmul(x, self._wproj.t()).float() * self._wscale
        return q_idx, k_idx, w


def _select_prefill(scores: torch.Tensor, *, start_pos: int, seqlen: int, topk: int) -> torch.Tensor:
    """Causal top-k picks over absolute row positions for queries [start_pos, start_pos+seqlen).

    Mirrors IndexerBackendMixin.indexer_select_prefill with ratio=1 and offset=0 (MQA rows
    are per-token, not compressed blocks). Returns int64 picks, -1 where unoccupied.
    """
    device = scores.device
    n = scores.shape[-1]
    live = (start_pos + torch.arange(1, seqlen + 1, device=device)).unsqueeze(1)
    # broadcast the column mask instead of materializing a [seqlen, n] int64
    # grid plus an fp32 mask; masked_fill edits scores in place (fresh tensor)
    scores.masked_fill_(torch.arange(n, device=device)[None, :] >= live, float("-inf"))
    picks = scores.topk(min(topk, n), dim=-1)[1]
    if picks.shape[-1] < topk:
        # fewer live keys than topk (short warmup prompts): pad with the -1 sentinel
        picks = F.pad(picks, (0, topk - picks.shape[-1]), value=-1)
    return torch.where(picks >= live, -1, picks)


class _SparseState:
    """Per-forward scratch shared between a full block's indexer and its shared blocks."""

    def __init__(self):
        self.sel: dict[int, torch.Tensor] = {}
        self.sel_remaining: dict[int, int] = {}
        self.slabs: dict[int, torch.Tensor] = {}


class SparseMQA(BaseOP):
    """NoPE multi-query attention for the ``*`` blocks.

    Dense path always available (backend). When the checkpoint carries a DSA config the
    full-attention blocks additionally run the lightning indexer and, on prefill, attend
    the KV pool through ``ml5_sparse_mqa`` over the indexer's top-k rows (mirrors the
    reference's sparse attention; decode keeps the dense backend, matching upstream DSA
    graph practice). ``shared`` blocks reuse the leading ``full`` block's picks.
    """

    def __init__(self, args: MistralLarge5Args, layer_id: int, block_idx: int = -1,
                 sharing: str = "off", leader: int = -1):
        super().__init__()
        self.layer_id = layer_id
        self.hidden = args.hidden_size
        self.n_heads = args.num_heads
        self.head_dim = args.head_dim
        self.n_kv = args.num_kv_heads
        h, d, nq, nkv = self.hidden, args.head_dim, args.num_heads, args.num_kv_heads
        self.wq = ParamBag(weight=torch.empty(nq * d, h, dtype=torch.bfloat16))
        self.wk = ParamBag(weight=torch.empty(nkv * d, h, dtype=torch.bfloat16))
        self.wv = ParamBag(weight=torch.empty(nkv * d, h, dtype=torch.bfloat16))
        self.wo = ParamBag(weight=torch.empty(h, nq * d, dtype=torch.bfloat16))
        self.block_idx = block_idx
        self.sharing = sharing
        self.leader = leader
        self.sel_followers = 0  # shared blocks consuming this leader's picks
        self.topk = args.index_topk
        self.idx_heads = args.index_n_heads
        self.idx_dim = args.index_head_dim
        self.is_leader = sharing == "full" and self.topk > 0 and not _ML5_DENSE
        self.sparse = sharing in ("full", "shared") and self.topk > 0 and not _ML5_DENSE
        self.indexer = (
            Indexer(h, self.idx_heads, self.idx_dim, args.index_norm_eps)
            if self.is_leader else None
        )

    def _finalize(self) -> None:
        self._wqkv = torch.cat([self.wq.weight, self.wk.weight, self.wv.weight], dim=0)
        self._wo = self.wo.weight
        if self.indexer is not None:
            self.indexer._finalize()

    def _select(self, q_idx: torch.Tensor, w_idx: torch.Tensor,
                slab: torch.Tensor, batch: Any) -> torch.Tensor:
        """Top-k KV row ids per query token, causal within each request."""
        page_table = get_global_ctx().page_table
        total = q_idx.shape[0]
        sel = torch.full((total, self.topk), -1, dtype=torch.int32, device=q_idx.device)
        off = 0
        for req in batch.reqs:
            el, dl = int(req.extend_len), int(req.device_len)
            rows = page_table[req.table_idx, :dl].long()
            k_hist = slab[rows]
            for c0 in range(0, el, 1024):
                m = min(1024, el - c0)
                logits = indexer_logits(
                    q_idx[off + c0:off + c0 + m].unsqueeze(0),
                    k_hist.unsqueeze(0),
                    w_idx[off + c0:off + c0 + m].unsqueeze(0),
                )[0]
                picks = _select_prefill(logits, start_pos=dl - el + c0, seqlen=m, topk=self.topk)
                gathered = rows.unsqueeze(0).expand(m, -1).gather(1, picks.clamp(min=0))
                sel[off + c0:off + c0 + m] = gathered.int().masked_fill(picks < 0, -1)
            off += el
        return sel

    def _slab_for(self, state: _SparseState, leader: SparseMQA, kv_cache: Any) -> torch.Tensor:
        slab = state.slabs.get(leader.block_idx)
        if slab is None:
            slab = torch.zeros(kv_cache.num_rows, leader.idx_dim, dtype=torch.bfloat16,
                               device=self._wqkv.device)
            state.slabs[leader.block_idx] = slab
        return slab

    def forward(self, x: torch.Tensor, state: _SparseState | None = None,
                leader: SparseMQA | None = None) -> torch.Tensor:
        ctx = get_global_ctx()
        batch = ctx.batch
        total = x.shape[0]
        qkv = torch.matmul(x, self._wqkv.t())
        q, k, v = torch.split(
            qkv,
            [self.n_heads * self.head_dim, self.n_kv * self.head_dim, self.n_kv * self.head_dim],
            dim=-1,
        )
        q = q.reshape(total, self.n_heads, self.head_dim)
        kv_cache = ctx.kv_cache
        if (
            self.sparse
            and state is not None
            and leader is not None
            and batch.is_prefill
            and not kv_cache.kv_format.quantized
        ):
            sel = state.sel.get(leader.block_idx)
            if self.indexer is not None:
                q_idx, k_idx, w_idx = self.indexer.forward(x)
                slab = self._slab_for(state, leader, kv_cache)
                slab[batch.out_loc] = k_idx
                sel = self._select(q_idx, w_idx, slab, batch)
                if self.sel_followers:
                    state.sel[leader.block_idx] = sel
                    state.sel_remaining[leader.block_idx] = self.sel_followers
            else:
                slab = state.slabs[leader.block_idx]
            kv_cache.store_kv(k.contiguous(), v.contiguous(), batch.out_loc, self.layer_id)
            k_rows, v_rows = kv_cache.kv_rows(self.layer_id)
            o = ml5_sparse_mqa(q, k_rows, v_rows, sel, 1.0 / self.head_dim**0.5)
            if self.indexer is None:
                # shared block: free the leader's picks after the last consumer
                remaining = state.sel_remaining.get(leader.block_idx, 0) - 1
                if remaining > 0:
                    state.sel_remaining[leader.block_idx] = remaining
                else:
                    state.sel.pop(leader.block_idx, None)
                    state.sel_remaining.pop(leader.block_idx, None)
            return torch.matmul(o.reshape(total, -1), self._wo.t())
        if self.indexer is not None and state is not None and leader is not None:
            # decode inside a captured graph: keep dense attention, keep the index rows fresh
            _, k_idx, _ = self.indexer.forward(x)
            slab = state.slabs.get(leader.block_idx)
            if slab is not None:
                slab[batch.out_loc] = k_idx
        o = ctx.attn_backend.forward(
            q, k.contiguous(), v.contiguous(), self.layer_id, batch
        )
        return torch.matmul(o.reshape(total, -1), self._wo.t())


class ClampedReLU2FeedForward(BaseOP):
    """Dense FFN: checkpoint path is ``ffn.ffn.w{1,2}``."""

    def __init__(self, hidden: int, inter: int, clamp: float):
        super().__init__()
        self.clamp = clamp
        self.ffn = _FFNBody(hidden, inter)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return _crelu2(x, self.ffn, self.clamp)


class DecoderLayer(BaseOP):
    def __init__(self, args: MistralLarge5Args, layer_id: int, config: Any, moe_id: int,
                 mqa_dsa: tuple[int, str, int] | None = None):
        super().__init__()
        self.layer_id = layer_id
        self.args = args
        n = args.num_residual_streams
        mixer = args.block_mixers[layer_id]
        ffn = args.block_ffns[layer_id]
        h = args.hidden_size
        self.attention_norm = RMSNorm(h, eps=args.norm_eps)
        self.attention_connection = WideConnection(n, args.wide_residual_max_forget)
        if mixer == "linear_attention":
            self.attention = GatedDeltaProduct(args, layer_id)
            self._uses_linear_pool = True
        else:
            b, sh, ld = mqa_dsa or (-1, "off", -1)
            self.attention = SparseMQA(args, layer_id, b, sh, ld)
            self._uses_linear_pool = False
        self.ffn: ClampedReLU2FeedForward | None = None
        self.ffn_norm: RMSNorm | None = None
        self.ffn_connection: WideConnection | None = None
        self.routed_expert_norm: RMSNorm | None = None
        if ffn == "moe":
            # the latent-moe parameters sit directly on the layer: the checkpoint
            # keys are layers.N.gate / routed_expert_* / shared_experts.w{1,2}
            self.gate = ParamBag(weight=torch.empty(args.num_experts, h, dtype=torch.bfloat16))
            self.router_biases = torch.empty(args.num_experts, dtype=torch.float32)
            self.routed_expert_down_proj = ParamBag(
                weight=torch.empty(args.expert_latent_size, h, dtype=torch.bfloat16)
            )
            self.routed_expert_norm = RMSNorm(args.expert_latent_size, eps=args.norm_eps)
            self.routed_expert_up_proj = ParamBag(
                weight=torch.empty(h, args.expert_latent_size, dtype=torch.bfloat16)
            )
            self.shared_experts = _FFNBody(h, args.moe_intermediate_size)
            self.experts = make_moe_layer(
                config,
                layer_id=moe_id,
                num_experts=args.num_experts,
                top_k=args.num_experts_per_tok,
                hidden_size=args.expert_latent_size,
                intermediate_size=args.moe_intermediate_size,
                renormalize=False,
                activation="clamped_relu2_no_mul",
                limit=args.activation_tanh_clamp_scale,
                quant_config=Mxfp4Config({}),
                prefix=f"model.layers.{layer_id}.experts",
            )
            self.ffn_norm = RMSNorm(h, eps=args.norm_eps)
            self.ffn_connection = WideConnection(n, args.wide_residual_max_forget)
            self.shortcut_moe_pre_norm = RMSNorm(h, eps=args.norm_eps)
            self.shortcut_moe_reader = ParamBag(
                read_logit=torch.empty(args.num_residual_streams, dtype=torch.float32)
            )
        elif ffn == "dense":
            self.ffn = ClampedReLU2FeedForward(
                h, args.intermediate_size, args.activation_tanh_clamp_scale
            )
            self.ffn_norm = RMSNorm(h, eps=args.norm_eps)
            self.ffn_connection = WideConnection(n, args.wide_residual_max_forget)

    def _moe_forward(self, ffn_in: torch.Tensor, shortcut_in: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        args = self.args
        assert self.routed_expert_norm is not None and self.shared_experts is not None
        # the shared branch first: routed_forward may overwrite its input
        shared = _crelu2(
            ffn_in, self.shared_experts, args.activation_tanh_clamp_scale
        )
        # the router and down proj read the normed SHORTCUT read, not the
        # ffn-connection read (reference input_reads: WideRead(shortcut_wide_
        # residual, shortcut_norm, routed_expert_down_proj))
        logits = torch.matmul(shortcut_in.float(), self.gate.weight.t().float())
        probs = torch.sigmoid(logits + self.router_biases)
        weights, ids = probs.topk(args.num_experts_per_tok, dim=-1)
        weights = weights / weights.sum(-1, keepdim=True) * args.routed_scale
        down = torch.matmul(shortcut_in, self.routed_expert_down_proj.weight.t())
        routed = self.experts.routed_forward(
            down, weights.float().contiguous(), ids.to(torch.int32).contiguous()
        )
        routed = self.routed_expert_norm.forward(routed)
        routed = torch.matmul(routed, self.routed_expert_up_proj.weight.t())
        return routed, shared

    def forward(self, streams: torch.Tensor, state: _SparseState | None = None,
                leaders: dict[int, SparseMQA] | None = None) -> torch.Tensor:
        x, streams = self.attention_connection.unpack(streams)
        normed = self.attention_norm.forward(x)
        if isinstance(self.attention, GatedDeltaProduct):
            mixer_out = self.attention.forward(normed, get_global_ctx().linear_state_pool)
        else:
            if state is not None and leaders is not None and self.attention.sparse:
                leader = leaders[self.attention.leader] if self.attention.leader >= 0 else None
                mixer_out = self.attention.forward(normed, state, leader)
            else:
                mixer_out = self.attention.forward(normed)
        streams = self.attention_connection.write(streams, mixer_out)
        if self.ffn_norm is None or self.ffn_connection is None:
            return streams
        ffn_x, streams_r = self.ffn_connection.unpack(streams)
        ffn_in = self.ffn_norm.forward(ffn_x)
        if self.routed_expert_norm is not None:
            # separate wide read for the routed branch: own read logits, then
            # shortcut_moe_pre_norm (reference MistralLatentMoE shortcut_read)
            sx = _read_streams(
                streams_r.view(-1, self.args.num_residual_streams, self.args.hidden_size),
                torch.sigmoid(self.shortcut_moe_reader.read_logit.float()),
            ).to(streams_r.dtype)
            shortcut_in = self.shortcut_moe_pre_norm.forward(sx)
            routed, shared = self._moe_forward(ffn_in, shortcut_in)
            return self.ffn_connection.write(streams_r, routed, shared)
        assert self.ffn is not None
        return self.ffn_connection.write(streams_r, self.ffn.forward(ffn_in))


class MistralLarge5Model(BaseOP):
    def __init__(self, args: MistralLarge5Args, config: Any):
        super().__init__()
        self.n = args.num_residual_streams
        self.embed_tokens = VocabParallelEmbedding(
            num_embeddings=args.vocab_size, embedding_dim=args.hidden_size
        )
        moe_ids = iter(
            range(sum(ffn == "moe" for ffn in args.block_ffns))
        )
        # DSA wiring: one indexer per "full" block; "shared" blocks reuse the leading
        # full block's picks; "off" (or no dsa config) stays dense.
        self._mqa_dsa: dict[int, tuple[int, str, int]] = {}
        self._leaders: dict[int, SparseMQA] = {}
        cur_full = -1
        full_seq = 0
        for li, mixer in enumerate(args.block_mixers):
            if mixer != "full_attention":
                continue
            b = sum(
                1 for j in range(li + 1)
                if args.block_mixers[j] in ("linear_attention", "full_attention")
            ) - 1
            # index_sharing is per full block, not per block: nano has 40 blocks
            # but only 8 indexer entries, one per full_attention layer in order.
            sh = args.index_sharing[full_seq] if args.index_sharing else "full"
            full_seq += 1
            if sh == "shared" and cur_full < 0:
                sh = "off"
            if sh == "full":
                cur_full = b
            self._mqa_dsa[li] = (b, sh, cur_full if sh == "shared" else b)
        self.layers = OPList([
            DecoderLayer(args, i, config, next(moe_ids) if ffn == "moe" else -1,
                         self._mqa_dsa.get(i))
            for i, ffn in enumerate(args.block_ffns)
        ])
        for layer in self.layers.op_list:
            if isinstance(layer.attention, SparseMQA) and layer.attention.is_leader:
                self._leaders[layer.attention.block_idx] = layer.attention
        for layer in self.layers.op_list:
            attn = layer.attention
            if isinstance(attn, SparseMQA) and attn.sharing == "shared" and attn.leader >= 0:
                self._leaders[attn.leader].sel_followers += 1
        self.norm = RMSNorm(args.hidden_size, eps=args.norm_eps)
        self.wide_residual_readout = WideReader(args.num_residual_streams)

    def forward(self, input_ids: torch.Tensor, batch: Any) -> torch.Tensor:
        x = embed_input_ids(self.embed_tokens, input_ids, batch)
        streams = x.repeat(1, self.n)
        state = _SparseState() if self._leaders else None
        for layer in self.layers.op_list:
            streams = layer.forward(streams, state, self._leaders)
        total = streams.shape[0]
        x = self.wide_residual_readout.forward(streams.view(total, self.n, -1))
        return self.norm.forward(x)


class MistralLarge5ForConditionalGeneration(BaseLLMModel):
    # GDP expands each token by num_householder (3x) before the fla chunk kernel, so an
    # 8192-token prefill chunk peaks at ~1.5 GiB of transient q/k/w/h buffers and OOMs
    # under --moe-cache-auto's (1-memory_ratio) activation headroom; cap the chunk so
    # the peak stays inside the reserve.
    max_prefill_chunk = 4096

    def __init__(self, config):
        self.config = config
        args = self.args = config.ml5_args
        self.model = MistralLarge5Model(args, config)
        self.lm_head = ParallelLMHead(
            num_embeddings=args.vocab_size,
            embedding_dim=args.hidden_size,
            tie_word_embeddings=False,
        )
        if args.vision_config:
            self.vision_tower = VisionEncoder(args)
        super().__init__()

    def place_encoder_weights(self, mode: str) -> None:
        self.vision_tower.place_weights(mode)

    def encode(self, item: Any) -> torch.Tensor:
        return self.vision_tower.encode(item)

    def load_state_dict(self, state_dict, **kwargs):  # type: ignore[override]
        result = super().load_state_dict(state_dict, **kwargs)
        for module in iter_ops(self):
            finalize = getattr(module, "_finalize", None)
            if finalize is not None:
                finalize()
        return result

    def forward(self) -> torch.Tensor:
        batch = get_global_ctx().batch
        logits = self.lm_head.forward(
            self.model.forward(batch.input_ids, batch), export_hidden=False
        )
        if self.args.unemb_logits_in_fp32:
            logits = logits.float()
        return logits


__all__ = [
    "GatedDeltaProduct",
    "MistralLarge5ForConditionalGeneration",
    "MistralLarge5Model",
    "SparseMQA",
    "WideConnection",
]
