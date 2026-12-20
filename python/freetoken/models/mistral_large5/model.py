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

from typing import Any

import torch
import torch.nn.functional as F

from freetoken.attention.linear import build_fla_metadata
from freetoken.core import get_global_ctx
from freetoken.kernel.causal_conv1d import causal_conv1d_decode, causal_conv1d_varlen
from freetoken.kernel.fla import chunk_gated_delta_rule, rms_norm_gated
from freetoken.kernel.fla.fused_recurrent import fused_recurrent_gated_delta_rule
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


class WideReader(BaseOP):
    def __init__(self, n: int):
        super().__init__()
        self.n = n
        self.read_logit = torch.empty(n, dtype=torch.float32)

    def forward(self, streams: torch.Tensor) -> torch.Tensor:
        factors = torch.sigmoid(self.read_logit.float())
        return (streams.float() * factors[None, :, None]).sum(1).to(streams.dtype)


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
                ssm_state_indices=fla.cache_indices.view(-1, 1),
                use_qk_l2norm_in_kernel=True,
            )[0].reshape(total, nh, hv, dv)[:, -1]

        core = core.reshape(total, hv * dv)
        gated = rms_norm_gated(
            x=core, weight=self.o_norm.weight, bias=None, z=gate,
            eps=self.eps, group_size=dv, norm_before_gate=False,
            is_rms_norm=True, activation="silu",
        )
        return torch.matmul(gated, self._wo.t())


class SparseMQA(BaseOP):
    """NoPE multi-query attention for the ``*`` blocks (indexer skipped in P0)."""

    def __init__(self, args: MistralLarge5Args, layer_id: int):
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

    def _finalize(self) -> None:
        self._wqkv = torch.cat([self.wq.weight, self.wk.weight, self.wv.weight], dim=0)
        self._wo = self.wo.weight

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        ctx = get_global_ctx()
        total = x.shape[0]
        qkv = torch.matmul(x, self._wqkv.t())
        q, k, v = torch.split(
            qkv,
            [self.n_heads * self.head_dim, self.n_kv * self.head_dim, self.n_kv * self.head_dim],
            dim=-1,
        )
        q = q.reshape(total, self.n_heads, self.head_dim)
        # the KV-store kernel wants k/v flat [total, n_kv * head_dim] with stride#0
        # equal to that width: contiguous() after the split, no head reshape (m2 pattern)
        o = ctx.attn_backend.forward(
            q, k.contiguous(), v.contiguous(), self.layer_id, ctx.batch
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
    def __init__(self, args: MistralLarge5Args, layer_id: int, config: Any, moe_id: int):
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
            self.attention = SparseMQA(args, layer_id)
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

    def _moe_forward(self, ffn_in: torch.Tensor, down_in: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        args = self.args
        assert self.routed_expert_norm is not None and self.shared_experts is not None
        # the shared branch first: routed_forward may overwrite its input
        shared = _crelu2(
            ffn_in, self.shared_experts, args.activation_tanh_clamp_scale
        )
        logits = torch.matmul(ffn_in.float(), self.gate.weight.t().float())
        probs = torch.sigmoid(logits + self.router_biases)
        weights, ids = probs.topk(args.num_experts_per_tok, dim=-1)
        weights = weights / weights.sum(-1, keepdim=True) * args.routed_scale
        down = torch.matmul(down_in, self.routed_expert_down_proj.weight.t())
        routed = self.experts.routed_forward(
            down, weights.float().contiguous(), ids.to(torch.int32).contiguous()
        )
        routed = self.routed_expert_norm.forward(routed)
        routed = torch.matmul(routed, self.routed_expert_up_proj.weight.t())
        return routed, shared

    def forward(self, streams: torch.Tensor) -> torch.Tensor:
        x, streams = self.attention_connection.unpack(streams)
        normed = self.attention_norm.forward(x)
        if isinstance(self.attention, GatedDeltaProduct):
            mixer_out = self.attention.forward(normed, get_global_ctx().linear_state_pool)
        else:
            mixer_out = self.attention.forward(normed)
        streams = self.attention_connection.write(streams, mixer_out)
        if self.ffn_norm is None or self.ffn_connection is None:
            return streams
        ffn_x, streams_r = self.ffn_connection.unpack(streams)
        ffn_in = self.ffn_norm.forward(ffn_x)
        if self.routed_expert_norm is not None:
            down_input = self.shortcut_moe_pre_norm.forward(ffn_x)
            routed, shared = self._moe_forward(ffn_in, down_input)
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
        self.layers = OPList([
            DecoderLayer(args, i, config, next(moe_ids) if ffn == "moe" else -1)
            for i, ffn in enumerate(args.block_ffns)
        ])
        self.norm = RMSNorm(args.hidden_size, eps=args.norm_eps)
        self.wide_residual_readout = WideReader(args.num_residual_streams)

    def forward(self, input_ids: torch.Tensor, batch: Any) -> torch.Tensor:
        x = embed_input_ids(self.embed_tokens, input_ids, batch)
        streams = x.repeat(1, self.n)
        for layer in self.layers.op_list:
            streams = layer.forward(streams)
        total = streams.shape[0]
        x = self.wide_residual_readout.forward(streams.view(total, self.n, -1))
        return self.norm.forward(x)


class MistralLarge5ForConditionalGeneration(BaseLLMModel):
    def __init__(self, config):
        self.config = config
        args = self.args = config.ml5_args
        self.model = MistralLarge5Model(args, config)
        self.lm_head = ParallelLMHead(
            num_embeddings=args.vocab_size,
            embedding_dim=args.hidden_size,
            tie_word_embeddings=False,
        )
        super().__init__()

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
