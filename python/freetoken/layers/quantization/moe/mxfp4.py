"""MXFP4 experts for DeepSeek-V4, gpt-oss and NemoChonk Nano."""

from __future__ import annotations

import math

import torch

from ..registry import LayerKind, register_method
from ..scheme import MX_GROUP as GROUP, QuantKind
from .base import BankSpec, ExpertView, fused_piece, is_resident, limit_or_inf, MoEConfig, MoEKernel, MoEMethod
from .shard import COLS, GATE_UP_ROWS, ONCE, ROWS, IntermediateAxis

E8M0 = torch.float8_e8m0fnu


class TritonMxfp4MoEKernel(MoEKernel):
    """Standard OCP MXFP4 experts (DeepSeek-V4 / V4.1 ds_fp4): e2m1 pairs + e8m0 scales, no bias;
    W4A8 with the fp8 activation round-trips at the checkpoint's block."""

    name = "triton"
    cpu_format = "ds_fp4"
    supports_inactive_slots = True
    shards = True

    def unusable_reason(self, cfg: MoEConfig) -> str | None:
        if cfg.interleaved:
            return "standard MXFP4 kernel reads the concatenated gate|up row order"
        if (cfg.alpha, cfg.beta) != (1.0, 0.0):
            return "standard MXFP4 kernel has no alpha / beta in its swiglu"
        if cfg.act_block is None:
            return "W4A8 ds_fp4 experts need the fp8 activation quant block"
        return self._common_reject(cfg, tp_ok=False, cpu_ok=True, plain_silu_only=False)

    def cpu_options(self, cfg: MoEConfig) -> dict[str, int]:
        return {"act_block": int(cfg.act_block)}

    def shard_alignment(self, cfg: MoEConfig) -> int:
        from freetoken.moe.fused_ds_fp4 import DECODE_BLOCK_KB

        # whole decode K tiles, and the down GEMM's act_block activation quant runs along I: an edge inside one changes the numerics
        return math.lcm(2 * DECODE_BLOCK_KB, int(cfg.act_block or 1))

    def bank_axes(self, cfg: MoEConfig) -> dict[str, IntermediateAxis]:
        return {"gate_up": GATE_UP_ROWS, "gate_up_scale": GATE_UP_ROWS, "down": COLS, "down_scale": COLS}

    def layout(self, cfg: MoEConfig) -> dict[str, BankSpec]:
        i, h = cfg.local_intermediate, cfg.hidden
        return {
            "gate_up": BankSpec((2 * i, h // 2), torch.uint8),
            "gate_up_scale": BankSpec((2 * i, h // GROUP), E8M0),
            "down": BankSpec((h, i // 2), torch.uint8),
            "down_scale": BankSpec((h, i // GROUP), E8M0),
        }

    def pack(self, pieces, cfg: MoEConfig, out):
        out["gate_up"].copy_(fused_piece(pieces, "gate_up").view(torch.uint8))
        out["gate_up_scale"].copy_(fused_piece(pieces, "gate_up_scale").view(E8M0))
        out["down"].copy_(pieces["down"].view(torch.uint8))
        out["down_scale"].copy_(pieces["down_scale"].view(E8M0))
        return {}

    def apply(self, layer, x, topk_weights, topk_ids, view: ExpertView, *, is_prefill: bool):
        t = view.tensors
        banks = (t["gate_up"], t["gate_up_scale"], t["down"], t["down_scale"])
        limit = limit_or_inf(layer)
        act_block = layer.quant_method.cfg.act_block
        if is_prefill and view.n is not None:
            from freetoken.moe.fused_ds_fp4 import routed_experts_fp4_prefill

            return routed_experts_fp4_prefill(x, topk_ids, topk_weights, *banks, limit, view.n, act_block=act_block)
        from freetoken.moe.fused_ds_fp4 import routed_experts_fp4

        return routed_experts_fp4(x, topk_ids, topk_weights, *banks, limit, act_block=act_block)


class TritonGptossMxfp4MoEKernel(MoEKernel):
    """gpt-oss MXFP4: bias, alpha / limit swiglu, interleaved gate|up rows, transposed split-K banks."""

    name = "triton_gptoss"
    cpu_format = "mxfp4_triton"
    shards = True

    def unusable_reason(self, cfg: MoEConfig) -> str | None:
        if not cfg.has_bias:
            return "gpt-oss kernel needs the expert biases"
        return None

    def bank_axes(self, cfg: MoEConfig) -> dict[str, IntermediateAxis]:
        # transposed split-K banks: gate|up interleaved along the last axis, down's I on the rows
        cols = IntermediateAxis("split", 1)
        return {"gate_up": cols, "gate_up_scale": cols, "gate_up_bias": ROWS, "down": ROWS, "down_scale": ROWS, "down_bias": ONCE}

    def layout(self, cfg: MoEConfig) -> dict[str, BankSpec]:
        i, h = cfg.local_intermediate, cfg.hidden
        return {
            "gate_up": BankSpec((h // 2, 2 * i), torch.uint8),
            "gate_up_scale": BankSpec((h // GROUP, 2 * i), torch.uint8),
            "gate_up_bias": BankSpec((2 * i,), torch.bfloat16),
            "down": BankSpec((i // 2, h), torch.uint8),
            "down_scale": BankSpec((i // GROUP, h), torch.uint8),
            "down_bias": BankSpec((h,), torch.bfloat16),
        }

    def pack(self, pieces, cfg: MoEConfig, out):
        # HF [e, N, K//32, 16] blocks / [e, N, K//32] scales -> split-K layout with N innermost
        def blocks_t(t):
            e, n = t.shape[0], t.shape[1]
            return t.reshape(e, n, -1).permute(0, 2, 1)

        out["gate_up"].copy_(blocks_t(fused_piece(pieces, "gate_up")))
        out["gate_up_scale"].copy_(fused_piece(pieces, "gate_up_scale").permute(0, 2, 1))
        out["gate_up_bias"].copy_(fused_piece(pieces, "gate_up_bias"))
        out["down"].copy_(blocks_t(pieces["down"]))
        out["down_scale"].copy_(pieces["down_scale"].permute(0, 2, 1))
        out["down_bias"].copy_(pieces["down_bias"])
        return {}

    def apply(self, layer, x, topk_weights, topk_ids, view: ExpertView, *, is_prefill: bool):
        from freetoken.moe.fused_mxfp4 import MXFP4_DECODE_MAX_TOKENS, run_mxfp4_prefill_experts_t, run_mxfp4_splitk_decode_experts

        t = view.tensors
        # the resident layer picks the split-K decode kernel by token count, not by phase
        decode = x.shape[0] <= MXFP4_DECODE_MAX_TOKENS if is_resident(layer) else not is_prefill
        run = run_mxfp4_splitk_decode_experts if decode else run_mxfp4_prefill_experts_t
        return run(
            x, topk_weights, topk_ids,
            t["gate_up"], t["gate_up_scale"], t["gate_up_bias"], t["down"], t["down_scale"], t["down_bias"],
            top_k=layer.top_k, hidden_act_alpha=float(layer.alpha), swiglu_limit=layer.limit,
        )


class NanoMxfp4MoEKernel(MoEKernel):
    """Two bias-free projections, with a single clamped squared-ReLU intermediate."""

    name = "triton_nemochonk"
    shards = True

    def unusable_reason(self, cfg):
        if cfg.activation != "squared_relu" or cfg.limit is None or cfg.limit <= 0:
            return "requires clamped squared ReLU"
        if cfg.hidden % GROUP or cfg.local_intermediate % GROUP:
            return "MXFP4 shards must preserve 32-element groups"
        return self._common_reject(cfg, tp_ok=False, cpu_ok=False, plain_silu_only=False)

    def bank_axes(self, cfg):
        return {"up": COLS, "up_scale": COLS, "down": ROWS, "down_scale": ROWS}

    def layout(self, cfg):
        h, i = cfg.hidden, cfg.local_intermediate
        return {
            "up": BankSpec((h // 2, i), torch.uint8),
            "up_scale": BankSpec((h // GROUP, i), torch.uint8),
            "down": BankSpec((i // 2, h), torch.uint8),
            "down_scale": BankSpec((i // GROUP, h), torch.uint8),
        }

    def pack(self, pieces, cfg, out):
        for name, dest in out.items():
            dest.copy_(pieces[name].transpose(1, 2))
        return {}

    def apply(self, layer, x, topk_weights, topk_ids, view, *, is_prefill):
        from freetoken.kernel import mxfp4_splitk_gemv_triton

        ids = topk_ids.flatten().contiguous()

        def project(inputs, role):
            weight = view.tensors[role]
            # Preserve the down projection through the weighted sum and the TP reduction.
            out = inputs.new_empty((ids.numel(), weight.size(2)), dtype=torch.float32) if role == "down" else None
            return mxfp4_splitk_gemv_triton(
                inputs, weight, view.tensors[role + "_scale"], None, ids,
                weight.size(2), inputs.size(1), inputs.stride(0), 8, out=out,
            )

        routed = x.expand(ids.numel(), -1) if x.size(0) == 1 else x.repeat_interleave(layer.top_k, dim=0)
        hidden = project(routed, "up")
        clamped = (layer.limit * torch.tanh(hidden.float() / layer.limit)).to(x.dtype)
        out = project(clamped.relu().square(), "down").view(x.size(0), layer.top_k, -1)
        from freetoken.kernel.triton.nano import nano_weighted_sum

        return nano_weighted_sum(out, topk_weights)


@register_method(QuantKind.MXFP4, LayerKind.MOE)
class Mxfp4MoEMethod(MoEMethod):
    candidates = (TritonMxfp4MoEKernel, TritonGptossMxfp4MoEKernel, NanoMxfp4MoEKernel)
