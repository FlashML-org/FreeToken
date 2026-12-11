from __future__ import annotations

from typing import TYPE_CHECKING

from freetoken.core import get_global_ctx
from freetoken.distributed import get_parallel
from freetoken.layers import BaseOP, LinearColParallel, LinearOProj, RMSNorm
from freetoken.layers.rotary import get_rope
from freetoken.utils import div_even, nvtx_annotate

if TYPE_CHECKING:
    import torch

    from freetoken.models.config import ModelConfig


class Glm4MoeAttention(BaseOP):
    """GLM-4 MoE attention.

    Matches HuggingFace ``Glm4MoeAttention``:
    - separate q/k/v projections with bias, bias-free o_proj;
    - per-head qk-norm (RMSNorm over ``head_dim``) applied before RoPE;
    - partial RoPE (NeoX half-rotation over the first ``rotary_dim`` dims).
    """

    def __init__(self, config: ModelConfig, layer_id: int, *, prefix: str = ""):
        head_dim = config.head_dim
        self.layer_id = layer_id
        tp = get_parallel().tp
        self.num_qo_heads = div_even(config.num_qo_heads, tp.size)
        self.num_kv_heads = div_even(config.num_kv_heads, tp.size, allow_replicate=True)
        self.qo_attn_dim = self.num_qo_heads * head_dim
        self.kv_attn_dim = self.num_kv_heads * head_dim
        self.head_dim = head_dim

        quant, bias = config.quant, config.has_attn_bias
        full_qo = config.num_qo_heads * head_dim
        full_kv = config.num_kv_heads * head_dim
        self.q_proj = LinearColParallel(config.hidden_size, full_qo, bias, quant_config=quant, prefix=f"{prefix}.q_proj")
        self.k_proj = LinearColParallel(
            config.hidden_size, full_kv, bias, num_heads=config.num_kv_heads, quant_config=quant, prefix=f"{prefix}.k_proj"
        )
        self.v_proj = LinearColParallel(
            config.hidden_size, full_kv, bias, num_heads=config.num_kv_heads, quant_config=quant, prefix=f"{prefix}.v_proj"
        )
        self.o_proj = LinearOProj(full_qo, config.hidden_size, False, quant_config=quant, prefix=f"{prefix}.o_proj")

        if config.use_qk_norm:
            self.q_norm = RMSNorm(head_dim, eps=config.rms_norm_eps)
            self.k_norm = RMSNorm(head_dim, eps=config.rms_norm_eps)
        else:
            self.q_norm = None
            self.k_norm = None

        self.rotary = get_rope(
            head_dim=head_dim,
            rotary_dim=config.rotary_config.rotary_dim,
            max_position=config.rotary_config.max_position,
            base=config.rotary_config.base,
            rope_scaling=(
                tuple(config.rotary_config.scaling.items())
                if config.rotary_config.scaling
                else None
            ),
        )

    @nvtx_annotate("MHA")
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        ctx = get_global_ctx()
        q = self.q_proj.forward(x)
        k = self.k_proj.forward(x)
        v = self.v_proj.forward(x)
        del x
        if self.q_norm is not None:
            self.q_norm.forward_inplace(q.view(-1, self.num_qo_heads, self.head_dim))
        if self.k_norm is not None:
            self.k_norm.forward_inplace(k.view(-1, self.num_kv_heads, self.head_dim))
        q, k = self.rotary.forward(ctx.batch.positions, q, k)
        q = q.view(-1, self.num_qo_heads, self.head_dim)
        o = ctx.attn_backend.forward(q, k, v, self.layer_id, ctx.batch)
        return self.o_proj.forward(o.view(-1, self.qo_attn_dim))


__all__ = ["Glm4MoeAttention"]
