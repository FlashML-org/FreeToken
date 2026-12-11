from __future__ import annotations

from typing import TYPE_CHECKING

import torch
from freetoken.attention import AttentionSpec
from freetoken.core import get_global_ctx
from freetoken.distributed import get_parallel
from freetoken.layers import BaseOP, GemmaRMSNorm, LinearColParallel, LinearOProj, LinearQKVMerged
from freetoken.layers.rotary import get_rope
from freetoken.models.config import FullAttentionGroupConfig, SWAAttentionGroupConfig
from freetoken.utils import div_even, nvtx_annotate

if TYPE_CHECKING:
    from freetoken.models.config import ModelConfig


class Gemma4Attention(BaseOP):
    """Gemma 4 attention for one full-context or SWA layer.

    On E2B / E4B the KV-shared tail projects q only and attends over the k, v of the last
    earlier layer of its attention type. That layer hands its rows over in ``shared_kv``, a
    dict living for one forward, so a captured graph records the same tensors. The KV pool
    maps a shared layer onto its source's slab and skips its store (``kv_shared_layers``).
    """

    def __init__(self, config: ModelConfig, layer_id: int, *, prefix: str = ""):
        self.layer_id = layer_id
        group = config.attention_group_for_layer(layer_id)
        self.is_swa = isinstance(group, SWAAttentionGroupConfig)
        if not isinstance(group, (FullAttentionGroupConfig, SWAAttentionGroupConfig)):
            raise ValueError(f"Gemma4Attention does not support {group.kind!r} layers")
        rotary_config = group.rotary_config
        tp_size = get_parallel().tp.size
        self.head_dim = group.head_dim
        self.num_kv_heads = div_even(group.num_kv_heads, tp_size, allow_replicate=True)
        self.num_qo_heads = div_even(config.num_qo_heads, tp_size)
        self.k_eq_v = isinstance(group, FullAttentionGroupConfig) and group.k_eq_v
        # the pool maps the same pairs, so a shared layer reads the rows of the slab it maps onto
        sources = dict(config.kv_shared_layers)
        self.kv_source_layer = sources.get(layer_id)
        self.kv_source = layer_id in sources.values()
        e_args = config.gemma4_e_args
        # the MTP draft (first_kv_shared_layer 0) has no source of its own: it reads the target's slabs
        self.kv_shared = self.kv_source_layer is not None or (e_args is not None and e_args.first_kv_shared_layer == 0)

        self.q_dim = self.num_qo_heads * self.head_dim
        self.kv_dim = self.num_kv_heads * self.head_dim
        full_q_dim = config.num_qo_heads * self.head_dim
        if self.kv_shared:
            self.q_proj = LinearColParallel(
                config.hidden_size, full_q_dim, has_bias=False,
                quant_config=config.quant, prefix=f"{prefix}.q_proj",
            )
        else:
            self.qkv_proj = LinearQKVMerged(
                config.hidden_size,
                self.head_dim,
                config.num_qo_heads,
                group.num_kv_heads,
                has_bias=False,
                quant_config=config.quant,
                prefix=f"{prefix}.qkv_proj",
            )
            self.k_norm = GemmaRMSNorm(self.head_dim, eps=config.rms_norm_eps)
            self.v_norm = GemmaRMSNorm(self.head_dim, eps=config.rms_norm_eps, with_scale=False)
        self.o_proj = LinearOProj(
            full_q_dim, config.hidden_size, has_bias=False,
            quant_config=config.quant, prefix=f"{prefix}.o_proj",
        )
        self.q_norm = GemmaRMSNorm(self.head_dim, eps=config.rms_norm_eps)
        self.attn_spec = AttentionSpec(
            sliding_window=group.sliding_window if self.is_swa else None,
            sm_scale=config.attn_sm_scale,
            bidirectional_mm_blocks=self.is_swa and group.bidirectional_mm_blocks,
        )
        self.rotary = get_rope(
            head_dim=self.head_dim,
            rotary_dim=rotary_config.rotary_dim,
            max_position=rotary_config.max_position,
            base=rotary_config.base,
            rope_scaling=(
                tuple(rotary_config.scaling.items())
                if rotary_config.scaling
                else None
            ),
        )

    def _apply_rope(
        self,
        positions: torch.Tensor,
        q: torch.Tensor,
        k: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        positions = positions.reshape(-1)
        if positions.device != q.device or positions.dtype != torch.long:
            positions = positions.to(device=q.device, dtype=torch.long)
        q_view = q.contiguous().view(q.shape[0], -1)
        k_view = k.contiguous().view(k.shape[0], -1)
        self.rotary.forward(positions, q_view, k_view)
        return q_view.view_as(q), k_view.view_as(k)

    @nvtx_annotate("MHA")
    def forward(self, x: torch.Tensor, shared_kv: dict[int, tuple[torch.Tensor, torch.Tensor]] | None) -> torch.Tensor:
        ctx = get_global_ctx()
        positions = ctx.batch.positions
        T = x.shape[0]

        if self.kv_shared:
            q = self.q_proj.forward(x).view(T, self.num_qo_heads, self.head_dim)
            q = self.q_norm.forward(q)
            # the rope kernels rotate a key along with the query: give them one head of zeros
            q, _ = self._apply_rope(positions, q, q.new_zeros(T, 1, self.head_dim))
            # absent means the read-only draft: it attends the target's paged slabs and contributes no rows
            k, v = shared_kv[self.kv_source_layer] if shared_kv is not None else (None, None)
        else:
            qkv = self.qkv_proj.forward(x)
            q_lin, k_lin, v_lin = qkv.split(
                (self.q_dim, self.kv_dim, self.kv_dim),
                dim=-1,
            )
            del qkv
            q = q_lin.view(T, self.num_qo_heads, self.head_dim)
            k = k_lin.view(T, self.num_kv_heads, self.head_dim)
            v = v_lin.view(T, self.num_kv_heads, self.head_dim)

            q = self.q_norm.forward(q)
            k = self.k_norm.forward(k)
            v = self.v_norm.forward(v)

            q, k = self._apply_rope(positions, q, k)

            k = k.reshape(T, self.num_kv_heads * self.head_dim)
            v = v.reshape(T, self.num_kv_heads * self.head_dim)
            if self.kv_source:
                shared_kv[self.layer_id] = (k, v)
        o = ctx.attn_backend.forward(
            q.contiguous(),
            None if k is None else k.contiguous(),
            None if v is None else v.contiguous(),
            self.layer_id,
            ctx.batch,
            attn_spec=self.attn_spec,
        )
        o = o.reshape(T, self.num_qo_heads * self.head_dim)
        return self.o_proj.forward(o)


__all__ = ["Gemma4Attention"]
