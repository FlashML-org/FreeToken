"""Pixtral-style vision tower for Mistral native releases (mistral3 lineage).

The checkpoint's ``vision_encoder`` is a 30-block non-causal ViT (2048 wide,
axial 2-D RoPE, SwiGLU with SiLU gate) plus the mistral3 projector chain,
which lives at the checkpoint TOP level (not under ``vision_encoder.``):
``pre_mm_projector_norm`` -> ``patch_merger`` (2x2 merge) ->
``vision_language_adapter.w_in`` -> gelu(tanh) -> ``w_out``.

The patch conv is stride==kernel, so per-patch it is exactly a matmul with
the reshaped conv weight; images are encoded straight from their flattened
patch pixels. Transformer blocks stream via BlockWeightStreamer, following
the minimax_m3 vision layout.
"""

from __future__ import annotations

from typing import Any

import torch
import torch.nn.functional as F

from freetoken.layers import BaseOP, LinearReplicated, OPList
from freetoken.layers.norm import RMSNorm
from freetoken.models.weight_stream import BlockWeightStreamer

VISION_PREFIXES = (
    "vision_encoder.",
    "patch_merger.",
    "vision_language_adapter.",
    "pre_mm_projector_norm",
)


class VisionAttention(BaseOP):
    def __init__(self, hidden: int, num_heads: int) -> None:
        self.qkv_proj = LinearReplicated(hidden, 3 * hidden, has_bias=False)
        self.out_proj = LinearReplicated(hidden, hidden, has_bias=False)
        self.num_heads = num_heads
        self.head_dim = hidden // num_heads

    def _rope(self, n_pos: torch.Tensor, theta: float) -> tuple[torch.Tensor, torch.Tensor]:
        # Native Mistral 2-D rope: even bases on the row, odd bases on the
        # column, applied to adjacent feature pairs.
        d = self.head_dim
        inv = 1.0 / (theta ** (torch.arange(0, d, 2, device=n_pos.device, dtype=torch.float32) / d))
        angles = torch.cat(
            [
                n_pos[:, :1].to(torch.float32) * inv[0::2],
                n_pos[:, 1:2].to(torch.float32) * inv[1::2],
            ],
            dim=-1,
        )
        return angles.cos()[:, None], angles.sin()[:, None]

    @staticmethod
    def _rotate(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        pairs = x.float().reshape(*x.shape[:-1], -1, 2)
        re, im = pairs[..., 0], pairs[..., 1]
        out = torch.stack((re * cos - im * sin, re * sin + im * cos), dim=-1)
        return out.flatten(-2).type_as(x)

    def forward(self, x: torch.Tensor, n_pos: torch.Tensor, theta: float) -> torch.Tensor:
        n, h = x.shape[0], self.num_heads
        qkv = self.qkv_proj.forward(x)
        q, k, v = qkv.view(n, 3, h, self.head_dim).permute(1, 0, 2, 3)
        cos, sin = self._rope(n_pos, theta)
        q = self._rotate(q, cos, sin)
        k = self._rotate(k, cos, sin)
        o = F.scaled_dot_product_attention(
            q.transpose(0, 1).unsqueeze(0),
            k.transpose(0, 1).unsqueeze(0),
            v.transpose(0, 1).unsqueeze(0),
        )
        o = o.squeeze(0).transpose(0, 1).reshape(n, h * self.head_dim)
        return self.out_proj.forward(o.to(x.dtype))


class VisionMLP(BaseOP):
    def __init__(self, hidden: int, ff: int) -> None:
        self.gate_proj = LinearReplicated(hidden, ff, has_bias=False)
        self.up_proj = LinearReplicated(hidden, ff, has_bias=False)
        self.down_proj = LinearReplicated(ff, hidden, has_bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj.forward(
            F.silu(self.gate_proj.forward(x)) * self.up_proj.forward(x)
        )


class VisionBlock(BaseOP):
    def __init__(self, hidden: int, ff: int, num_heads: int, norm_eps: float) -> None:
        self.attention_norm = RMSNorm(hidden, eps=norm_eps)
        self.ffn_norm = RMSNorm(hidden, eps=norm_eps)
        self.attention = VisionAttention(hidden, num_heads)
        self.feed_forward = VisionMLP(hidden, ff)

    def forward(self, x: torch.Tensor, n_pos: torch.Tensor, theta: float) -> torch.Tensor:
        x = x + self.attention.forward(self.attention_norm.forward(x), n_pos, theta)
        x = x + self.feed_forward.forward(self.ffn_norm.forward(x))
        return x


class VisionEncoder(BaseOP):
    """Vision tower + projector; satisfies the SupportsMultimodal contract."""

    def __init__(self, config: Any) -> None:
        ve = config.vision_config
        self.hidden = ve["hidden_size"]
        self.patch_size = ve["patch_size"]
        self.num_heads = ve["num_attention_heads"]
        self.rope_theta = ve.get("rope_theta", 10000.0)
        self.merge = ve.get("spatial_merge_size", 2)
        norm_eps = float(config.norm_eps)
        self.patch_conv_weight = torch.empty(
            self.hidden, 3 * self.patch_size * self.patch_size, dtype=torch.bfloat16
        )
        self.ln_pre_weight = torch.empty(self.hidden, dtype=torch.bfloat16)
        self.transformer = OPList(
            [
                VisionBlock(self.hidden, ve["intermediate_size"], self.num_heads, norm_eps)
                for _ in range(ve["num_hidden_layers"])
            ]
        )
        self.pre_mm_projector_norm_weight = torch.empty(self.hidden, dtype=torch.bfloat16)
        self.merging_layer_weight = torch.empty(
            self.hidden, self.hidden * self.merge * self.merge, dtype=torch.bfloat16
        )
        self.projector_gelu_tanh = bool(
            ve.get(
                "projector_gelu_tanh_approximate",
                getattr(config, "projector_gelu_tanh_approximate", False),
            )
        )
        text_hidden = config.hidden_size
        adapter_bias = bool(ve.get("adapter_bias", False))
        self.w_in = LinearReplicated(
            self.hidden, text_hidden, has_bias=adapter_bias
        )
        self.w_out = LinearReplicated(text_hidden, text_hidden, has_bias=adapter_bias)
        self.text_norm_eps = float(norm_eps)
        self._streamer: BlockWeightStreamer | None = None
        self._grid_cache: dict[tuple[int, int], torch.Tensor] = {}

    # ---- SupportsMultimodal ----

    def place_weights(self, mode: str) -> None:
        """gpu: every tensor resident; host: layer tensors in pinned banks streamed two at a time."""
        if mode == "host" and self._streamer is None:
            self._streamer = BlockWeightStreamer(
                self.transformer.op_list, self.patch_conv_weight.device
            )
        elif mode == "gpu" and self._streamer is not None:
            self._streamer.unstream()
            self._streamer = None
        elif mode not in ("gpu", "host"):
            raise ValueError(f"unknown vision weight placement {mode!r}")

    def _layers(self):
        if self._streamer is None:
            return enumerate(self.transformer.op_list)
        return self._streamer.blocks(self.transformer.op_list)

    @torch.inference_mode()
    def encode(self, item: Any) -> torch.Tensor:
        """One MMItem (raw bf16 patch pixels [N, 3*p*p] + grid) -> [rows, text_hidden]."""
        h, w = item.model_specific_data["grid"]
        x = item.feature.to(self.patch_conv_weight.device)
        y = F.linear(x.to(self.patch_conv_weight.dtype), self.patch_conv_weight)
        y = _rmsnorm(y, self.ln_pre_weight, self.text_norm_eps)
        n_pos = self._positions(h, w, y.device)
        for _, block in self._layers():
            y = block.forward(y, n_pos, self.rope_theta)
        y = _rmsnorm(y, self.pre_mm_projector_norm_weight, self.text_norm_eps)
        y = self._merge(y, h, w)
        y = self.w_in.forward(y)
        if self.projector_gelu_tanh:
            y = F.gelu(y, approximate="tanh")
        else:
            y = F.gelu(y)
        return self.w_out.forward(y)

    def _positions(self, h: int, w: int, dev: Any) -> torch.Tensor:
        key = (h, w)
        if key not in self._grid_cache:
            pos_h, pos_w = torch.meshgrid(torch.arange(h), torch.arange(w), indexing="ij")
            self._grid_cache[key] = torch.stack([pos_h, pos_w], dim=-1).reshape(-1, 2)
        return self._grid_cache[key].to(dev)

    def _merge(self, y: torch.Tensor, h: int, w: int) -> torch.Tensor:
        m, d = self.merge, self.hidden
        # HF/vLLM PatchMerger: unfold over (d, h, w) so each merged row's
        # feature order is (channel, patch_h, patch_w), not (patch_h, patch_w, channel).
        y = y.view(h // m, m, w // m, m, d).permute(0, 2, 4, 1, 3).reshape(-1, d * m * m)
        return F.linear(y, self.merging_layer_weight)


def _rmsnorm(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    dtype = x.dtype
    x = x.float()
    return (weight.float() * (x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps))).to(dtype)



