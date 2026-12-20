"""Pixtral-style vision tower for Mistral native releases (mistral3 lineage).

The checkpoint's ``vision_encoder`` is a 30-block non-causal ViT (2048 wide,
axial 2-D RoPE, SwiGLU with plain gelu) plus the mistral3 projector chain,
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
        # axial 2d rope, HF PixtralVisionRotaryEmbedding: inv over head_dim with
        # arange(0,d,2); inv_2d = cat(inv[0::2], inv[1::2]); freqs recomposed
        # H-W-H-W then doubled over the head dim.
        d = self.head_dim
        inv = 1.0 / (theta ** (torch.arange(0, d, 2, device=n_pos.device, dtype=torch.float32) / d))
        inv_2d = torch.cat([inv[0::2], inv[1::2]])
        freqs = n_pos.to(torch.float32).unsqueeze(-1) @ inv_2d[None, None, :]  # [N, 2, d/2]
        c0, c1 = freqs.chunk(2, dim=-1)
        freq_hw = torch.cat([c0[:, 0], c1[:, 1]], dim=-1)  # HF picks pos row h then w
        angles = torch.cat([freq_hw, freq_hw], dim=-1)
        return angles.cos()[:, None], angles.sin()[:, None]

    @staticmethod
    def _rot_half(x: torch.Tensor) -> torch.Tensor:
        h = x.shape[-1] // 2
        return torch.cat([-x[..., h:], x[..., :h]], dim=-1)

    def forward(self, x: torch.Tensor, n_pos: torch.Tensor, theta: float) -> torch.Tensor:
        n, h = x.shape[0], self.num_heads
        qkv = self.qkv_proj.forward(x)
        q, k, v = qkv.view(n, 3, h, self.head_dim).permute(1, 0, 2, 3)
        cos, sin = self._rope(n_pos, theta)
        q = (q.float() * cos) + (self._rot_half(q.float()) * sin)
        k = (k.float() * cos) + (self._rot_half(k.float()) * sin)
        o = F.scaled_dot_product_attention(
            q.transpose(0, 1).unsqueeze(0).to(x.dtype),
            k.transpose(0, 1).unsqueeze(0).to(x.dtype),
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
        return self.down_proj.forward(F.gelu(self.gate_proj.forward(x)) * self.up_proj.forward(x))


class VisionBlock(BaseOP):
    def __init__(self, hidden: int, ff: int, num_heads: int) -> None:
        self.attention_norm = RMSNorm(hidden, eps=1e-5)
        self.ffn_norm = RMSNorm(hidden, eps=1e-5)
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
        norm_eps = getattr(config, "rms_norm_eps", 1e-5)
        self.patch_conv_weight = torch.empty(
            self.hidden, 3 * self.patch_size * self.patch_size, dtype=torch.bfloat16
        )
        self.ln_pre_weight = torch.empty(self.hidden, dtype=torch.bfloat16)
        self.transformer = OPList(
            [
                VisionBlock(self.hidden, ve["intermediate_size"], self.num_heads)
                for _ in range(ve["num_hidden_layers"])
            ]
        )
        self.pre_mm_projector_norm_weight = torch.empty(self.hidden, dtype=torch.bfloat16)
        self.merging_layer_weight = torch.empty(
            self.hidden, self.hidden * self.merge * self.merge, dtype=torch.bfloat16
        )
        self.projector_gelu_tanh = bool(
            getattr(config, "projector_gelu_tanh_approximate", True)
        )
        text_hidden = config.hidden_size
        self.w_in = LinearReplicated(
            self.hidden, text_hidden, has_bias=bool(ve.get("adapter_bias", False))
        )
        self.w_out = LinearReplicated(text_hidden, text_hidden, has_bias=False)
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
        y = (x.float() @ self.patch_conv_weight.float().t()).to(x.dtype)
        y = _rmsnorm(y, self.ln_pre_weight, 1e-5)
        n_pos = self._positions(h, w, y.device)
        for _, block in self._layers():
            y = block.forward(y, n_pos, self.rope_theta)
        y = _rmsnorm(y, self.pre_mm_projector_norm_weight, self.text_norm_eps)
        y = self._merge(y.float(), h, w).to(x.dtype)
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
        return F.linear(y, self.merging_layer_weight.float()).to(y.dtype)


def _rmsnorm(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    x = x.float()
    return (weight.float() * (x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps))).to(
        x.dtype
    )



