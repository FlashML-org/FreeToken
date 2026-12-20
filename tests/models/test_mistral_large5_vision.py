"""NemoChonk / mistral_large5 vision: axial 2d rope parity with the HF Pixtral formula, tiny-tower encode shapes."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from freetoken.models.mistral_large5.vision import VisionAttention, VisionEncoder

needs_cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")

HIDDEN, HEADS, HEAD_DIM = 64, 4, 16
THETA = 10000.0


def _hf_rope_reference(n_pos: torch.Tensor, head_dim: int, theta: float):
    # PixtralVisionRotaryEmbedding, re-derived from transformers' modeling_pixtral:
    # axial inv_freq recomposed from pos rows 0 and 1, then doubled over the head dim.
    inv = 1.0 / (theta ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim))
    inv_2d = torch.cat([inv[0::2], inv[1::2]])
    freqs = n_pos.to(torch.float32).unsqueeze(-1) @ inv_2d[None, None, :]
    c0, c1 = freqs.chunk(2, dim=-1)
    freq_hw = torch.cat([c0[:, 0], c1[:, 1]], dim=-1)
    angles = torch.cat([freq_hw, freq_hw], dim=-1)
    return angles.cos()[:, None], angles.sin()[:, None]


def _tiny_config():
    vision = {
        "hidden_size": HIDDEN,
        "num_hidden_layers": 2,
        "num_attention_heads": HEADS,
        "intermediate_size": 128,
        "patch_size": 16,
        "rope_theta": THETA,
        "spatial_merge_size": 2,
    }
    return SimpleNamespace(vision_config=vision, hidden_size=HIDDEN, rms_norm_eps=1e-5)


@needs_cuda
def test_rope_matches_hf_pixtral_formula():
    attn = VisionAttention(HIDDEN, HEADS)
    n_pos = torch.randint(0, 24, (37, 2), device="cuda")
    cos, sin = attn._rope(n_pos, THETA)
    ref_cos, ref_sin = _hf_rope_reference(n_pos.cpu(), HEAD_DIM, THETA)
    assert cos.shape == ref_cos.shape == (37, 1, HEAD_DIM)
    torch.testing.assert_close(cos.cpu().float(), ref_cos, atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(sin.cpu().float(), ref_sin, atol=1e-6, rtol=1e-6)


@needs_cuda
def test_tiny_encoder_encodes_a_grid_to_merged_text_rows():
    cfg = _tiny_config()
    torch.set_default_dtype(torch.bfloat16)
    try:
        with torch.device("cuda"):
            enc = VisionEncoder(cfg)
    finally:
        torch.set_default_dtype(torch.float32)
    for p in enc.state_dict().values():
        p.normal_(0, 0.02)
    names = set(enc.state_dict())
    assert {"patch_conv_weight", "ln_pre_weight", "transformer.0.attention.qkv_proj.weight"} <= names
    h, w, p = 4, 6, enc.patch_size
    item = SimpleNamespace(
        feature=torch.randn(h * w, 3 * p * p, dtype=torch.bfloat16, device="cuda"),
        model_specific_data={"grid": (h, w)},
    )
    out = enc.encode(item)
    assert out.shape == (h * w // 4, HIDDEN) and out.dtype == torch.bfloat16


def test_merge_matches_hf_patch_merger_layout():
    # HF Mistral3PatchMerger unfolds (d, h, w): each merged row's features are
    # ordered (channel, patch_h, patch_w); the merging_layer weight is loaded
    # raw, so _merge must reproduce that order exactly.
    enc = VisionEncoder(_tiny_config())
    m, d = enc.merge, enc.hidden
    weight = torch.randn(d, d * m * m)
    enc.merging_layer_weight = weight
    h, w = 4, 6
    y = torch.randn(h * w, d)
    grid = y.view(h, w, d).permute(2, 0, 1).unsqueeze(0)
    ref = torch.nn.functional.unfold(grid, kernel_size=m, stride=m).view(d * m * m, -1).t()
    ref = torch.nn.functional.linear(ref, weight)
    torch.testing.assert_close(enc._merge(y, h, w), ref, atol=1e-5, rtol=1e-5)


def test_iter_vision_weights_renames_and_fuses(tmp_path):
    from safetensors.torch import save_file

    from freetoken.models.mistral_large5.weight import iter_vision_weights

    d = HIDDEN
    tensors = {
        "vision_encoder.patch_conv.weight": torch.randn(d, 3, 14, 14),
        "vision_encoder.ln_pre.weight": torch.randn(d),
        "patch_merger.merging_layer.weight": torch.randn(d, d * 4),
        "vision_language_adapter.w_in.weight": torch.randn(d, d),
        "vision_encoder.transformer.layers.0.attention.wq.weight": torch.randn(d, d),
        "vision_encoder.transformer.layers.0.attention.wk.weight": torch.randn(d, d),
        "vision_encoder.transformer.layers.0.attention.wv.weight": torch.randn(d, d),
        "model.layers.0.mlp.w1.weight": torch.randn(2, 2),  # text weight: must be skipped
    }
    save_file(tensors, str(tmp_path / "model.safetensors"))
    got = dict(iter_vision_weights(str(tmp_path), torch.device("cpu")))
    assert set(got) == {
        "vision_tower.patch_conv_weight",
        "vision_tower.ln_pre_weight",
        "vision_tower.merging_layer_weight",
        "vision_tower.w_in.weight",
        "vision_tower.transformer.0.attention.qkv_proj.weight",
    }
    assert got["vision_tower.transformer.0.attention.qkv_proj.weight"].shape == (3 * d, d)
    assert got["vision_tower.patch_conv_weight"].shape == (d, 3 * 14 * 14)  # stem conv flattened to a matmul
