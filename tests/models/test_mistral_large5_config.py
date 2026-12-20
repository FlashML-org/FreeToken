"""mistral_large5 pattern fold and parse_config against a synthetic params.json
shaped like NemoChonk-Nano-95B-A7B-Preview (the released 72-char hybrid pattern
and the real per-section scalars)."""

import copy

import pytest
from freetoken.models.config import (
    FullAttentionGroupConfig,
    LinearGatedDeltaGroupConfig,
)
from freetoken.models.mistral_large5.config import (
    blocks_of_sublayers,
    build_params_shim,
    parse_config,
    parse_hybrid_layer_pattern,
)

PATTERN = "M-M-M*EMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEM*EMEM-M-"
FULL_SUBLAYERS = (5, 12, 21, 30, 39, 48, 57, 64)


def _params() -> dict:
    return {
        "dim": 3072,
        "n_layers": 72,
        "head_dim": 256,
        "hidden_dim": 12288,
        "n_heads": 16,
        "n_kv_heads": 1,
        "rope_theta": 10000,
        "norm_eps": 1e-5,
        "vocab_size": 262144,
        "tied_embeddings": False,
        "max_position_embeddings": 1_048_576,
        "nope": "nope",
        "dtype": "float32",
        "dsa": {
            "topk": 2048,
            "n_heads": 4,
            "head_dim": 128,
            "rope_head_dim": 0,
            "match_nope": True,
            "norm_eps": 1e-6,
            "sharing": ",".join(
                "full" if i in FULL_SUBLAYERS else "off" for i in range(72)
            ),
            "fp8_indexer": True,
            "fp8_kv_cache": True,
        },
        "moe": {
            "num_experts": 512,
            "num_experts_per_tok": 10,
            "expert_hidden_dim": 4096,
            "expert_latent_dim": 768,
            "num_shared_experts": 1,
            "routed_scale": 3.16,
            "num_expert_groups": 1,
            "num_expert_groups_per_tok": 1,
            "renorm_strategy": "NORMALIZED_SIGMOID",
            "router_bias_space": "score",
            "shortcut_moe_pos1": True,
            "expert_latent_rms_norm": True,
        },
        "hybrid_layer_pattern": PATTERN,
        "layer_naming_convention": "megatron",
        "ffn_type": "squared_relu",
        "squared_relu_tanh_clamp_scale": 16,
        "unemb_logits_in_fp32": True,
        "gdp": {
            "n_qk_heads": 24,
            "n_v_heads": 24,
            "qk_head_dim": 128,
            "v_head_dim": 64,
            "conv_kernel_size": 4,
            "num_householder": 3,
            "output_gate": "mamba2",
            "decay": {"activation": "softplus", "lower_bound": None},
        },
        "residual": {
            "wide_residual": {
                "num_residuals": 3,
                "write_init_scale": 0.01,
                "retention": {"init": 0.999, "max_forget": 0.1},
            }
        },
    }


def test_pattern_folds_to_the_released_block_table():
    mixers, ffns = parse_hybrid_layer_pattern(PATTERN)
    assert len(mixers) == 40
    assert [i for i, t in enumerate(mixers) if t == "full_attention"] == [
        3, 7, 12, 17, 22, 27, 32, 36,
    ]
    assert sum(1 for f in ffns if f == "moe") == 28
    assert sum(1 for f in ffns if f == "dense") == 4
    assert sum(1 for f in ffns if f == "none") == 8
    blocks = blocks_of_sublayers(PATTERN)
    # 28 empty megatron sublayers (E re-lists) fold back onto their block
    assert len(blocks) == 72 and max(blocks) == 39
    assert sorted(set(blocks)) == list(range(40))


def test_shim_folds_aliases_and_pins_dtype():
    shim = build_params_shim(_params(), _name_or_path="x")
    assert shim.architectures == ["MistralLarge5ForConditionalGeneration"]
    assert shim.model_type == "mistral_large5"
    assert shim.hidden_size == 3072
    assert shim.num_hidden_layers == 40
    assert shim.dtype == "bfloat16"
    assert shim.layer_types[3] == "full_attention"
    with pytest.raises(ValueError, match="layer_naming_convention"):
        bad = {**_params(), "layer_naming_convention": "hf"}
        build_params_shim(bad, _name_or_path="x")


def test_parse_config_groups_and_moe():
    cfg = parse_config(build_params_shim(_params(), _name_or_path="x"))
    assert cfg.num_layers == 40
    assert cfg.moe_enabled and cfg.expert_quant == "none"
    linear, full = cfg.attention_groups
    assert isinstance(linear, LinearGatedDeltaGroupConfig)
    assert len(linear.layer_ids) == 32
    assert isinstance(full, FullAttentionGroupConfig)
    assert full.layer_ids == (3, 7, 12, 17, 22, 27, 32, 36)
    assert full.num_kv_heads == 1 and full.head_dim == 256
    assert full.index_head_dim == 0 and full.num_index_layers == 0  # dense in P0
    assert cfg.rotary_config.rotary_dim == 0  # NoPE main attention
    assert cfg.num_experts == 512 and cfg.num_experts_per_tok == 10
    assert cfg.n_shared_experts == 1 and cfg.routed_scaling_factor == 3.16
    assert not cfg.has_router_bias and cfg.ml5_args.index_match_nope
    assert cfg.ml5_args.index_sharing == ("full",) * 8
    assert cfg.ml5_args.num_residual_streams == 3


def test_vision_section_gates_via_real_shim_field():
    # the encoder gate (EngineConfig.active_encoders / get_mm_processor) reads
    # getattr(hf_config, EncoderSpec.config_key); the params.json shim only
    # carries vision_encoder, so the spec must name that field
    from freetoken.models.register import get_model_spec

    spec = get_model_spec("MistralLarge5ForConditionalGeneration")
    assert spec.encoders[0].config_key == "vision_encoder"
    vision = {"hidden_size": 2048, "num_layers": 30}
    shim = build_params_shim({**_params(), "vision_encoder": vision}, _name_or_path="x")
    assert shim.vision_encoder == vision
    assert parse_config(shim).ml5_args.vision_config == vision
    # EngineConfig.model_config nulls unbuilt encoder sections on a copy before
    # parse_config; load_args must honour the nulled top-level section, not the
    # params payload that still carries it (else --text-model-only builds the tower)
    text_only = copy.copy(shim)
    text_only.vision_encoder = None
    assert parse_config(text_only).ml5_args.vision_config is None


def test_bad_pattern_rejected():
    with pytest.raises(ValueError, match="hybrid_layer_pattern"):
        parse_hybrid_layer_pattern("M-E-E")
