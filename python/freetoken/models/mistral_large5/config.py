"""Engine-facing config for Mistral Large 5 (``mistral_large5``, NemoChonk-Nano).

The release ships no config.json and no HF tokenizer files: ``params.json`` is the
config (Mistral-native names, folded the way the reference vLLM config class does)
and ``tekken.json`` the tokenizer. ``hybrid_layer_pattern`` expands 72 megatron
sublayer chars into the decoder blocks: ``M``/``*`` start a block (GDP linear
attention / sparse MQA), the ``E``/``-`` after a mixer is its MoE/dense FFN, and a
run of ``E`` re-lists the same block; the weight map's ``layers.<N>`` sublayer
indices fold to blocks through ``blocks_of_sublayers`` semantics.

The checkpoint's precision is folded away at load time (weight.py): block-fp8
(e4m3 + ue8m0 per 32 columns) dense/attn weights dequantize to bf16, and the
mxfp4 routed experts load verbatim into family-local packed expert banks, so
ModelConfig reports ``expert_quant="none"`` and the engine MoE stack stays out
of the loop.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from freetoken.models.config import (
    FullAttentionGroupConfig,
    LinearGatedDeltaGroupConfig,
    ModelConfig,
    RotaryConfig,
)
from freetoken.utils.hf import RawConfigShim

PARAMS_CONFIG_NAME = "params.json"

_MIXER_SYMBOLS = {"M": "linear_attention", "*": "full_attention"}
_FFN_SYMBOLS = {"-": "dense", "E": "moe"}


def parse_hybrid_layer_pattern(pattern: str) -> tuple[list[str], list[str]]:
    """Split a hybrid layer pattern into blocks of one mixer and at most one FFN.

    Each character is a megatron sublayer. Mixers are ``M`` (GDP) and ``*``
    (full/sparse attention); ``-`` (dense) or ``E`` (moe) belongs to the mixer
    immediately before it, and a mixer followed by another mixer has ``"none"``.
    """
    mixers: list[str] = []
    ffns: list[str] = []
    for index, symbol in enumerate(pattern):
        if symbol in _MIXER_SYMBOLS:
            mixers.append(_MIXER_SYMBOLS[symbol])
            ffns.append("none")
        elif symbol in _FFN_SYMBOLS and ffns and ffns[-1] == "none":
            ffns[-1] = _FFN_SYMBOLS[symbol]
        else:
            raise ValueError(
                f"Unexpected {symbol!r} at position {index} of hybrid_layer_pattern "
                f"{pattern!r}: blocks are a mixer (M or *) and at most one "
                "feed-forward (- or E)."
            )
    return mixers, ffns


def blocks_of_sublayers(pattern: str) -> list[int]:
    """Map each sublayer index in ``pattern`` to its decoder block index."""
    blocks: list[int] = []
    block = -1
    for symbol in pattern:
        if symbol in _MIXER_SYMBOLS:
            block += 1
        blocks.append(block)
    return blocks


@dataclass(frozen=True)
class MistralLarge5Args:
    """Everything the model module needs beyond the generic ModelConfig fields."""

    pattern: str
    sublayer_blocks: tuple[int, ...]
    block_mixers: tuple[str, ...]
    block_ffns: tuple[str, ...]
    # ---- trunk shapes ----
    num_layers: int
    hidden_size: int
    num_heads: int
    vocab_size: int
    intermediate_size: int
    # ---- dense MQA attention (the ``*`` blocks) ----
    head_dim: int
    num_kv_heads: int
    rope_theta: float
    norm_eps: float
    max_position: int
    # ---- GDP linear attention (the ``M`` blocks) ----
    linear_num_key_heads: int
    linear_num_value_heads: int
    linear_key_head_dim: int
    linear_value_head_dim: int
    linear_conv_kernel_dim: int
    linear_num_householder: int
    linear_decay_lower_bound: float | None
    linear_norm_eps: float
    # ---- DSA sparse MQA + lightning indexer (on the full-attention blocks) ----
    index_topk: int
    index_n_heads: int
    index_head_dim: int
    index_rope_head_dim: int
    index_norm_eps: float
    index_sharing: tuple[str, ...]  # per full block, dsa.sharing at its mixer sublayer
    index_match_nope: bool
    fp8_indexer: bool
    fp8_kv_cache: bool
    # ---- wide residual ----
    num_residual_streams: int
    wide_residual_max_forget: float
    wide_residual_write_init_scale: float
    wide_residual_retention_init: float
    # ---- activation and experts ----
    activation_tanh_clamp_scale: float
    num_experts: int
    num_experts_per_tok: int
    routed_scale: float
    moe_intermediate_size: int
    expert_latent_size: int
    expert_latent_rms_norm: bool
    shortcut_moe_pos1: bool
    router_bias_space: str
    scoring_func: str
    unemb_logits_in_fp32: bool
    # raw sections kept for later phases (vision tower, MTP draft)
    vision_config: dict | None
    mtp_config: dict | None


def _require(name: str, got: Any, want: Any) -> None:
    if got != want:
        raise ValueError(f"mistral_large5 expects {name}={want!r}, got {got!r}.")


def build_params_shim(params: dict, _name_or_path: str | None = None) -> RawConfigShim:
    """Fold a Mistral-native ``params.json`` into an HF-shaped shim.

    Mirrors the reference config class: the dense MQA is NoPE, the fp32 dtype
    (fp32 scales alongside bf16 weights) is pinned to bf16, and the megatron
    sublayer layout is reduced to per-block ``layer_types``/``ffn_layer_types``.
    """
    params = dict(params)
    naming = params.pop("layer_naming_convention", None)
    _require("layer_naming_convention", naming, "megatron")
    _require("ffn_type", params.pop("ffn_type", None), "squared_relu")
    _require("nope", params.get("nope"), "nope")
    moe = dict(params.pop("moe", {}))
    _require("moe.shortcut_moe_pos1", moe.pop("shortcut_moe_pos1", None), True)
    latent_rms = moe.pop("expert_latent_rms_norm", None)
    _require("moe.expert_latent_rms_norm", latent_rms, True)
    gdp = dict(params.pop("gdp", {}))
    _require("gdp.n_qk_heads==n_v_heads", gdp.get("n_v_heads"), gdp.get("n_qk_heads"))
    _require("gdp.output_gate", gdp.get("output_gate"), "mamba2")
    decay = gdp.get("decay") or {
        "activation": "softplus",
        "lower_bound": gdp.get("decay_lower_bound"),
    }
    _require("gdp.decay.activation", decay.get("activation"), "softplus")

    pattern = params["hybrid_layer_pattern"]
    _require("len(hybrid_layer_pattern)==n_layers", len(pattern), params["n_layers"])
    layer_types, ffn_layer_types = parse_hybrid_layer_pattern(pattern)

    data: dict[str, Any] = {
        "architectures": ["MistralLarge5ForConditionalGeneration"],
        "model_type": "mistral_large5",
        # HF-shaped aliases for the generic readers
        "hidden_size": params["dim"],
        "num_hidden_layers": len(layer_types),
        "num_attention_heads": params["n_heads"],
        "num_key_value_heads": params["n_kv_heads"],
        "head_dim": params["head_dim"],
        "intermediate_size": params["hidden_dim"],
        "vocab_size": params["vocab_size"],
        "max_position_embeddings": max(
            int(params.get("max_position_embeddings") or 0),
            int(params.get("max_seq_len") or 128_000),
        ),
        "tie_word_embeddings": bool(params.get("tied_embeddings", False)),
        "rms_norm_eps": params["norm_eps"],
        "rope_theta": params["rope_theta"],
        "hidden_act": "clamped_relu2",
        "layer_types": layer_types,
        "ffn_layer_types": ffn_layer_types,
        # MoE, folded the reference way
        "n_routed_experts": moe["num_experts"],
        "num_experts_per_tok": moe["num_experts_per_tok"],
        "moe_intermediate_size": moe["expert_hidden_dim"],
        "moe_latent_size": moe["expert_latent_dim"],
        "n_shared_experts": moe.get("num_shared_experts", 1),
        "routed_scaling_factor": float(moe.get("routed_scale", 1.0)),
        "n_group": moe.get("num_expert_groups", 1),
        "topk_group": moe.get("num_expert_groups_per_tok", 1),
        "norm_topk_prob": moe.get("renorm_strategy", "NORMALIZED_SIGMOID")
        in ("NORMALIZED_SIGMOID", "WEIGHTS"),
        "scoring_func": "sigmoid"
        if moe.get("renorm_strategy", "NORMALIZED_SIGMOID") == "NORMALIZED_SIGMOID"
        else "softmax",
        # GDP
        "linear_num_key_heads": gdp["n_qk_heads"],
        "linear_num_value_heads": gdp["n_v_heads"],
        "linear_key_head_dim": gdp["qk_head_dim"],
        "linear_value_head_dim": gdp["v_head_dim"],
        "linear_conv_kernel_dim": gdp["conv_kernel_size"],
        "linear_num_householder": gdp["num_householder"],
        "linear_decay_lower_bound": decay.get("lower_bound"),
        # native payload kept verbatim for load_args
        "projector_gelu_tanh_approximate": bool(
            params.get("projector_gelu_tanh_approximate", True)
        ),
        "params": params,
        "moe": moe,
        "gdp": gdp,
        "residual": params.get("residual", {}),
        "dsa": params.get("dsa"),
        "vision_encoder": params.get("vision_encoder"),
        "vision_config": params.get("vision_encoder"),  # EncoderSpec config_key alias
        "mtp": params.get("mtp"),
    }
    if params.get("dtype") in ("float32", "fp32"):
        data["dtype"] = "bfloat16"
    data["activation_tanh_clamp_scale"] = float(params["squared_relu_tanh_clamp_scale"])
    return RawConfigShim(data, _name_or_path=_name_or_path)


def load_args(hf_config: Any) -> MistralLarge5Args:
    """Fold the shim's native sections into the frozen args payload."""
    params = getattr(hf_config, "params", None)
    if params is None:  # a RawConfigShim built directly from params.json
        raise ValueError("mistral_large5 config is missing the params.json payload")
    pattern = params["hybrid_layer_pattern"]
    layer_types, ffn_layer_types = parse_hybrid_layer_pattern(pattern)
    moe = hf_config.moe
    gdp = hf_config.gdp
    dsa = params.get("dsa") or {}
    wide = params.get("residual", {}).get("wide_residual", {})

    full_ids = [i for i, t in enumerate(layer_types) if t == "full_attention"]
    # dsa.sharing is a CSV over the 72 megatron sublayers (off/full/shared); a block's
    # mode is the entry at its mixer sublayer (the block's first sublayer).
    blocks = blocks_of_sublayers(pattern)
    sharing = dsa.get("sharing")
    if isinstance(sharing, str):
        sharing = [s.strip() for s in sharing.split(",")]
    if sharing is not None and len(sharing) != len(pattern):
        raise ValueError(
            f"dsa.sharing has {len(sharing)} entries, expected {len(pattern)}"
        )
    block_sharing = tuple(
        (sharing[min(i for i, x in enumerate(blocks) if x == b)] if sharing else "full")
        for b in full_ids
    )

    return MistralLarge5Args(
        pattern=pattern,
        sublayer_blocks=tuple(blocks),
        block_mixers=tuple(layer_types),
        block_ffns=tuple(ffn_layer_types),
        num_layers=len(layer_types),
        hidden_size=int(params["dim"]),
        num_heads=int(params["n_heads"]),
        vocab_size=int(params["vocab_size"]),
        intermediate_size=int(params["hidden_dim"]),
        head_dim=params["head_dim"],
        num_kv_heads=params["n_kv_heads"],
        rope_theta=float(params["rope_theta"]),
        norm_eps=float(params["norm_eps"]),
        max_position=int(hf_config.max_position_embeddings),
        linear_num_key_heads=gdp["n_qk_heads"],
        linear_num_value_heads=gdp["n_v_heads"],
        linear_key_head_dim=gdp["qk_head_dim"],
        linear_value_head_dim=gdp["v_head_dim"],
        linear_conv_kernel_dim=gdp["conv_kernel_size"],
        linear_num_householder=gdp["num_householder"],
        linear_decay_lower_bound=(gdp.get("decay") or {}).get(
            "lower_bound", gdp.get("decay_lower_bound")
        ),
        linear_norm_eps=float(gdp.get("norm_eps", params["norm_eps"])),
        index_topk=int(dsa.get("topk", 0)),
        index_n_heads=int(dsa.get("n_heads", 0)),
        index_head_dim=int(dsa.get("head_dim", 0)),
        index_rope_head_dim=int(dsa.get("rope_head_dim", 0)),
        index_norm_eps=float(dsa.get("norm_eps", 1e-6)),
        index_sharing=block_sharing,
        index_match_nope=bool(dsa.get("match_nope", False)),
        fp8_indexer=bool(dsa.get("fp8_indexer", False)),
        fp8_kv_cache=bool(dsa.get("fp8_kv_cache", False)),
        num_residual_streams=wide["num_residuals"],
        wide_residual_max_forget=float(wide["retention"]["max_forget"]),
        wide_residual_write_init_scale=float(wide["write_init_scale"]),
        wide_residual_retention_init=float(wide["retention"]["init"]),
        activation_tanh_clamp_scale=float(hf_config.activation_tanh_clamp_scale),
        num_experts=int(moe["num_experts"]),
        num_experts_per_tok=int(moe["num_experts_per_tok"]),
        routed_scale=float(moe.get("routed_scale", 1.0)),
        moe_intermediate_size=int(moe["expert_hidden_dim"]),
        expert_latent_size=moe["expert_latent_dim"],
        expert_latent_rms_norm=True,
        shortcut_moe_pos1=True,
        router_bias_space=moe.get("router_bias_space", "score"),
        scoring_func=str(hf_config.scoring_func),
        unemb_logits_in_fp32=bool(params.get("unemb_logits_in_fp32", False)),
        vision_config=params.get("vision_encoder"),
        mtp_config=params.get("mtp"),
    )


@dataclass(frozen=True)
class MistralLarge5ModelConfig(ModelConfig):
    # the checkpoint's flat vision_encoder dict rides the base vision_config field;
    # the projector gelu flavor needs its own slot
    projector_gelu_tanh_approximate: bool = True

    # the interleaved M/E block layout has neither leading-dense nor all-MoE shape,
    # so the property-based base count (num_layers - first_k_dense_replace) overstates it
    @property
    def num_moe_layers(self) -> int:
        if self.ml5_args is None:
            return super().num_moe_layers
        return sum(1 for ffn in self.ml5_args.block_ffns if ffn == "moe")


def parse_config(hf_config: Any) -> ModelConfig:
    args = load_args(hf_config)
    num_layers = len(args.block_mixers)
    linear_ids = tuple(
        i for i, t in enumerate(args.block_mixers) if t == "linear_attention"
    )
    full_ids = tuple(
        i for i, t in enumerate(args.block_mixers) if t == "full_attention"
    )

    # NoPE main attention: rope survives only in the indexer geometry.
    rotary_config = RotaryConfig(
        head_dim=args.head_dim,
        rotary_dim=0,
        max_position=args.max_position,
        base=args.rope_theta,
        scaling=None,
    )
    linear_group = LinearGatedDeltaGroupConfig(
        name="linear",
        layer_ids=linear_ids,
        num_key_heads=args.linear_num_key_heads,
        num_value_heads=args.linear_num_value_heads,
        key_head_dim=args.linear_key_head_dim,
        value_head_dim=args.linear_value_head_dim,
        conv_kernel_dim=args.linear_conv_kernel_dim,
        # the GDP output gate is silu(z) after the norm (norm_before_gate=False);
        # this field only names the activation for pool bookkeeping.
        output_gate="silu",
        num_householder=args.linear_num_householder,
        # gdn is the pool/kernel family; the GDP extras ride on ml5_args.
        variant="gdn",
    )
    full_group = FullAttentionGroupConfig(
        name="full",
        layer_ids=full_ids,
        num_kv_heads=args.num_kv_heads,
        head_dim=args.head_dim,
        rotary_config=rotary_config,
        # the lightning indexer needs the BSA index pool, which the cache manager
        # does not yet pair with hybrid-linear models; full layers attend densely.
        index_head_dim=0,
        num_index_layers=0,
        index_ratio=1,
    )
    groups = tuple(
        sorted(
            (linear_group, full_group),
            key=lambda g: g.layer_ids[0] if g.layer_ids else 1 << 30,
        )
    )

    # The checkpoint interleaves dense (blocks 0,1,38,39) and FFN-less blocks with
    # the MoE tail, so the engine's dense-prefix knob stays 0 and every block gets
    # expert slots; the family's decoder picks dense/none FFN per block from args.
    return MistralLarge5ModelConfig(
        projector_gelu_tanh_approximate=bool(
            getattr(hf_config, "projector_gelu_tanh_approximate", True)
        ),
        # EncoderSpec gates the ViT on the base field carrying the native dict
        vision_config=getattr(hf_config, "vision_encoder", None),
        num_layers=num_layers,
        num_qo_heads=int(getattr(hf_config, "num_attention_heads", 16)),
        num_kv_heads=args.num_kv_heads,
        head_dim=args.head_dim,
        hidden_size=int(hf_config.hidden_size),
        vocab_size=int(hf_config.vocab_size),
        intermediate_size=int(hf_config.intermediate_size),
        hidden_act="clamped_relu2",
        rms_norm_eps=args.norm_eps,
        tie_word_embeddings=bool(hf_config.tie_word_embeddings),
        rotary_config=rotary_config,
        attention_groups=groups,
        num_experts=int(hf_config.n_routed_experts),
        num_experts_per_tok=int(hf_config.num_experts_per_tok),
        moe_intermediate_size=int(hf_config.moe_intermediate_size),
        norm_topk_prob=bool(hf_config.norm_topk_prob),
        model_type=getattr(hf_config, "model_type", "mistral_large5"),
        architectures=list(
            getattr(
                hf_config,
                "architectures",
                ["MistralLarge5ForConditionalGeneration"],
            )
        ),
        # latent routed experts run on the engine offload banks; dense FFN stays family code
        moe_enabled=True,
        expert_quant="none",
        has_router_bias=False,
        n_shared_experts=int(hf_config.n_shared_experts),
        routed_scaling_factor=float(hf_config.routed_scaling_factor),
        n_group=int(hf_config.n_group),
        topk_group=int(hf_config.topk_group),
        attn_sm_scale=args.head_dim**-0.5,
        ml5_args=args,
    )


__all__ = [
    "PARAMS_CONFIG_NAME",
    "MistralLarge5Args",
    "blocks_of_sublayers",
    "build_params_shim",
    "load_args",
    "parse_config",
    "parse_hybrid_layer_pattern",
]
