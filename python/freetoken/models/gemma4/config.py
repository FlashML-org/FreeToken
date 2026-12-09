from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from freetoken.models.blocks import validate_gqa_parallel
from freetoken.models.config import (
    FullAttentionGroupConfig,
    ModelConfig,
    RotaryConfig,
    SWAAttentionGroupConfig,
    detect_expert_quant,
)

if TYPE_CHECKING:
    from freetoken.distributed import ParallelGroup


@dataclass(frozen=True)
class VisionConfig:
    hidden_size: int
    num_layers: int
    num_heads: int
    num_kv_heads: int
    head_dim: int
    intermediate_size: int
    patch_size: int
    position_embedding_size: int
    pooling_kernel_size: int
    rms_norm_eps: float
    rope_theta: float
    hidden_act: str
    standardize: bool
    use_clipped_linears: bool
    text_hidden_size: int


@dataclass(frozen=True)
class UnifiedVisionConfig:
    """The gemma4_unified release's encoder-free vision path: one super-patch becomes one soft token."""

    hidden_size: int
    patch_dim: int
    posemb_size: int
    layer_norm_eps: float
    rms_norm_eps: float
    text_hidden_size: int


@dataclass(frozen=True)
class Gemma4EArgs:
    """What the E2B / E4B releases add to the decoder."""

    # width of one layer's per-layer input; the table holds num_layers of them per token
    per_layer_hidden_size: int
    per_layer_vocab_size: int
    # layers from here on project q only and reuse k, v of the last earlier layer of their attention type
    first_kv_shared_layer: int
    # their dense MLP's width: E2B doubles it, E4B keeps intermediate_size
    kv_shared_intermediate_size: int

    def is_kv_shared(self, layer_id: int) -> bool:
        return layer_id >= self.first_kv_shared_layer

    def kv_shared_layers(self, *groups_layer_ids: tuple[int, ...]) -> tuple[tuple[int, int], ...]:
        """``ModelConfig.kv_shared_layers``: each shared layer paired with the last earlier layer of its group."""
        pairs = []
        for layer_ids in groups_layer_ids:
            shared = [i for i in layer_ids if self.is_kv_shared(i)]
            if not shared:
                continue
            source = max((i for i in layer_ids if i < self.first_kv_shared_layer), default=None)
            if source is None:
                raise NotImplementedError(
                    "gemma4 KV-shared layers with no earlier layer of their attention type are not supported"
                )
            pairs += [(i, source) for i in shared]
        return tuple(sorted(pairs))


def gemma4_e_args(
    num_layers: int,
    per_layer_hidden_size: int,
    per_layer_vocab_size: int,
    num_kv_shared_layers: int,
    num_experts: int,
    kv_shared_intermediate_size: int,
) -> Gemma4EArgs | None:
    """None for the releases without per-layer inputs: their configs set the width to 0."""
    if not per_layer_hidden_size:
        if num_kv_shared_layers:
            raise NotImplementedError("gemma4 with KV-shared layers but no per-layer inputs is not supported")
        return None
    if num_experts:
        # the per-layer input step sits between the dense MLP's residual and layer_scalar, which the MoE block fuses
        raise NotImplementedError("gemma4 with per-layer inputs and routed experts is not supported")
    return Gemma4EArgs(
        per_layer_hidden_size, per_layer_vocab_size, num_layers - num_kv_shared_layers, kv_shared_intermediate_size
    )


def _text_config(hf_config: Any) -> tuple[Any, list[str] | None, Any]:
    top_architectures = getattr(hf_config, "architectures", None)
    if hasattr(hf_config, "text_config") and hf_config.text_config is not None:
        return hf_config.text_config, top_architectures, hf_config
    return hf_config, top_architectures, hf_config


def _parse_vision_config(top_cfg: Any, text_hidden_size: int) -> VisionConfig | UnifiedVisionConfig | None:
    vc = getattr(top_cfg, "vision_config", None)
    if vc is None:
        return None
    if getattr(vc, "num_attention_heads", None) is None:
        # the gemma4_unified release's section describes a linear embedder without attention; any other tower-less section is not served
        if getattr(vc, "model_patch_size", None) is None:
            return None
        return UnifiedVisionConfig(
            hidden_size=vc.mm_embed_dim,
            patch_dim=3 * vc.model_patch_size**2,
            posemb_size=vc.mm_posemb_size,
            layer_norm_eps=1e-5,  # the reference builds torch LayerNorms with the default eps
            rms_norm_eps=vc.rms_norm_eps,
            text_hidden_size=text_hidden_size,
        )
    rope_params = getattr(vc, "rope_parameters", None) or {}
    act = getattr(vc, "hidden_activation", "gelu_pytorch_tanh")
    act = "gelu_tanh" if "tanh" in act else act
    num_heads = vc.num_attention_heads
    return VisionConfig(
        hidden_size=vc.hidden_size,
        num_layers=vc.num_hidden_layers,
        num_heads=num_heads,
        num_kv_heads=getattr(vc, "num_key_value_heads", num_heads),
        head_dim=getattr(vc, "head_dim", None) or vc.hidden_size // num_heads,
        intermediate_size=vc.intermediate_size,
        patch_size=vc.patch_size,
        position_embedding_size=vc.position_embedding_size,
        pooling_kernel_size=vc.pooling_kernel_size,
        rms_norm_eps=vc.rms_norm_eps,
        rope_theta=float(rope_params.get("rope_theta", 100.0)),
        hidden_act=act,
        standardize=bool(getattr(vc, "standardize", True)),
        use_clipped_linears=bool(getattr(vc, "use_clipped_linears", False)),
        text_hidden_size=text_hidden_size,
    )


def _attn_geometry(cfg: Any, layer_type: str, *, is_full: bool) -> tuple[int, int]:
    """``(head_dim, num_kv_heads)`` of one gemma-4 attention type.

    transformers >= 5.15 keeps both in ``per_layer_config`` and raises on a top-level read;
    older releases flattened them, the full layers' values under a ``global_*`` twin.
    """
    if getattr(cfg, "is_heterogeneous", False):
        layer_cfg = cfg.per_layer_config[layer_type]
        return layer_cfg.head_dim, layer_cfg.num_key_value_heads
    if not is_full:
        return cfg.head_dim, cfg.num_key_value_heads
    return (
        getattr(cfg, "global_head_dim", None) or cfg.head_dim,
        getattr(cfg, "num_global_key_value_heads", cfg.num_key_value_heads),
    )


def parse_config(hf_config: Any) -> ModelConfig:
    cfg, top_architectures, top_cfg = _text_config(hf_config)
    rope_params = cfg.rope_parameters
    swa_type, full_type = "sliding_attention", "full_attention"
    sliding_rope = rope_params[swa_type]
    full_rope = rope_params[full_type]
    sliding_head_dim, sliding_kv_heads = _attn_geometry(cfg, swa_type, is_full=False)
    full_head_dim, full_kv_heads = _attn_geometry(cfg, full_type, is_full=True)
    full_partial_rotary_factor = float(full_rope.get("partial_rotary_factor", 1.0))
    sliding_layer_ids = tuple(
        i for i, layer_type in enumerate(cfg.layer_types) if layer_type != full_type
    )
    full_layer_ids = tuple(
        i for i, layer_type in enumerate(cfg.layer_types) if layer_type == full_type
    )
    full_rotary_config = RotaryConfig(
        head_dim=full_head_dim,
        rotary_dim=int(full_head_dim * full_partial_rotary_factor),
        max_position=cfg.max_position_embeddings,
        base=float(full_rope["rope_theta"]),
        scaling={
            "rope_type": full_rope.get(
                "rope_type",
                "proportional" if full_partial_rotary_factor < 1.0 else "default",
            )
        },
    )
    swa_rotary_config = RotaryConfig(
        head_dim=sliding_head_dim,
        rotary_dim=sliding_head_dim,
        max_position=cfg.max_position_embeddings,
        base=float(sliding_rope["rope_theta"]),
        scaling=None,
    )
    architectures = (
        top_architectures
        or getattr(cfg, "architectures", None)
        or ["Gemma4ForConditionalGeneration"]
    )

    # Dense Gemma 4 checkpoints (gemma-4-31B-it, gemma-4-12B "Unified") carry no experts:
    # Gemma4UnifiedTextConfig omits these fields entirely, gemma4 leaves them None. Fall
    # back to 0 so moe_enabled -> is_moe -> False routes the dense feed-forward path.
    num_experts = getattr(cfg, "num_experts", None) or 0
    num_experts_per_tok = getattr(cfg, "top_k_experts", None) or 0
    moe_intermediate_size = getattr(cfg, "moe_intermediate_size", None) or 0

    # Dense modelopt-NVFP4 (e.g. nvidia/Gemma-4-31B-IT-NVFP4): only the dense MLP is W4A16
    # FP4; attn/lm_head/embeddings stay bf16 (modelopt ignore-list). Gated on `not moe_enabled`:
    # the sibling Gemma-4-26B-A4B-NVFP4 MoE checkpoint sets the same top-level quant_algo=NVFP4
    # for its routed experts while keeping shared_mlp bf16 -- do NOT drop this gate (nor extend
    # dense_quant to Gemma4MLP.shared_mlp) without re-deriving per-component quant from the
    # checkpoint's own ignore-list.
    expert_quant = detect_expert_quant(top_cfg)
    dense_quant = "nvfp4" if (expert_quant == "nvfp4" and not num_experts > 0) else "none"
    # Gemma4UnifiedTextConfig omits the E-series fields
    e_args = gemma4_e_args(
        cfg.num_hidden_layers,
        getattr(cfg, "hidden_size_per_layer_input", None) or 0,
        getattr(cfg, "vocab_size_per_layer_input", None) or 0,
        getattr(cfg, "num_kv_shared_layers", None) or 0,
        num_experts,
        cfg.intermediate_size * (2 if getattr(cfg, "use_double_wide_mlp", False) else 1),
    )

    return ModelConfig(
        num_layers=cfg.num_hidden_layers,
        num_qo_heads=cfg.num_attention_heads,
        num_kv_heads=full_kv_heads,
        head_dim=full_head_dim,
        hidden_size=cfg.hidden_size,
        vocab_size=cfg.vocab_size,
        intermediate_size=cfg.intermediate_size,
        hidden_act="gelu_tanh",
        rms_norm_eps=cfg.rms_norm_eps,
        tie_word_embeddings=bool(getattr(cfg, "tie_word_embeddings", True)),
        rotary_config=full_rotary_config,
        num_experts=num_experts,
        num_experts_per_tok=num_experts_per_tok,
        moe_intermediate_size=moe_intermediate_size,
        norm_topk_prob=True,
        model_type=cfg.model_type,
        architectures=architectures,
        moe_enabled=num_experts > 0,
        expert_quant=expert_quant,
        dense_quant=dense_quant,
        use_qk_norm=True,
        attn_sm_scale=1.0,
        final_logit_softcapping=getattr(cfg, "final_logit_softcapping", None),
        embedding_scale=float(cfg.hidden_size) ** 0.5,
        vision_config=_parse_vision_config(top_cfg, cfg.hidden_size),
        image_token_id=getattr(top_cfg, "image_token_id", None),
        gemma4_e_args=e_args,
        kv_shared_layers=e_args.kv_shared_layers(full_layer_ids, sliding_layer_ids) if e_args is not None else (),
        attention_groups=(
            FullAttentionGroupConfig(
                name="full",
                layer_ids=full_layer_ids,
                num_kv_heads=full_kv_heads,
                head_dim=full_head_dim,
                rotary_config=full_rotary_config,
                k_eq_v=bool(getattr(cfg, "attention_k_eq_v", False)),
            ),
            SWAAttentionGroupConfig(
                name="swa",
                layer_ids=sliding_layer_ids,
                num_kv_heads=sliding_kv_heads,
                head_dim=sliding_head_dim,
                rotary_config=swa_rotary_config,
                sliding_window=cfg.sliding_window,
                bidirectional_mm_blocks=getattr(cfg, "use_bidirectional_attention", None) == "vision",
            ),
        ),
    )


def validate_parallel(tp: ParallelGroup, model_config: ModelConfig, model_path: str | None = None) -> None:
    """Validate Gemma-4's geometry and checkpoint compatibility under ``tp`` before GPU allocation."""
    n = tp.size
    if n == 1:
        return
    extra: dict[str, bool] = {}
    # Both Gemma4DenseMLP and MoE Gemma4MLP build shared_mlp of width intermediate_size.
    if model_config.intermediate_size > 0:
        extra[f"the {model_config.intermediate_size}-wide MLP"] = model_config.intermediate_size % n == 0
    if (e_args := model_config.gemma4_e_args) is not None:
        if e_args.per_layer_vocab_size > 0:
            extra[f"a {e_args.per_layer_vocab_size}-token per-layer vocab"] = e_args.per_layer_vocab_size % n == 0
        if e_args.kv_shared_intermediate_size > 0:
            extra[f"the {e_args.kv_shared_intermediate_size}-wide KV-shared MLP"] = (
                e_args.kv_shared_intermediate_size % n == 0
            )
    validate_gqa_parallel(tp, model_config, model_path, extra_splits=extra)


__all__ = ["Gemma4EArgs", "UnifiedVisionConfig", "VisionConfig", "gemma4_e_args", "parse_config", "validate_parallel"]
