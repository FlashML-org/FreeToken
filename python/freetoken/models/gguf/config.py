"""GGUF config shim: the object the model registry sees for a ``.gguf`` model.

``cached_load_hf_config`` returns one of these for GGUF paths instead of a HF
``PretrainedConfig``. It carries the architecture key (so the registry can dispatch),
the raw GGUF metadata dict, and a few derived facts that need the tensor table
(``vocab_size``, ``tie_word_embeddings``). The per-arch ``parse_gguf_config`` reads
``metadata`` to build the FreeToken ``ModelConfig``.
"""

from __future__ import annotations

import functools
import importlib
from dataclasses import dataclass, field
from typing import Any

from .mmproj import Mmproj, find_mmproj, warn_inline_vision
from .reader import gguf_architecture, load_gguf_metadata, gguf_tensor_names

# GGUF ``general.architecture`` -> FreeToken registry key (a GGUF-specific spec that
# reuses the model classes but a GGUF parse_config / iter_weights).
GGUF_ARCH_TO_REGISTRY: dict[str, str] = {
    "flint": "FlintGGUFForCausalLM",
    "deepseek4": "DeepseekV4GGUFForCausalLM",
    "deepseek41": "DeepseekV41GGUFForCausalLM",
    "gemma4": "Gemma4GGUFForCausalLM",
    "gpt-oss": "GptOssGGUFForCausalLM",
    "glm4moe": "Glm4MoeGGUFForCausalLM",
    # glm5-next: the llama.cpp spelling; glm5next: unsloth's first release
    "glm5-next": "Glm5NextGGUFForCausalLM",
    "glm5next": "Glm5NextGGUFForCausalLM",
    "llama": "LlamaGGUFForCausalLM",
    "minimax-m2": "MiniMaxM2GGUFForCausalLM",
    "minimax-m3": "MiniMaxM3GGUFForCausalLM",
    "muse-glimmer": "MuseGlimmerGGUFForCausalLM",
    "qwen2": "Qwen2GGUFForCausalLM",
    "qwen3": "Qwen3GGUFForCausalLM",
    "qwen3moe": "Qwen3MoeGGUFForCausalLM",
    "qwen35": "Qwen3_5GGUFForCausalLM",
    "qwen35moe": "Qwen3_5MoeGGUFForCausalLM",
    "qwen3vl": "Qwen3VLGGUFForCausalLM",
    "qwen3vlmoe": "Qwen3VLMoeGGUFForCausalLM",
    "qwen4exp": "Qwen4ExpGGUFForCausalLM",
    "ricursive": "RicursiveGGUFForCausalLM",
}
# (GGUF architecture, mmproj projector) -> registry key, for text GGUFs whose release is told apart only by its mmproj
GGUF_MMPROJ_TO_REGISTRY: dict[tuple[str, str], str] = {
    ("gemma4", "gemma4uv"): "Gemma4UnifiedGGUFForCausalLM",
}
# (GGUF architecture, tokenizer.ggml.pre) -> registry key, for GGUFs whose model is told apart only by its tokenizer:
# llama.cpp writes qwen4exp for both Qwen4 and Qwen3.8-Flash-Next, and pre qwen4 for Qwen4's tokenizer (qwen35 for Qwen3.8)
GGUF_TOKENIZER_TO_REGISTRY: dict[tuple[str, str], str] = {
    ("qwen4exp", "qwen4"): "Qwen4MoeGGUFForCausalLM",
}


@dataclass
class GgufConfigShim:
    architectures: list[str]
    model_path: str
    model_type: str
    metadata: dict[str, Any]
    vocab_size: int
    tie_word_embeddings: bool
    # HF config.json keys the family derives for its encoders (vision_config, image_token_id, ...), read as attributes like a HF config
    hf_fields: dict[str, Any] = field(default_factory=dict)
    # the encoder's preprocessor_config.json; None without an encoder
    preprocessor_config: dict[str, Any] | None = None

    def __getattr__(self, name: str) -> Any:
        from freetoken.utils.hf import RawConfigShim

        # __dict__ lookup: copy.copy probes attributes before the fields exist
        return getattr(RawConfigShim(self.__dict__.get("hf_fields") or {}), name)

    def to_dict(self) -> dict[str, Any]:
        """Minimal HF-config-like dict for trunk code that introspects the config
        (e.g. server arg parsing reads ``torch_dtype`` to resolve ``--dtype auto``).
        GGUF weights dequantize to a bf16 compute path."""
        return {
            "architectures": list(self.architectures),
            "model_type": self.model_type,
            "torch_dtype": "bfloat16",
            "vocab_size": self.vocab_size,
            "tie_word_embeddings": self.tie_word_embeddings,
            **self.hf_fields,
        }


def _vocab_size(model_path: str) -> int:
    from .reader import _reader

    for t in _reader(model_path).tensors:
        if t.name == "token_embd.weight":
            return int(t.shape[-1])  # ggml [hidden, vocab] -> vocab is last
    # A metadata-only GGUF (an FTW dir's source_metadata.gguf) strips the tensor table, so
    # fall back to the tokenizer vocab. llama.cpp sizes token_embd's rows to n_vocab =
    # len(tokenizer.ggml.tokens), so this equals the tensor-derived value exactly.
    toks = load_gguf_metadata(model_path).get("tokenizer.ggml.tokens")
    if toks is not None:
        return len(toks)
    raise ValueError(f"GGUF {model_path}: no token_embd.weight to size the vocab")


@functools.cache
def _mm_fields(module: str, model_path: str, mmproj: Mmproj, vocab_size: int) -> tuple[dict[str, Any], dict[str, Any] | None]:
    return importlib.import_module(module).gguf_mm_config(
        load_gguf_metadata(model_path), mmproj, vocab_size, model_path=model_path
    )


def mm_fields(model_path: str, mmproj: Mmproj) -> tuple[dict[str, Any], dict[str, Any] | None]:
    """The HF config keys and the preprocessor config that the family of the text GGUF ``model_path`` derives from ``mmproj``."""
    from freetoken.models.register import get_model_spec

    spec = get_model_spec(GGUF_ARCH_TO_REGISTRY[gguf_architecture(model_path)])
    return _mm_fields(spec.module, model_path, mmproj, _vocab_size(model_path))


def build_gguf_shim(model_path: str) -> GgufConfigShim:
    arch = gguf_architecture(model_path)
    registry_key = GGUF_ARCH_TO_REGISTRY.get(arch)
    if registry_key is None:
        raise ValueError(
            f"GGUF architecture {arch!r} is not supported "
            f"(known: {sorted(GGUF_ARCH_TO_REGISTRY)})"
        )
    names = gguf_tensor_names(model_path)
    warn_inline_vision(model_path, names)
    metadata = load_gguf_metadata(model_path)
    registry_key = GGUF_TOKENIZER_TO_REGISTRY.get((arch, metadata.get("tokenizer.ggml.pre")), registry_key)
    if names:
        # No separate output projection -> embeddings are tied.
        tie_word_embeddings = "output.weight" not in names
    else:
        # Metadata-only GGUF (an FTW dir's source_metadata.gguf): the tensor table is
        # stripped, so the fact travels as a KV written at convert time.
        from .reader import OUTPUT_WEIGHT_PRESENT_KV

        present = metadata.get(OUTPUT_WEIGHT_PRESENT_KV)
        if present is None:
            raise ValueError(
                f"{model_path}: metadata-only GGUF lacks {OUTPUT_WEIGHT_PRESENT_KV!r}; "
                "reconvert the checkpoint with the current freetoken.checkpoint.convert"
            )
        tie_word_embeddings = not present
    from freetoken.models.register import get_model_spec

    vocab_size = _vocab_size(model_path)
    spec = get_model_spec(registry_key)
    mmproj = find_mmproj(model_path) if spec.encoders else None
    if mmproj is not None:
        registry_key = GGUF_MMPROJ_TO_REGISTRY.get((arch, mmproj.projector), registry_key)
    hf_fields, preprocessor_config = ({}, None) if mmproj is None else mm_fields(model_path, mmproj)
    return GgufConfigShim(
        architectures=[registry_key],
        model_path=model_path,
        model_type=arch,
        metadata=metadata,
        vocab_size=vocab_size,
        tie_word_embeddings=tie_word_embeddings,
        hf_fields=hf_fields,
        preprocessor_config=preprocessor_config,
    )


def uniform_swiglu_clamp(model_path: str, clamp_exp: Any, clamp_shexp: Any = None) -> float:
    """The one SwiGLU clamp of the DeepSeek-V4 readers. The GGUF holds it per layer (scalar or array, the shared
    expert's optional), the model takes one value, so anything non-uniform is refused instead of taking the first."""
    values = [v for kv in (clamp_exp, clamp_shexp) if kv is not None for v in (kv if isinstance(kv, list) else [kv])]
    if len(set(map(float, values))) != 1:
        raise NotImplementedError(f"{model_path}: non-uniform swiglu_clamp_exp / swiglu_clamp_shexp is not served")
    return float(values[0])


def routed_expert_count(model_path: str, expert_count: Any, index: dict) -> int:
    """``expert_count`` when every layer's expert tensors carry it. REAP exports prune experts per layer, as a
    per-layer array or with the scalar kept but the tensors shrunk; llama.cpp refuses both, and so does this."""
    if isinstance(expert_count, list):
        raise NotImplementedError(f"{model_path}: a per-layer expert_count array (REAP-style prune) is not served")
    n_experts = int(expert_count)
    for name, info in index.items():
        if name.endswith(".ffn_gate_exps.weight") and info.ne[-1] != n_experts:
            raise NotImplementedError(
                f"{model_path}: {name} carries {info.ne[-1]} experts but expert_count says "
                f"{n_experts} (REAP-style per-layer prunes are not served)"
            )
    return n_experts


__all__ = [
    "GgufConfigShim", "GGUF_ARCH_TO_REGISTRY", "GGUF_MMPROJ_TO_REGISTRY", "GGUF_TOKENIZER_TO_REGISTRY", "build_gguf_shim",
    "routed_expert_count", "uniform_swiglu_clamp",
]
