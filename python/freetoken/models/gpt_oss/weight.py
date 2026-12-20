from __future__ import annotations

from typing import Iterator

import safetensors
import torch
from freetoken.layers.quantization import QuantKind
from freetoken.models.loader import (
    MergeRule,
    iter_merged_tensors,
    iter_root_safetensor_files_from_index,
)

_MERGE_RULES = {
    ".q_proj": MergeRule(".qkv_proj", "q", ("q", "k", "v")),
    ".k_proj": MergeRule(".qkv_proj", "k", ("q", "k", "v")),
    ".v_proj": MergeRule(".qkv_proj", "v", ("q", "k", "v")),
}


def iter_weights(
    model_path: str,
    device: torch.device,
    *,
    include_moe_experts: bool,
    include_non_moe: bool,
) -> Iterator[tuple[str, torch.Tensor]]:
    def tensors() -> Iterator[tuple[str, torch.Tensor]]:
        for file in iter_root_safetensor_files_from_index(model_path):
            with safetensors.safe_open(file, framework="pt", device=str(device)) as f:
                for raw_name in f.keys():
                    is_expert = ".mlp.experts." in raw_name
                    if is_expert and not include_moe_experts:
                        continue
                    if not is_expert and not include_non_moe:
                        continue
                    yield raw_name, f.get_tensor(raw_name)

    yield from iter_merged_tensors(
        tensors(),
        _MERGE_RULES,
        model_name="gpt_oss",
    )


def _expert_layer_and_name(key: str) -> tuple[int, str] | None:
    parts = key.split(".")
    if len(parts) < 6 or parts[0] != "model" or parts[1] != "layers":
        return None
    if parts[4] != "experts":
        return None
    try:
        layer_id = int(parts[2])
    except ValueError:
        return None
    return layer_id, parts[5]


_SOURCE_ROLES = {
    "gate_up_proj_blocks": "gate_up",
    "gate_up_proj_scales": "gate_up_scale",
    "gate_up_proj_bias": "gate_up_bias",
    "down_proj_blocks": "down",
    "down_proj_scales": "down_scale",
    "down_proj_bias": "down_bias",
}


def iter_expert_pieces(model_path: str, config, kind: QuantKind, *, layers=None, parallel: bool = False, workers: int = 8, chunk: int = 8 << 20):
    """gpt-oss experts as HF ships them, one piece per layer: stacked ``[E, ...]`` mxfp4
    ``_blocks`` / ``_scales`` / ``_bias`` tensors."""
    if kind is not QuantKind.MXFP4:
        return None
    if config.moe_weight_format != "mxfp4":
        raise ValueError("GPT-OSS offload requires MXFP4 expert weights")
    num_layers, num_experts = config.num_layers, config.num_experts
    keep = None if layers is None else set(layers)

    def _is_expert(name: str) -> bool:
        info = _expert_layer_and_name(name)
        return info is not None and 0 <= info[0] < num_layers and (keep is None or info[0] in keep)

    def _tensors():
        if parallel:
            from freetoken.models.weight import iter_expert_tensors_parallel

            yield from iter_expert_tensors_parallel(model_path, _is_expert, workers=workers, chunk=chunk)
            return
        for file in iter_root_safetensor_files_from_index(model_path):
            with safetensors.safe_open(file, framework="pt", device="cpu") as f:
                for name in f.keys():
                    info = _expert_layer_and_name(name)
                    if info is None:
                        continue
                    layer_id, source = info
                    if not 0 <= layer_id < num_layers:
                        raise ValueError(f"Unexpected GPT-OSS expert layer in checkpoint: {name}")
                    if keep is not None and layer_id not in keep:
                        continue
                    if source not in _SOURCE_ROLES:
                        raise ValueError(f"Unexpected GPT-OSS expert source: {name}")
                    yield name, f.get_tensor(name)

    def _pieces():
        pending: dict[int, dict[str, torch.Tensor]] = {}
        for name, tensor in _tensors():
            layer_id, source = _expert_layer_and_name(name)
            role = _SOURCE_ROLES[source]
            piece = pending.setdefault(layer_id, {})
            piece[role] = tensor
            if len(piece) == len(_SOURCE_ROLES):
                del pending[layer_id]
                yield layer_id, 0, num_experts, piece
        if pending:
            raise ValueError(f"Missing GPT-OSS expert tensors for layers {sorted(pending)[:8]}")

    return _pieces()


__all__ = [
    "iter_weights",
    "iter_expert_pieces",
]
