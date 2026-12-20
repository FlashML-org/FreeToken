"""Weight stream for Mistral Large 5 (NemoChonk-Nano-95B).

The checkpoint stores block-fp8 (e4m3 with ue8m0 scales per 32 columns) beside
every quantized dense tensor; here they fold to bf16 so the model sees plain
linear weights. mxfp4 routed experts never enter the state dict: the engine
banks loader streams them through ``iter_expert_pieces``. Megatron sublayer
indices fold onto decoder blocks via ``sublayer_blocks``; the lightning
indexer, MTP and vision tower keys are filtered out with the modules that
consume them (P1+).
"""

from __future__ import annotations

import json
import re
from collections.abc import Iterator
from pathlib import Path

import safetensors
import torch
from tqdm import tqdm

from freetoken.models.loader import iter_weight_files
from freetoken.utils import cached_load_hf_config

from .config import load_args

_QSCALE_SUFFIX = ".qscale_weight"
_FP32_LEAVES = {
    "decay.A_log",
    "decay.dt_bias",
    "router_biases",
    "read_logit",
    "write_logit",
    "retention_logit",
}
_SKIP_PREFIXES = (
    "attention.indexer.",
    "mtp_",
    "vision_encoder.",
    "pre_mm_projector_norm",
    "patch_merger.",
    "vision_language_adapter.",
)
_TOP_RENAMES = {
    "tok_embeddings.weight": "model.embed_tokens.weight",
    "output.weight": "lm_head.weight",
    "norm.weight": "model.norm.weight",
}
_LAYER_RE = re.compile(r"^layers\.(\d+)\.(.+)$")


def _load_qscale_stems(model_path: str) -> frozenset[str]:
    index = Path(model_path) / "consolidated.safetensors.index.json"
    if not index.is_file():
        return frozenset()
    try:
        with index.open() as f:
            keys = json.load(f)["weight_map"]
    except (OSError, ValueError, KeyError):
        return frozenset()
    return frozenset(k[: -len(_QSCALE_SUFFIX)] for k in keys if k.endswith(_QSCALE_SUFFIX))


def _dequant_block_fp8(weight: torch.Tensor, qscale: torch.Tensor) -> torch.Tensor:
    scales = torch.exp2(qscale.to(torch.float32) - 127.0)
    scales = scales.repeat_interleave(32, dim=1)
    return (weight.to(torch.float32) * scales).to(torch.bfloat16)


def _is_fp32_leaf(name: str) -> bool:
    return name.rsplit(".", 1)[-1] in _FP32_LEAVES


def iter_weights(
    model_path: str,
    device: torch.device,
    *,
    include_moe_experts: bool = True,
    include_non_moe: bool = True,
) -> Iterator[tuple[str, torch.Tensor]]:
    args = load_args(cached_load_hf_config(model_path))
    sublayer_blocks = args.sublayer_blocks
    qscale_stems = _load_qscale_stems(model_path)
    for file in tqdm(iter_weight_files(model_path), desc="Loading mistral_large5 weights"):
        # read on CPU: the fp8->bf16 dequant peaks are big and GPU staging doubles them
        with safetensors.safe_open(file, framework="pt") as f:
            for raw_name in list(f.keys()):
                if raw_name.endswith(_QSCALE_SUFFIX) or raw_name.startswith(
                    ("vision_encoder.", "patch_merger.", "vision_language_adapter.", "mtp_", "pre_mm_projector_norm")
                ):
                    continue
                if raw_name in _TOP_RENAMES:
                    name = _TOP_RENAMES[raw_name]
                elif raw_name == "wide_residual_readout.read_logit":
                    name = "model.wide_residual_readout.read_logit"
                else:
                    match = _LAYER_RE.match(raw_name)
                    if match is None:
                        continue
                    position, rest = int(match.group(1)), match.group(2)
                    if rest.startswith(_SKIP_PREFIXES) or _EXPERT_RE.match(raw_name) is not None:
                        continue
                    name = f"model.layers.{sublayer_blocks[position]}.{rest}"
                tensor = f.get_tensor(raw_name)
                stem = raw_name.removesuffix(".weight")
                if raw_name.endswith(".weight") and stem in qscale_stems:
                    qscale = f.get_tensor(stem + _QSCALE_SUFFIX)
                    tensor = _dequant_block_fp8(tensor, qscale).to(device)
                elif _is_fp32_leaf(name):
                    tensor = tensor.to(torch.float32).to(device)
                else:
                    tensor = tensor.to(device)
                yield name, tensor


_EXPERT_RE = re.compile(r"^layers\.(\d+)\.experts\.(\d+)\.w([12])\.(weight|weight_scale)$")
_EXPERT_ROLES = {
    "1": {"weight": "gate_up", "weight_scale": "gate_up_scale"},
    "2": {"weight": "down", "weight_scale": "down_scale"},
}


def _expert_rank_map(args) -> dict[int, int]:
    """Checkpoint layer position -> MoE-layer (bank) index, in block order."""
    rank_of_block: dict[int, int] = {}
    rank = 0
    for block in range(args.num_layers):
        if args.block_ffns[block] == "moe":
            rank_of_block[block] = rank
            rank += 1
    return {
        position: rank_of_block[block]
        for position, block in enumerate(args.sublayer_blocks)
        if block in rank_of_block
    }


def iter_expert_pieces(
    model_path: str,
    config,
    kind,
    *,
    layers=None,
    parallel: bool = False,
    workers: int = 8,
    chunk: int = 8 << 20,
):
    """The mxfp4 routed experts as per-expert pieces for the engine expert banks;
    ``None`` for any other stored kind (the banks loader then falls back)."""
    from freetoken.layers.quantization.scheme import QuantKind
    from freetoken.moe.expert_pieces import per_expert_pieces

    if kind is not QuantKind.MXFP4:
        return None
    args = load_args(cached_load_hf_config(model_path))
    rank_of = _expert_rank_map(args)
    keep = None if layers is None else set(layers)

    def locate(name: str):
        match = _EXPERT_RE.match(name)
        if match is None:
            return None
        bank = rank_of.get(int(match.group(1)))
        if bank is None or (keep is not None and bank not in keep):
            return None
        return bank, int(match.group(2)), _EXPERT_ROLES[match.group(3)][match.group(4)]

    def tensors():
        for file in iter_weight_files(model_path):
            with safetensors.safe_open(file, framework="pt", device="cpu") as f:
                for name in list(f.keys()):
                    if _EXPERT_RE.match(name) and locate(name) is not None:
                        yield name, f.get_tensor(name)

    return per_expert_pieces(tensors(), locate, tensors_per_expert=4)


__all__ = ["iter_expert_pieces", "iter_weights"]
