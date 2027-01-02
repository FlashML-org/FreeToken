from __future__ import annotations

import json
from contextlib import ExitStack, contextmanager
from pathlib import Path

import torch
from safetensors import safe_open

from freetoken.layers.quantization import QuantKind


@contextmanager
def checkpoint(model_path):
    root = Path(model_path)
    index = json.loads((root / "consolidated.safetensors.index.json").read_text())["weight_map"]
    with ExitStack() as stack:
        shards = {}
        for name in sorted(set(index.values())):
            if Path(name).name != name or not name.endswith(".safetensors"):
                raise ValueError(f"invalid consolidated shard {name!r}")
            shards[name] = stack.enter_context(safe_open(root / name, framework="pt", device="cpu"))
        yield {key: shards[file] for key, file in index.items()}


def iter_weights(model_path, device, *, include_moe_experts, include_non_moe):
    if not include_non_moe:
        return
    with checkpoint(model_path) as files:
        for name, shard in files.items():
            if name.startswith(("mtp_", "vision_encoder.", "patch_merger.", "pre_mm_projector_norm.", "vision_language_adapter.")):
                continue
            # Ampere uses the stored BF16 projections directly. qscale_weight is for MXFP8 conversion.
            if ".experts." in name or name.endswith(".qscale_weight"):
                continue
            yield name.replace(".", "_"), shard.get_tensor(name)


def iter_expert_pieces(model_path, config, kind, *, layers=None, parallel=False, workers=8, chunk=8 << 20):
    if kind != QuantKind.MXFP4:
        return None
    if parallel:
        raise NotImplementedError("use the indexed Nano reader for consolidated shards")

    def read():
        with checkpoint(model_path) as files:
            for block in config.blocks:
                if block.bank is None or (layers is not None and block.bank not in layers):
                    continue
                for expert in range(config.num_experts):
                    prefix = f"layers.{block.mixer}.experts.{expert}."
                    parts = {}
                    for matrix, role, rows, cols in (("w1", "up", 4096, 768), ("w2", "down", 768, 4096)):
                        for suffix, divisor in (("", 2), ("_scale", 32)):
                            key = f"{prefix}{matrix}.weight{suffix}"
                            t = files[key].get_tensor(key)
                            if t.dtype != torch.uint8 or t.shape != (rows, cols // divisor):
                                raise ValueError(f"bad packed tensor {key}: {t.dtype}, {tuple(t.shape)}")
                            parts[role + suffix] = t.unsqueeze(0)
                    yield block.bank, expert, expert + 1, parts

    return read()
