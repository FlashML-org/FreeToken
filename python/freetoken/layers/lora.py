"""Runtime PEFT LoRA adapter loading and application for dense Linear layers."""

from __future__ import annotations

import json
import math
import os
import re
from dataclasses import dataclass
from typing import TYPE_CHECKING

import safetensors.torch
import torch
import torch.nn.functional as F

from .base import iter_ops
from .embedding import ParallelLMHead
from .linear import LinearQKVMerged, _LinearTPImpl

if TYPE_CHECKING:
    from freetoken.layers.base import BaseOP
    from freetoken.models.register import ModelSpec

_LORA_KEY_RE = re.compile(r"^(?P<mod>.+?)\.(?P<kind>lora_A|lora_B)(?:\.[^.]+)?\.weight$")


@dataclass(frozen=True)
class LoRALoadInfo:
    num_modules: int
    num_slices: int
    nbytes: int
    ranks: tuple[int, ...]


@dataclass(frozen=True)
class _LoRASlice:
    out_start: int
    out_len: int
    rank: int
    lora_b: torch.Tensor
    scaling: float


@dataclass(frozen=True)
class _TargetSpec:
    op: _LinearTPImpl | ParallelLMHead
    out_start: int
    local_out: int
    full_out: int
    full_in: int
    split_axis: int | None
    vocab_start: int | None = None
    replicated_kv_groups: int | None = None


class LoRAOp:
    """Applies one or more output-slice LoRA deltas to a Linear op's output."""

    def __init__(self, slices: list[_LoRASlice], a_tensors: list[torch.Tensor]) -> None:
        assert slices and len(slices) == len(a_tensors)
        # Concatenate A across fused slices so all segments share one shrink GEMM.
        self.a_cat = torch.cat(a_tensors, dim=0).contiguous()
        self.ranks = tuple(s.rank for s in slices)
        self.slices = tuple(slices)

    def apply(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        x_in = x if x.dtype == self.a_cat.dtype else x.to(self.a_cat.dtype)
        h = F.linear(x_in, self.a_cat)
        if len(self.slices) == 1:
            s = self.slices[0]
            delta = F.linear(h, s.lora_b)
            if delta.dtype != y.dtype:
                delta = delta.to(y.dtype)
            if s.out_start == 0 and s.out_len == y.shape[-1]:
                y.add_(delta, alpha=s.scaling)
            else:
                y[..., s.out_start : s.out_start + s.out_len].add_(delta, alpha=s.scaling)
            return y
        hs = h.split(self.ranks, dim=-1)
        for h_i, s in zip(hs, self.slices, strict=True):
            delta = F.linear(h_i, s.lora_b)
            if delta.dtype != y.dtype:
                delta = delta.to(y.dtype)
            y[..., s.out_start : s.out_start + s.out_len].add_(delta, alpha=s.scaling)
        return y


def _resolve_lora_dir(lora_path: str) -> str:
    root = os.path.abspath(os.path.expanduser(lora_path))
    if not os.path.isdir(root):
        raise FileNotFoundError(f"LoRA directory not found: {root}")
    if os.path.isfile(os.path.join(root, "adapter_config.json")):
        return root
    peft_sub = os.path.join(root, "peft")
    if os.path.isfile(os.path.join(peft_sub, "adapter_config.json")):
        return peft_sub
    raise FileNotFoundError(f"No adapter_config.json found in {root} (or {peft_sub})")


def _validate_adapter_config(cfg: dict) -> None:
    peft_type = cfg.get("peft_type", "LORA")
    if peft_type != "LORA":
        raise ValueError(f"Unsupported peft_type {peft_type!r}; only 'LORA' is supported")
    if cfg.get("use_dora"):
        raise NotImplementedError("DoRA adapters (use_dora=True) are not supported")
    if cfg.get("fan_in_fan_out"):
        raise NotImplementedError("fan_in_fan_out=True LoRA adapters are not supported")
    if cfg.get("bias", "none") != "none":
        raise NotImplementedError(f"LoRA bias={cfg.get('bias')!r} is not supported")
    if cfg.get("lora_bias"):
        raise NotImplementedError("LoRA bias (lora_bias=True) is not supported")
    if cfg.get("modules_to_save"):
        raise NotImplementedError(
            f"modules_to_save={cfg.get('modules_to_save')!r} is not supported"
        )
    if target_params := cfg.get("target_parameters"):
        sample = target_params[0] if isinstance(target_params, list) else target_params
        raise NotImplementedError(
            f"LoRA target_parameters (e.g. routed MoE expert weights {sample!r}) are not supported yet"
        )
    if cfg.get("alora_invocation_tokens") is not None:
        raise NotImplementedError("aLoRA (alora_invocation_tokens) is not supported")
    if cfg.get("use_qalora"):
        raise NotImplementedError("QA-LoRA (use_qalora=True) is not supported")
    if cfg.get("trainable_token_indices") is not None:
        raise NotImplementedError("trainable_token_indices is not supported")


def validate_peft_lora_config(lora_path: str) -> tuple[str, dict]:
    """Resolve and validate a PEFT LoRA directory before loading base weights."""
    lora_dir = _resolve_lora_dir(lora_path)
    with open(os.path.join(lora_dir, "adapter_config.json"), encoding="utf-8") as fh:
        cfg = json.load(fh)
    _validate_adapter_config(cfg)
    weights_file = os.path.join(lora_dir, "adapter_model.safetensors")
    if not os.path.isfile(weights_file):
        raise FileNotFoundError(f"Expected {weights_file} in {lora_dir}")
    return lora_dir, cfg


def _pattern_value(pattern: dict, mod_name: str, default: float | int):
    if not pattern:
        return default
    if mod_name in pattern:
        return pattern[mod_name]
    leaf = mod_name.rsplit(".", 1)[-1]
    if leaf in pattern:
        return pattern[leaf]
    for pat, val in pattern.items():
        if mod_name.endswith("." + pat) or mod_name == pat:
            return val
    return default


def _build_target_index(
    model: BaseOP,
    model_spec: ModelSpec,
    tp_size: int,
) -> tuple[dict[str, _TargetSpec], dict[str, _TargetSpec]]:
    direct: dict[str, _TargetSpec] = {}
    packed: dict[str, _TargetSpec] = {}

    for op in iter_ops(model):
        if isinstance(op, ParallelLMHead) and op.prefix:
            vocab_start, vocab_len = op.vocab_range
            direct[op.prefix] = _TargetSpec(
                op=op,
                out_start=0,
                local_out=vocab_len,
                full_out=op.num_embeddings,
                full_in=op.embedding_dim,
                split_axis=0,
                vocab_start=vocab_start,
            )
            continue
        if not isinstance(op, _LinearTPImpl) or not op.prefix:
            continue
        direct[op.prefix] = _TargetSpec(
            op=op,
            out_start=0,
            local_out=op.local_output_size,
            full_out=op.full_output_size,
            full_in=op.full_input_size,
            split_axis=op.split_axis,
        )
        for fused_leaf, part_leaves in model_spec.packed_modules_mapping:
            if op.prefix == fused_leaf:
                parent = ""
            elif op.prefix.endswith("." + fused_leaf):
                parent = op.prefix[: -len(fused_leaf)]
            else:
                continue
            if len(op.output_sizes) != len(part_leaves):
                continue
            shard_parts = None
            if tp_size > 1 and op.split_axis == 0:
                spec = getattr(op, "_shard_specs", {}).get("weight")
                if spec is not None and spec.parts is not None and len(spec.parts) == len(part_leaves):
                    shard_parts = spec.parts

            offset = 0
            is_qkv_merged = isinstance(op, LinearQKVMerged) and len(part_leaves) == 3
            full_kv = (op.full_output_size - op.output_sizes[0] * tp_size) // 2 if is_qkv_merged else 0
            for idx, (part_leaf, local_seg) in enumerate(zip(part_leaves, op.output_sizes)):
                kv_groups = None
                if is_qkv_merged:
                    full_seg = local_seg * tp_size if idx == 0 else full_kv
                    if idx > 0 and full_seg != local_seg * tp_size:
                        kv_groups = full_seg // local_seg
                elif shard_parts is not None:
                    _, split = shard_parts[idx]
                    full_seg = local_seg * tp_size if split else local_seg
                elif tp_size > 1 and op.split_axis == 0:
                    full_seg = local_seg * tp_size
                else:
                    full_seg = local_seg
                packed[f"{parent}{part_leaf}"] = _TargetSpec(
                    op=op,
                    out_start=offset,
                    local_out=local_seg,
                    full_out=full_seg,
                    full_in=op.full_input_size,
                    split_axis=0 if is_qkv_merged else op.split_axis,
                    replicated_kv_groups=kv_groups,
                )
                offset += local_seg
    return direct, packed


def _candidate_names(mod: str, model_spec: ModelSpec) -> list[str]:
    cands = [mod]
    for attr_root, ckpt_root in model_spec.checkpoint_roots:
        if mod == ckpt_root:
            cands.append(attr_root)
        elif mod.startswith(ckpt_root + "."):
            cands.append(attr_root + mod[len(ckpt_root) :])
    expanded = []
    for c in cands:
        expanded.append(c)
        for attr_seg, ckpt_seg in model_spec.checkpoint_segments:
            if f".{ckpt_seg}." in c:
                expanded.append(c.replace(f".{ckpt_seg}.", f".{attr_seg}."))
            elif c.endswith(f".{ckpt_seg}"):
                expanded.append(c[: -len(ckpt_seg)] + attr_seg)
    out = []
    for c in expanded:
        out.append(c)
        if not c.startswith("model."):
            out.append("model." + c)
    return list(dict.fromkeys(out))


def _shard_ab(
    spec: _TargetSpec,
    a_full: torch.Tensor,
    b_full: torch.Tensor,
    tp_rank: int,
    tp_size: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    if tp_size <= 1 or spec.split_axis is None:
        return a_full, b_full
    if spec.split_axis == 0:
        if spec.vocab_start is not None:
            return a_full, b_full[spec.vocab_start : spec.vocab_start + spec.local_out]
        if spec.replicated_kv_groups is not None:
            g = spec.replicated_kv_groups
            group_idx = tp_rank * g // tp_size
            return a_full, b_full.chunk(g, dim=0)[group_idx]
        if spec.local_out == spec.full_out:
            return a_full, b_full
        return a_full, b_full.chunk(tp_size, dim=0)[tp_rank]
    if spec.split_axis == 1:
        return a_full.chunk(tp_size, dim=1)[tp_rank], b_full
    raise ValueError(f"Unsupported split_axis={spec.split_axis} for LoRA sharding")


def load_peft_lora(
    model: BaseOP,
    lora_path: str,
    model_spec: ModelSpec,
    *,
    lora_scale: float = 1.0,
    dtype: torch.dtype,
    device: torch.device,
    tp_rank: int = 0,
    tp_size: int = 1,
) -> LoRALoadInfo:
    """Load a PEFT LoRA checkpoint onto matching linear ops on ``model``."""
    lora_dir, cfg = validate_peft_lora_config(lora_path)
    weights_file = os.path.join(lora_dir, "adapter_model.safetensors")

    raw_weights = safetensors.torch.load_file(weights_file, device="cpu")
    if not raw_weights:
        raise ValueError(f"No LoRA weights found in {weights_file}")

    pairs: dict[str, dict[str, torch.Tensor]] = {}
    for raw_key, tensor in raw_weights.items():
        key = raw_key.removeprefix("base_model.model.")
        m = _LORA_KEY_RE.match(key)
        if m is None:
            if ".lora_embedding_A." in key or ".lora_embedding_B." in key:
                raise NotImplementedError(f"Embedding LoRA ({raw_key!r}) is not supported")
            raise ValueError(f"Unsupported LoRA weight key: {raw_key!r}")
        pairs.setdefault(m.group("mod"), {})[m.group("kind")] = tensor

    incomplete = [k for k, v in pairs.items() if "lora_A" not in v or "lora_B" not in v]
    if incomplete:
        raise ValueError(f"Incomplete LoRA A/B pairs for modules: {incomplete[:5]}")

    direct_targets, packed_targets = _build_target_index(model, model_spec, tp_size)
    default_r = int(cfg["r"])
    default_alpha = float(cfg["lora_alpha"])
    use_rslora = bool(cfg.get("use_rslora", False))
    alpha_pattern = cfg.get("alpha_pattern") or {}
    rank_pattern = cfg.get("rank_pattern") or {}

    per_op: dict[int, tuple[_LinearTPImpl | ParallelLMHead, list[tuple[_LoRASlice, torch.Tensor]]]] = {}
    unmapped: list[str] = []

    for mod_name, ab in sorted(pairs.items()):
        spec = None
        for cand in _candidate_names(mod_name, model_spec):
            spec = direct_targets.get(cand) or packed_targets.get(cand)
            if spec is not None:
                break
        if spec is None:
            unmapped.append(mod_name)
            continue

        a_full = ab["lora_A"]
        b_full = ab["lora_B"]
        r_mod = int(_pattern_value(rank_pattern, mod_name, default_r))
        alpha_mod = float(_pattern_value(alpha_pattern, mod_name, default_alpha))
        if a_full.shape != (r_mod, spec.full_in):
            raise ValueError(
                f"LoRA {mod_name}.lora_A shape {tuple(a_full.shape)} != expected "
                f"{(r_mod, spec.full_in)} for {spec.op.prefix}"
            )
        if b_full.shape != (spec.full_out, r_mod):
            raise ValueError(
                f"LoRA {mod_name}.lora_B shape {tuple(b_full.shape)} != expected "
                f"{(spec.full_out, r_mod)} for {spec.op.prefix}"
            )

        a_local, b_local = _shard_ab(spec, a_full, b_full, tp_rank, tp_size)
        a_dev = a_local.to(device=device, dtype=dtype).contiguous()
        b_dev = b_local.to(device=device, dtype=dtype).contiguous()
        scaling = (alpha_mod / (math.sqrt(r_mod) if use_rslora else r_mod)) * float(lora_scale)
        sl = _LoRASlice(
            out_start=spec.out_start,
            out_len=spec.local_out,
            rank=r_mod,
            lora_b=b_dev,
            scaling=scaling,
        )
        per_op.setdefault(id(spec.op), (spec.op, []))[1].append((sl, a_dev))

    if unmapped:
        if any(m.endswith(".experts") or ".experts." in m for m in unmapped):
            raise NotImplementedError(
                f"Routed MoE expert LoRAs are not supported yet (unmapped: {unmapped[:4]})"
            )
        raise ValueError(
            f"Unmapped LoRA modules ({len(unmapped)}) for {type(model).__name__}: {unmapped[:8]}"
        )

    total_bytes = 0
    total_slices = 0
    ranks: set[int] = set()
    for op, entries in per_op.values():
        entries.sort(key=lambda item: item[0].out_start)
        slices = [item[0] for item in entries]
        a_tensors = [item[1] for item in entries]
        lora_op = LoRAOp(slices, a_tensors)
        op._lora = lora_op
        total_slices += len(slices)
        total_bytes += lora_op.a_cat.nbytes + sum(s.lora_b.nbytes for s in slices)
        ranks.update(lora_op.ranks)

    return LoRALoadInfo(
        num_modules=len(per_op),
        num_slices=total_slices,
        nbytes=total_bytes,
        ranks=tuple(sorted(ranks)),
    )


__all__ = ["LoRALoadInfo", "LoRAOp", "load_peft_lora", "validate_peft_lora_config"]
