"""Weight stream for Mistral Large 5 (NemoChonk-Nano-95B).

The checkpoint stores block-fp8 (e4m3 with ue8m0 scales per 32 columns) beside
every quantized dense tensor; here they fold to bf16 so the model sees plain
linear weights. mxfp4 routed experts never enter the state dict: the engine
banks loader streams them through ``iter_expert_pieces``. Megatron sublayer
indices fold onto decoder blocks via ``sublayer_blocks``. Vision keys are read
by ``iter_vision_weights`` (the engine asks for them via ``include_vision``);
MTP keys belong to the draft's own readers.
"""

from __future__ import annotations

import re
from collections.abc import Iterator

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
# engine RMSNorm weights are declared F32 while this export stores them bf16;
# o_norm / indexer q_input_norm / k_norm are bf16 params that upcast at use
_F32_NORM_LEAVES = {
    "attention_norm",
    "routed_expert_norm",
    "ffn_norm",
    "shortcut_moe_pre_norm",
    "norm",
    "mtp_norm",
    "mtp_norm_e",
    "mtp_norm_h",
    # the engine keeps embedding and head weights in F32
    "embed_tokens",
    "lm_head",
}
_SKIP_PREFIXES = (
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


def _dequant_fp8(weight: torch.Tensor, qscale: torch.Tensor) -> torch.Tensor:
    # mirrors the reference loader: an F32 qscale is the linear scale itself, a
    # U8 one is an e8m0 code; block dims divide evenly for every ml5 shape
    scale = qscale.to(torch.float32)
    if scale.numel() == 1:
        return (weight.float() * scale).to(torch.bfloat16)
    m, n = scale.shape
    bm, bn = weight.shape[0] // m, weight.shape[1] // n
    deq = weight.float().view(m, bm, n, bn) * scale.view(m, 1, n, 1)
    return deq.reshape_as(weight).to(torch.bfloat16)


def _is_fp32_leaf(name: str) -> bool:
    leaf = name.removesuffix(".weight").rsplit(".", 1)[-1]
    return leaf in _F32_NORM_LEAVES or name.rsplit(".", 1)[-1] in _FP32_LEAVES


def iter_weights(
    model_path: str,
    device: torch.device,
    *,
    include_moe_experts: bool = True,
    include_non_moe: bool = True,
    include_vision: bool = True,
) -> Iterator[tuple[str, torch.Tensor]]:
    # routed experts are never in this stream (they go through iter_expert_pieces
    # into the engine banks), so include_moe_experts has no effect here; an
    # experts-only read therefore yields nothing.
    if not include_non_moe:
        return
    args = load_args(cached_load_hf_config(model_path))
    sublayer_blocks = args.sublayer_blocks
    with_vision = include_vision and getattr(args, "vision_config", None)
    vision_names: dict[str, str] = {}
    for file in tqdm(iter_weight_files(model_path), desc="Loading mistral_large5 weights"):
        # read on CPU: the fp8->bf16 dequant peaks are big and GPU staging doubles them
        with safetensors.safe_open(file, framework="pt") as f:
            for raw_name in list(f.keys()):
                if raw_name.endswith(_QSCALE_SUFFIX):
                    continue
                if raw_name.startswith(
                    ("vision_encoder.", "patch_merger.", "vision_language_adapter.", "pre_mm_projector_norm")
                ):
                    if with_vision:
                        vision_names.setdefault(raw_name, file)
                    continue
                if raw_name.startswith("mtp_"):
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
                if tensor.dtype == torch.float8_e4m3fn:
                    # only genuine fp8 storage needs the scale folded in; the
                    # preview export already dequantized the linears to bf16 and
                    # its qscale_weight keys are fake-quantizer leftovers
                    stem = raw_name.removesuffix(".weight")
                    qscale = f.get_tensor(stem + _QSCALE_SUFFIX)
                    tensor = _dequant_fp8(tensor, qscale)
                elif _is_fp32_leaf(name):
                    tensor = tensor.to(torch.float32).to(device)
                else:
                    tensor = tensor.to(device)
                yield name, tensor
    if with_vision:
        yield from _iter_vision(vision_names, device)


def iter_vision_weights(model_path: str, device: torch.device) -> Iterator[tuple[str, torch.Tensor]]:
    """The vision encoder alone, named as iter_weights names it."""
    vision_names: dict[str, str] = {}
    for file in iter_weight_files(model_path):
        with safetensors.safe_open(file, framework="pt") as f:
            for raw_name in list(f.keys()):
                if raw_name.startswith(
                    ("vision_encoder.", "patch_merger.", "vision_language_adapter.", "pre_mm_projector_norm")
                ):
                    vision_names.setdefault(raw_name, file)
    yield from _iter_vision(vision_names, device)


_VISION_ATTN_RE = re.compile(r"^vision_encoder\.transformer\.layers\.(\d+)\.attention\.(wq|wk|wv)\.weight$")
# vision linears and norms get no quant_config, so the engine declares them F32
_VISION_F32_LEAVES = {
    "attention_norm",
    "ffn_norm",
    "out_proj",
    "qkv_proj",
    "gate_proj",
    "up_proj",
    "down_proj",
    "w_in",
    "w_out",
}
_VISION_RENAMES = {
    "patch_conv.weight": "vision_tower.patch_conv_weight",
    "ln_pre.weight": "vision_tower.ln_pre_weight",
    "attention.wo.weight": "attention.out_proj.weight",
    "feed_forward.w1.weight": "feed_forward.gate_proj.weight",
    "feed_forward.w2.weight": "feed_forward.down_proj.weight",
    "feed_forward.w3.weight": "feed_forward.up_proj.weight",
    "pre_mm_projector_norm.weight": "vision_tower.pre_mm_projector_norm_weight",
    "patch_merger.merging_layer.weight": "vision_tower.merging_layer_weight",
}


def _vision_name(raw: str) -> str:
    if raw in _VISION_RENAMES:  # top-level projector keys
        return _VISION_RENAMES[raw]
    if raw.startswith("vision_language_adapter."):
        return "vision_tower." + raw[len("vision_language_adapter."):]
    if raw.startswith("vision_encoder."):
        rest = raw[len("vision_encoder."):]
        if rest in _VISION_RENAMES:  # tower heads: patch_conv, ln_pre
            return _VISION_RENAMES[rest]
        match = re.match(r"^transformer\.layers\.(\d+)\.(.*)$", rest)
        if match:
            idx, sub = match.groups()
            return f"vision_tower.transformer.{idx}." + _VISION_RENAMES.get(sub, sub)
    raise KeyError(f"unmapped vision weight {raw}")


def _iter_vision(names: dict[str, str], device: torch.device) -> Iterator[tuple[str, torch.Tensor]]:
    def load(name: str) -> torch.Tensor:
        with safetensors.safe_open(names[name], framework="pt") as f:
            return f.get_tensor(name).to(device)

    fused: set[str] = set()
    for name in sorted(names):
        if _VISION_ATTN_RE.match(name):
            fused.add(name)
            continue
        out = _vision_name(name)
        leaf = out.removesuffix(".weight").rsplit(".", 1)[-1]
        tensor = load(name)
        if leaf == "patch_conv_weight" and tensor.ndim == 4:
            # engine runs the stem patch embedding as a flat matmul over c*ph*pw
            tensor = tensor.flatten(1)
        if leaf in _VISION_F32_LEAVES:
            tensor = tensor.to(torch.float32)
        yield out, tensor
    by_block: dict[int, dict[str, str]] = {}
    for name in fused:
        idx, role = _VISION_ATTN_RE.match(name).groups()  # type: ignore[union-attr]
        by_block.setdefault(int(idx), {})[role] = name
    for idx in sorted(by_block):
        roles = by_block[idx]
        qkv = torch.cat([load(roles[r]) for r in ("wq", "wk", "wv")], dim=0)
        yield f"vision_tower.transformer.{idx}.attention.qkv_proj.weight", qkv.to(torch.float32)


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


_MTP_PREFIX = "mtp_layers.0."
_MTP_TOP_PREFIXES = ("mtp_linear.", "mtp_norm.", "mtp_norm_e.", "mtp_norm_h.")
_MTP_INDEXER_PREFIX = "mtp_layers.0.attention.indexer."
_MTP_EXPERT_RE = re.compile(r"^mtp_layers\.0\.experts\.(\d+)\.w([12])\.(weight|weight_scale)$")


def iter_mtp_weights(model_path: str, device: torch.device) -> Iterator[tuple[str, torch.Tensor]]:
    """The MTP block as the draft names it: dense linears with any fp8 scale folded,
    its experts left to the banks loader, its lightning indexer left out (the draft runs dense)."""
    seen = False
    for file in iter_weight_files(model_path):
        with safetensors.safe_open(file, framework="pt") as f:
            for raw_name in list(f.keys()):
                top = raw_name.startswith(_MTP_TOP_PREFIXES)
                if not raw_name.startswith(_MTP_PREFIX) and not top:
                    continue
                if (
                    raw_name.endswith(_QSCALE_SUFFIX)
                    or raw_name.startswith(_MTP_INDEXER_PREFIX)
                    or _MTP_EXPERT_RE.match(raw_name) is not None
                ):
                    continue
                seen = True
                tensor = f.get_tensor(raw_name)
                if tensor.dtype == torch.float8_e4m3fn:
                    stem = raw_name.removesuffix(".weight")
                    tensor = _dequant_fp8(tensor, f.get_tensor(stem + _QSCALE_SUFFIX))
                elif _is_fp32_leaf(raw_name):
                    tensor = tensor.to(torch.float32)
                name = raw_name if top else f"layers.0.{raw_name[len(_MTP_PREFIX):]}"
                yield name, tensor.to(device)
    if not seen:
        raise ValueError(f"{model_path} has no mtp_layers.0 weights")


def iter_mtp_expert_pieces(model_path: str):
    """The MTP block's routed experts as per-expert pieces for the draft's resident banks."""
    from freetoken.moe.expert_pieces import per_expert_pieces

    def locate(name: str):
        match = _MTP_EXPERT_RE.match(name)
        if match is None:
            return None
        return 0, int(match.group(1)), _EXPERT_ROLES[match.group(2)][match.group(3)]

    def tensors():
        for file in iter_weight_files(model_path):
            with safetensors.safe_open(file, framework="pt", device="cpu") as f:
                for name in list(f.keys()):
                    if _MTP_EXPERT_RE.match(name) is not None:
                        yield name, f.get_tensor(name)

    return per_expert_pieces(tensors(), locate, tensors_per_expert=4)


__all__ = [
    "iter_expert_pieces",
    "iter_mtp_expert_pieces",
    "iter_mtp_weights",
    "iter_vision_weights",
    "iter_weights",
]
