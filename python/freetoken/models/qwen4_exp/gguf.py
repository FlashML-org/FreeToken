"""Qwen3.8-Flash-Next and Qwen4-35B-A3B from a llama.cpp ``qwen4exp`` GGUF: config from the GGUF metadata, tensor names, and the converter's transforms undone.

The llama.cpp converter (conversion/qwen.py, conversion/qwen4exp.py) stores every zero-centred norm as ``w + 1``, ``A_log`` as ``-exp(A_log)``, the squeezed conv kernels, the indexer projection split into q and k, and the GDN value heads in tiled order (k-head minor). Row reorders are undone on the packed bytes; ``ssm_out`` keeps its tiled columns and the GDN layer permutes its input instead (``Qwen4ExpArgs.gdn_out_heads_tiled``).
Files converted since 2026-10-25 store matrices that read the same input as one tensor (``_MERGED``); files converted before keep them split, and both load.
The MTP layer is a ``nextn`` block after the decoder, in the trunk file or in an ``mtp-*.gguf`` sidecar.
"""

from __future__ import annotations

import re
from dataclasses import replace
from types import SimpleNamespace
from typing import TYPE_CHECKING, Iterator

import torch

from freetoken.layers.quantization.ggml_types import is_quantized
from freetoken.models.gguf.mmproj import find_mmproj, log_mmproj
from freetoken.models.gguf.reader import GgufTensorInfo, gguf_tensor_index, load_gguf_metadata
from freetoken.models.gguf.tensors import check_scales, float_tensor, fused, matrix, matrix_columns
from freetoken.models.qwen3_vl.gguf import gguf_mm_config, iter_mmproj_weights

from .config import parse_config

if TYPE_CHECKING:
    from freetoken.layers.quantization import GGUFConfig
    from freetoken.models.config import ModelConfig
    from freetoken.models.gguf.config import GgufConfigShim
    from freetoken.moe.expert_banks import ExpertBanks

_ARCH = "qwen4exp"

# HF config fields the GGUF metadata does not carry (Qwen3.8-Flash-Next's own config.json values); the n-gram base comes from the file
_FAMILY_DEFAULTS = dict(
    hidden_act="silu",
    output_gate_type="sigmoid",
    indexer_kv_heads=1,
    make_ngram_vocab_size_divisible_by=128,
    split_ngram_parts=128,
    norm_topk_prob=True,
)

_LAYER_LEAVES: dict[str, tuple[str, ...]] = {
    "linear_attn.in_proj_qkv": ("attn_qkv",),
    "linear_attn.in_proj_z": ("attn_gate",),
    "linear_attn.in_proj_b": ("ssm_beta",),
    "linear_attn.in_proj_a": ("ssm_alpha",),
    "linear_attn.out_proj": ("ssm_out",),
    "self_attn.q_proj": ("attn_q",),
    "self_attn.k_proj": ("attn_k",),
    "self_attn.v_proj": ("attn_v",),
    "self_attn.o_proj": ("attn_output",),
    "self_attn.indexer.index_q_proj": ("indexer.q_proj",),
    "self_attn.indexer.index_k_proj": ("indexer.k_proj",),
    "mlp.gate": ("ffn_gate_inp",),
    "mlp.shared_expert_gate": ("ffn_gate_inp_shexp",),
    "mlp.shared_expert.gate_proj": ("ffn_gate_shexp",),
    "mlp.shared_expert.up_proj": ("ffn_up_shexp",),
    "mlp.shared_expert.down_proj": ("ffn_down_shexp",),
    "mlp.experts.0.gate_proj": ("ffn_gate_exps",),
    "mlp.experts.0.up_proj": ("ffn_up_exps",),
    "mlp.experts.0.down_proj": ("ffn_down_exps",),
    "attn_hyper_connection.input_mix_weight_down": ("hc_attn_down",),
    "attn_hyper_connection.block_inject_weight": ("hc_attn_inject",),
    "attn_hyper_connection.input_mix_weight_up": ("hc_attn_up",),
    "mlp_hyper_connection.input_mix_weight_down": ("hc_ffn_down",),
    "mlp_hyper_connection.block_inject_weight": ("hc_ffn_inject",),
    "mlp_hyper_connection.input_mix_weight_up": ("hc_ffn_up",),
    "ple.key_proj": ("ple_key",),
    "ple.value_proj": ("ple_value",),
}
_TOP_LEAVES: dict[str, tuple[str, ...]] = {
    "model.language_model.embed_tokens": ("token_embd",),
    "lm_head": ("output",),
    "model.language_model.hyper_connection_mixer.input_mix_weight_down": ("output_hc_down",),
    "model.language_model.hyper_connection_mixer.input_mix_weight_up": ("output_hc_up",),
}
_LAYER_RE = re.compile(r"^model\.language_model\.layers\.(\d+)\.(.+)$")
# llama.cpp _SHARED_INPUT_MERGES: merged tensor -> its two parts, concatenated along output rows
_MERGED: dict[str, tuple[str, str]] = {
    "hc_attn_down_inject": ("hc_attn_down", "hc_attn_inject"),
    "hc_ffn_down_inject": ("hc_ffn_down", "hc_ffn_inject"),
    "attn_qkv_gate": ("attn_qkv", "attn_gate"),
    "ssm_beta_alpha": ("ssm_beta", "ssm_alpha"),
}
_MERGED_INTO = {part: merged for merged, parts in _MERGED.items() for part in parts}
# the MTP draft's layer reads the nextn block: the same leaves under mtp.layers.0, plus its own input and head projections
_MTP_LAYER_RE = re.compile(r"^mtp\.layers\.0\.(.+)$")
_MTP_LEAVES: dict[str, str] = {
    "mtp.fc_embedding": "nextn.eh_proj",
    "mtp.fc_hidden": "nextn.eh_proj",
    "mtp.hyper_connection_mixer.input_mix_weight_down": "nextn.hc_head_down",
    "mtp.hyper_connection_mixer.input_mix_weight_up": "nextn.hc_head_up",
}


def _block_tensors(blk: str, leaf: str, tensors: dict[str, int]) -> tuple[str, ...]:
    """The GGUF tensors (without ``.weight``) of one block's module leaf, naming the merged tensor when the file has it."""
    names = []
    for part in _LAYER_LEAVES.get(leaf, ()):
        merged = _MERGED_INTO.get(part)
        names.append(f"{blk}.{merged}" if merged and f"{blk}.{merged}.weight" in tensors else f"{blk}.{part}")
    return tuple(names)


def _nextn_blk(tensors: dict[str, int]) -> str | None:
    """The block whose ``nextn`` tensors the MTP draft reads (``blk.40``), or None in a file without them."""
    return next((name.split(".nextn.")[0] for name in tensors if name.endswith(".nextn.eh_proj.weight")), None)


def to_gguf(name: str, tensors: dict[str, int]) -> tuple[str, ...]:
    """Checkpoint module name -> the GGUF tensors (without ``.weight``) that store it; empty for modules the GGUF has no matrix for."""
    if name in _TOP_LEAVES:
        return _TOP_LEAVES[name]
    if name in _MTP_LEAVES or _MTP_LAYER_RE.match(name):
        nextn = _nextn_blk(tensors)
        if nextn is None:
            return ()
        if name in _MTP_LEAVES:
            return (f"{nextn}.{_MTP_LEAVES[name]}",)
        return _block_tensors(nextn, _MTP_LAYER_RE.match(name).group(1), tensors)
    m = _LAYER_RE.match(name)
    if m is None:
        return ()
    return _block_tensors(f"blk.{m.group(1)}", m.group(2), tensors)


def parse_gguf_config(shim: GgufConfigShim) -> ModelConfig:
    check_scales(shim.model_path)
    # a metadata-only GGUF (an FTW dir's source_metadata.gguf) has no tensor table to check
    index = gguf_tensor_index(shim.model_path)
    # the PLE row sources read no weight scale, so refuse one instead of serving the table unscaled
    if "per_layer_token_embd.scale" in index:
        raise NotImplementedError(f"{shim.model_path}: a PLE table with a weight scale (per_layer_token_embd.scale) is not supported")
    if index and "blk.0.hc_attn_down.weight" not in index and "blk.0.hc_attn_down_inject.weight" not in index:
        raise NotImplementedError(f"{shim.model_path}: no decoder layer tensors (blk.0.hc_attn_down), e.g. an MTP-only draft GGUF")
    md = shim.metadata

    def kv(key: str):
        return md[f"{_ARCH}.{key}"]

    head_dim = int(kv("attention.key_length"))
    sections = [int(s) for s in kv("rope.dimension_sections")][:3]
    ratios = [int(r) for r in kv("attention.compress_ratios")]
    n_v = int(kv("ssm.time_step_rank"))
    text = SimpleNamespace(
        **_FAMILY_DEFAULTS,
        hidden_size=int(kv("embedding_length")),
        # block_count also counts the MTP layers a GGUF may carry after the decoder
        num_hidden_layers=int(kv("block_count")) - int(md.get(f"{_ARCH}.nextn_predict_layers", 0)),
        num_attention_heads=int(kv("attention.head_count")),
        num_key_value_heads=int(kv("attention.head_count_kv")),
        head_dim=head_dim,
        rope_parameters={
            "rope_type": "default",
            "rope_theta": float(kv("rope.freq_base")),
            "partial_rotary_factor": int(kv("rope.dimension_count")) / head_dim,
            "mrope_section": sections,
            "mrope_interleaved": True,
        },
        max_position_embeddings=int(kv("context_length")),
        full_attention_interval=int(kv("full_attention_interval")),
        rms_norm_eps=float(kv("attention.layer_norm_rms_epsilon")),
        vocab_size=int(shim.vocab_size),
        tie_word_embeddings=bool(shim.tie_word_embeddings),
        num_experts=int(kv("expert_count")),
        num_experts_per_tok=int(kv("expert_used_count")),
        moe_intermediate_size=int(kv("expert_feed_forward_length")),
        shared_expert_intermediate_size=int(kv("expert_shared_feed_forward_length")),
        linear_num_key_heads=int(kv("ssm.group_count")),
        linear_num_value_heads=n_v,
        linear_key_head_dim=int(kv("ssm.state_size")),
        linear_value_head_dim=int(kv("ssm.inner_size")) // n_v,
        linear_conv_kernel_dim=int(kv("ssm.conv_kernel")),
        hc_count=int(kv("hyper_connection.count")),
        hc_lowrank=int(kv("hyper_connection.low_rank")),
        indexer_n_heads=int(kv("attention.indexer.head_count")),
        indexer_head_dim=int(kv("attention.indexer.key_length")),
        indexer_budget=int(kv("attention.indexer.top_k")),
        indexer_compress_ratio=max(ratios),
        ple_layer_ids=[int(i) + 1 for i in kv("ple.layers")],
        # the GGUF key is one n-gram head's row; HF counts all (ngram_size - 1) * heads_per_ngram heads
        ple_embed_dim=int(kv("embedding_length_per_layer_input")) * (int(kv("ple.ngram_size")) - 1) * int(kv("ple.heads_per_ngram")),
        ple_conv_kernel_size=int(kv("ple.conv_kernel")),
        ngram_size=int(kv("ple.ngram_size")),
        heads_per_ngram=int(kv("ple.heads_per_ngram")),
        # the first head's size is the first prime at or above the base, so the dummy-weight path derives every head size from it
        ngram_vocab_size_base=int(kv("ple.head_vocab_sizes")[0]),
        eos_token_id=int(kv("ple.eos_token_id")),
    )
    # with an mmproj, the id the image processor places; ple.image_token_id names the same token for text-only files
    image_token_id = getattr(shim, "image_token_id", None)
    if image_token_id is None:
        image_token_id = md.get(f"{_ARCH}.ple.image_token_id")
    hf_like = SimpleNamespace(
        text_config=text,
        # the HF model_type of the same model: llama.cpp writes pre qwen4 for Qwen4's vocabulary (Qwen3.8-Flash-Next: qwen35),
        # a family trait, where the n-gram base (1e7 vs 2e7) is a per-size hyperparameter
        model_type="qwen4_moe" if md.get("tokenizer.ggml.pre") == "qwen4" else "qwen4_exp",
        architectures=list(shim.architectures),
        image_token_id=None if image_token_id is None else int(image_token_id),
        vision_config=getattr(shim, "vision_config", None),
    )
    config = parse_config(hf_like)
    return replace(config, expert_quant="gguf", qwen4_args=replace(config.qwen4_args, gdn_out_heads_tiled=True))


# ----------------------------------------------------------------------------------------------
# Weights
# ----------------------------------------------------------------------------------------------

def _untile(t: torch.Tensor, num_k_heads: int, head_dim: int, dim: int = 0) -> torch.Tensor:
    """Tiled value heads (k-head minor) back to grouped (k-head major) along ``dim``."""
    n = t.shape[dim]
    r = n // (num_k_heads * head_dim)
    idx = torch.arange(n).view(r, num_k_heads, head_dim).transpose(0, 1).reshape(n)
    return t.index_select(dim, idx)


def _info(index: dict[str, GgufTensorInfo], name: str) -> GgufTensorInfo:
    return index[name if name in index else f"{name}.weight"]


def _norm(index: dict[str, GgufTensorInfo], name: str) -> torch.Tensor:
    return float_tensor(_info(index, name)).float() - 1.0


def _pair(index: dict[str, GgufTensorInfo], blk: str, first: str, rows: tuple[int, int]) -> tuple[GgufTensorInfo, torch.Tensor, GgufTensorInfo, torch.Tensor]:
    """``first`` and the leaf merged after it: (info, rows) of each, sliced from the merged tensor when the file has one.

    A ggml row is quantized on its own, so a row slice of the packed bytes is exact."""
    merged = _MERGED_INTO[first]
    if f"{blk}.{merged}.weight" not in index:
        a, b = _info(index, f"{blk}.{first}"), _info(index, f"{blk}.{_MERGED[merged][1]}")
        return a, matrix(a), b, matrix(b)
    info = _info(index, f"{blk}.{merged}")
    packed = matrix(info)
    if packed.shape[0] != sum(rows):
        raise ValueError(f"{info.name}: {packed.shape[0]} rows, expected {rows[0]} + {rows[1]}")
    return info, packed[: rows[0]], info, packed[rows[0] :]


def _iter_block(
    index: dict[str, GgufTensorInfo],
    md: dict,
    blk: str,
    pre: str,
    config: ModelConfig,
    layer_id: int,
) -> Iterator[tuple[str, torch.Tensor]]:
    """One decoder block (GDN or QSA, the MLP without routed experts, both hyper-connections, PLE) as ``{pre}.*`` entries; the trunk loop and the nextn draft reader share it."""
    hidden = config.hidden_size
    args = config.qwen4_args

    def t(name: str) -> GgufTensorInfo:
        return _info(index, name)

    def norm(name: str) -> torch.Tensor:
        return _norm(index, name)

    def hc(prefix: str, src: str) -> Iterator[tuple[str, torch.Tensor]]:
        down, down_rows, inject, inject_rows = _pair(index, blk, f"{src}_down", (args.hc_lowrank, args.hc_count))
        yield from fused(f"{prefix}.input_mix_weight_down_block_inject", [down, inject], [down_rows, inject_rows],
                         hidden * args.hc_count, pad_to=16)
        up = t(f"{blk}.{src}_up")
        yield from fused(f"{prefix}.input_mix_weight_up", [up], [matrix(up)], args.hc_lowrank)
        yield f"{prefix}.hc_norm.weight", norm(f"{blk}.{src}_norm")

    if config.is_linear_layer(layer_id):
        g = config.linear_attention_group()
        la = f"{pre}.linear_attn"
        nk, dk = g.num_key_heads, g.key_head_dim
        v_rows = g.num_value_heads * g.value_head_dim
        v_start = 2 * nk * dk
        qkv, qkv_rows, gate, z_rows = _pair(index, blk, "attn_qkv", (v_start + v_rows, v_rows))
        qkv_rows = torch.cat([qkv_rows[:v_start], _untile(qkv_rows[v_start:], nk, g.value_head_dim)])
        z_rows = _untile(z_rows, nk, g.value_head_dim)
        beta_info, beta, alpha_info, alpha = _pair(index, blk, "ssm_beta", (g.num_value_heads, g.num_value_heads))
        beta, alpha = _untile(beta, nk, 1), _untile(alpha, nk, 1)
        if is_quantized(qkv.ggml_type) or is_quantized(gate.ggml_type):
            yield from fused(f"{la}.in_proj_qkvz", [qkv, gate], [qkv_rows, z_rows], hidden)
            yield from fused(f"{la}.in_proj_ba", [beta_info, alpha_info], [beta, alpha], hidden)
        else:
            yield from fused(f"{la}.in_proj", [qkv, gate, beta_info, alpha_info], [qkv_rows, z_rows, beta, alpha], hidden)
        conv = float_tensor(t(f"{blk}.ssm_conv1d")).float()
        conv = torch.cat([conv[:v_start], _untile(conv[v_start:], nk, g.value_head_dim)])
        yield f"{la}.conv1d.weight", conv.unsqueeze(1)
        yield f"{la}.dt_bias", _untile(float_tensor(t(f"{blk}.ssm_dt.bias")).float(), nk, 1)
        yield f"{la}.A_log", _untile(torch.log(-float_tensor(t(f"{blk}.ssm_a")).float()), nk, 1)
        yield f"{la}.norm.weight", float_tensor(t(f"{blk}.ssm_norm"))
        yield from fused(f"{la}.out_proj", [t(f"{blk}.ssm_out")], [matrix(t(f"{blk}.ssm_out"))], v_rows)
    else:
        sa = f"{pre}.self_attn"
        parts = [t(f"{blk}.attn_{p}") for p in ("q", "k", "v")]
        yield from fused(f"{sa}.qkv_proj", parts, [matrix(p) for p in parts], hidden)
        out = t(f"{blk}.attn_output")
        yield from fused(f"{sa}.o_proj", [out], [matrix(out)], int(out.ne[0]))
        yield f"{sa}.q_norm.weight", norm(f"{blk}.attn_q_norm")
        yield f"{sa}.k_norm.weight", norm(f"{blk}.attn_k_norm")
        iq, ik = t(f"{blk}.indexer.q_proj"), t(f"{blk}.indexer.k_proj")
        yield from fused(f"{sa}.indexer.index_qk_proj", [iq, ik], [matrix(iq), matrix(ik)], hidden)
        yield f"{sa}.indexer.q_layernorm.weight", norm(f"{blk}.indexer.q_norm")
        yield f"{sa}.indexer.k_layernorm.weight", norm(f"{blk}.indexer.k_norm")

    mlp = f"{pre}.mlp"
    yield f"{mlp}.gate.weight", float_tensor(t(f"{blk}.ffn_gate_inp"))
    sg, su, sd = (t(f"{blk}.ffn_{p}_shexp") for p in ("gate", "up", "down"))
    yield from fused(f"{mlp}.shared_expert.gate_up_proj", [sg, su], [matrix(sg), matrix(su)], hidden)
    yield from fused(f"{mlp}.shared_expert.down_proj", [sd], [matrix(sd)], config.shared_expert_intermediate_size)
    yield f"{mlp}.shared_expert_gate.weight", float_tensor(t(f"{blk}.ffn_gate_inp_shexp")).reshape(1, -1)
    yield from hc(f"{pre}.attn_hyper_connection", "hc_attn")
    yield from hc(f"{pre}.mlp_hyper_connection", "hc_ffn")

    if layer_id in args.ple_layer_ids:
        ple = f"{pre}.ple"
        for proj in ("key", "value"):
            info = t(f"{blk}.ple_{proj}")
            yield from fused(f"{ple}.{proj}_proj", [info], [matrix(info)], args.ple_embed_dim)
        for n in ("key", "query", "conv"):
            yield f"{ple}.norm_{n}.weight", norm(f"{blk}.ple_norm_{n}")
        yield f"{ple}.conv1d.weight", float_tensor(t(f"{blk}.ple_conv1d")).float().unsqueeze(1)
        yield f"{ple}.ple_embedding.layer_multipliers", torch.tensor([int(x) for x in md[f"{_ARCH}.ple.layer_multipliers"]], dtype=torch.int64)
        yield f"{ple}.ple_embedding.ngram_heads_vocab_sizes", torch.tensor([int(x) for x in md[f"{_ARCH}.ple.head_vocab_sizes"]], dtype=torch.int64)
        yield f"{ple}.ple_embedding.ngram_heads_offsets", torch.tensor([int(x) for x in md[f"{_ARCH}.ple.head_offsets"]], dtype=torch.int64)


def iter_gguf_weights(
    model_path: str,
    device: torch.device,
    *,
    include_moe_experts: bool,
    include_non_moe: bool,
    include_vision: bool = True,
) -> Iterator[tuple[str, torch.Tensor]]:
    """The dense state dict from the GGUF; the routed experts load as offload banks (``freetoken.models.gguf.experts``)."""
    if not include_non_moe:
        return
    from freetoken.utils import cached_load_hf_config

    config = parse_gguf_config(cached_load_hf_config(model_path))
    vision = include_vision and config.is_multimodal
    log_mmproj(model_path, vision)
    index = gguf_tensor_index(model_path)
    md = cached_load_hf_config(model_path).metadata
    hidden = config.hidden_size

    def t(name: str) -> GgufTensorInfo:
        return _info(index, name)

    yield from fused("model.embed_tokens", [t("token_embd")], [matrix(t("token_embd"))], hidden)
    yield from fused("lm_head", [t("output")], [matrix(t("output"))], hidden)
    for proj, k in (("down", hidden * config.qwen4_args.hc_count), ("up", config.qwen4_args.hc_lowrank)):
        info = t(f"output_hc_{proj}")
        yield from fused(f"model.hyper_connection_mixer.input_mix_weight_{proj}", [info], [matrix(info)], k)
    yield "model.hyper_connection_mixer.hc_norm.weight", _norm(index, "output_hc_norm")

    # a nextn block after the decoder (block_count counts it) is the MTP draft's, read by iter_nextn_weights
    for layer in range(config.num_layers):
        yield from _iter_block(index, md, f"blk.{layer}", f"model.layers.{layer}", config, layer)

    if vision:
        yield from iter_mmproj_weights(find_mmproj(model_path))


def ple_table_info(model_path: str) -> GgufTensorInfo:
    return gguf_tensor_index(model_path)["per_layer_token_embd.weight"]


# ----------------------------------------------------------------------------------------------
# The MTP (nextn) block: in the trunk after the last decoder layer, or alone in an mtp-*.gguf sidecar
# ----------------------------------------------------------------------------------------------

def nextn_block_index(model_path: str) -> int:
    """The block that carries the nextn tensors; parse_gguf_config subtracts the same count from block_count."""
    md = load_gguf_metadata(model_path)
    nextn = int(md.get(f"{_ARCH}.nextn_predict_layers", 0))
    if nextn == 0:
        raise ValueError(
            f"{model_path}: no MTP (nextn) block to draft from: pass the model's mtp-*.gguf (or a Strata MTP pack) "
            "with --speculative-draft-model-path"
        )
    if nextn > 1:
        raise ValueError(f"{model_path}: {nextn} nextn layers, but the MTP draft reads exactly one")
    return int(md[f"{_ARCH}.block_count"]) - nextn


def iter_nextn_weights(model_path: str, config: ModelConfig) -> Iterator[tuple[str, torch.Tensor]]:
    """The nextn block as Qwen4ExpMTPDraft names it (``config`` is the draft's); its routed experts load as resident banks (``nextn_expert_banks``)."""
    blk = f"blk.{nextn_block_index(model_path)}"
    index = gguf_tensor_index(model_path)
    if f"{blk}.nextn.eh_proj.weight" not in index:
        raise ValueError(f"{model_path}: {blk} has no nextn tensors")
    hidden, args = config.hidden_size, config.qwen4_args
    # eh_proj is cat([fc_embedding, fc_hidden], dim=1): input columns [0, H) and [H, 2H)
    eh = _info(index, f"{blk}.nextn.eh_proj")
    for i, name in enumerate(("fc_embedding", "fc_hidden")):
        yield from fused(name, [eh], [matrix_columns(eh, i * hidden, (i + 1) * hidden)], hidden)
    yield "pre_fc_norm_embedding.weight", _norm(index, f"{blk}.nextn.enorm")
    yield "pre_fc_norm_hidden.weight", _norm(index, f"{blk}.nextn.hnorm")
    for proj, k in (("down", hidden * args.hc_count), ("up", args.hc_lowrank)):
        info = _info(index, f"{blk}.nextn.hc_head_{proj}")
        yield from fused(f"hyper_connection_mixer.input_mix_weight_{proj}", [info], [matrix(info)], k)
    yield "hyper_connection_mixer.hc_norm.weight", _norm(index, f"{blk}.nextn.hc_head_norm")
    # the draft's one layer is QSA (layer id 0 of its config) and reads no PLE
    yield from _iter_block(index, load_gguf_metadata(model_path), blk, "layers.0", config, 0)


def nextn_expert_banks(model_path: str, device: torch.device) -> ExpertBanks:
    """The nextn block's stacked experts as the draft's one resident ggml bank set."""
    from freetoken.models.gguf.experts import load_gguf_expert_banks

    return load_gguf_expert_banks(model_path, 1, first_layer=nextn_block_index(model_path), device=device)


def nextn_quant(model_path: str) -> GGUFConfig:
    """The draft's quant over its own file's tensor table: the trunk's for an in-file block, the sidecar's for an mtp-*.gguf at another ggml mix."""
    from freetoken.models.gguf.config import GGUF_ARCH_TO_REGISTRY
    from freetoken.models.register import checkpoint_quant_config, get_model_spec

    return checkpoint_quant_config(model_path, SimpleNamespace(model_path=model_path), get_model_spec(GGUF_ARCH_TO_REGISTRY[_ARCH]))


__all__ = [
    "gguf_mm_config", "iter_gguf_weights", "iter_nextn_weights", "nextn_block_index", "nextn_expert_banks", "nextn_quant",
    "parse_gguf_config", "ple_table_info", "to_gguf",
]
