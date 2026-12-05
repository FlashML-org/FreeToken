"""qwen4_exp weight loading against synthetic checkpoints shaped like the released ones.

The tensors are tiny but the key names, dtypes and the fusion geometry that matters
(hc_lowrank=320 + hc_count=4 -> a 12-row zero pad; 128-row block scales) are the real ones.
"""

from __future__ import annotations

import json
import random
import sys
from types import SimpleNamespace

import pytest
import torch
from safetensors.torch import save_file

from freetoken.distributed import set_tp_info, try_get_tp_info
from freetoken.kernel.aot_models import SUPPORTED_MODELS, expert_bank_row_bytes
from freetoken.models.qwen4_exp.weight import (
    _ZERO_CENTERED_NORM_SUFFIXES,
    _DenseReader,
    iter_weights,
    load_ple_table,
    nvfp4_expert_spec,
)
from freetoken.models.register import get_model_spec
from freetoken.moe.host_banks import HostBank, read_range_into

from .common import LM, RADIXARK_NVFP4, hf_config, install_quant_config, meta_state_dict, mixed_precision_quant

H = 128  # hidden_size; every block-fp8 projection needs in/out multiples of 128
HC = 4  # hc_count
LR = 320  # hc_lowrank; kept real so the merged HC pad is the real (-(320+4)) % 16 = 12
HCH = HC * H  # hyper-connection stream width
KH, VH, HD = 2, 4, 32  # GDN key / value heads, head dim: qkv rows 256, z rows 128
QH, KVH, AHD = 4, 2, 64  # QSA q / kv heads, head dim: q rows 512, k / v rows 128
IHD = 64  # indexer head dim
BLOCK = 128
E, I = 3, 6  # routed experts, moe_intermediate_size
NGRAM_DIM, NGRAM_ROWS, NGRAM_SHARDS = 4, 7, 4


@pytest.fixture(scope="session", autouse=True)
def _tp_info():
    if try_get_tp_info() is None:
        set_tp_info(rank=0, size=1)


def _bf16(*shape: int) -> torch.Tensor:
    return torch.randn(*shape).to(torch.bfloat16)


def _hc_weights(prefix: str, inject: bool) -> dict[str, torch.Tensor]:
    w = {
        f"{prefix}.hc_norm.weight": _bf16(HCH),
        f"{prefix}.input_mix_weight_down.weight": _bf16(LR, HCH),
        f"{prefix}.input_mix_weight_up.weight": _bf16(HCH, LR),
    }
    if inject:
        w[f"{prefix}.block_inject_weight.weight"] = _bf16(HC, HCH)
    return w


def _fp8_scale(weight: torch.Tensor) -> torch.Tensor:
    return torch.rand(weight.shape[0] // BLOCK, weight.shape[1] // BLOCK) + 0.5


def _raw_checkpoint(dense_fp8: bool = False, channel_fp8: bool = False, mxfp8_scale: str | None = None) -> dict[str, torch.Tensor]:
    """Layer 0 = GDN + PLE, layer 1 = QSA; plus the mtp / visual / routed-expert noise.

    ``dense_fp8`` stores the attention and GDN qkv|z / out projections as 128x128 block-fp8 (e4m3 ``.weight`` + fp32 ``.weight_scale_inv``) like the community NVFP4-FP8 requants.
    ``channel_fp8`` stores those and the shared experts as per-channel fp8 (e4m3 ``.weight`` + bf16 ``[rows, 1]`` ``.weight_scale``) like the llm-compressor requants.
    ``mxfp8_scale`` stores the attention and GDN qkv|z / out projections as MXFP8 (e4m3 ``.weight`` + uint8 e8m0 codes per 32 inputs) under that scale suffix.
    """
    lm = "model.language_model"
    raw: dict[str, torch.Tensor] = {
        f"{lm}.embed_tokens.weight": _bf16(11, H),
        "lm_head.weight": _bf16(11, H),
    }
    raw.update(_hc_weights(f"{lm}.hyper_connection_mixer", inject=False))
    for layer in (0, 1):
        raw.update(_hc_weights(f"{lm}.layers.{layer}.attn_hyper_connection", inject=True))
        raw.update(_hc_weights(f"{lm}.layers.{layer}.mlp_hyper_connection", inject=True))
        raw.update({
            f"{lm}.layers.{layer}.mlp.gate.weight": _bf16(E, H),
            f"{lm}.layers.{layer}.mlp.shared_expert.gate_proj.weight": _bf16(I, H),
            f"{lm}.layers.{layer}.mlp.shared_expert.up_proj.weight": _bf16(I, H),
            f"{lm}.layers.{layer}.mlp.shared_expert.down_proj.weight": _bf16(H, I),
            f"{lm}.layers.{layer}.mlp.shared_expert_gate.weight": _bf16(1, H),
        })
        for expert in range(E):
            base = f"{lm}.layers.{layer}.mlp.experts.{expert}"
            for proj, out, inn in (("gate_proj", I, H), ("up_proj", I, H), ("down_proj", H, I)):
                raw[f"{base}.{proj}.weight"] = torch.randint(
                    0, 256, (out, inn // 2), dtype=torch.uint8
                )
                raw[f"{base}.{proj}.weight_scale"] = torch.ones(
                    out, inn // 16 or 1, dtype=torch.float8_e4m3fn
                )
                raw[f"{base}.{proj}.weight_scale_2"] = torch.tensor(0.5)
                raw[f"{base}.{proj}.input_scale"] = torch.tensor(0.25)
    gdn = f"{lm}.layers.0.linear_attn"
    raw.update({
        f"{gdn}.in_proj_qkv.weight": _bf16(2 * KH * HD + VH * HD, H),
        f"{gdn}.in_proj_z.weight": _bf16(VH * HD, H),
        f"{gdn}.in_proj_b.weight": _bf16(VH, H),
        f"{gdn}.in_proj_a.weight": _bf16(VH, H),
        f"{gdn}.conv1d.weight": _bf16(2 * KH * HD + VH * HD, 1, 4),
        f"{gdn}.A_log": _bf16(VH),
        f"{gdn}.dt_bias": _bf16(VH),
        f"{gdn}.norm.weight": _bf16(HD),
        f"{gdn}.out_proj.weight": _bf16(H, VH * HD),
    })
    ple = f"{lm}.layers.0.ple"
    raw.update({
        f"{ple}.key_proj.weight": _bf16(HCH, H),
        f"{ple}.value_proj.weight": _bf16(H, H),
        f"{ple}.norm_key.weight": _bf16(HCH),
        f"{ple}.norm_query.weight": _bf16(HCH),
        f"{ple}.norm_conv.weight": _bf16(HCH),
        f"{ple}.conv1d.weight": _bf16(HCH, 1, 4),
        f"{ple}.ple_embedding.layer_multipliers": torch.randint(1, 1 << 40, (3,)),
        f"{ple}.ple_embedding.ngram_heads_offsets": torch.arange(4),
        f"{ple}.ple_embedding.ngram_heads_vocab_sizes": torch.full((4,), 5),
    })
    attn = f"{lm}.layers.1.self_attn"
    raw.update({
        f"{attn}.q_proj.weight": _bf16(2 * QH * AHD, H),
        f"{attn}.k_proj.weight": _bf16(KVH * AHD, H),
        f"{attn}.v_proj.weight": _bf16(KVH * AHD, H),
        f"{attn}.o_proj.weight": _bf16(H, QH * AHD),
        f"{attn}.q_norm.weight": _bf16(AHD),
        f"{attn}.k_norm.weight": _bf16(AHD),
        f"{attn}.indexer.index_qk_proj.weight": _bf16(5 * IHD, H),
        f"{attn}.indexer.q_layernorm.weight": _bf16(IHD),
        f"{attn}.indexer.k_layernorm.weight": _bf16(IHD),
    })
    raw.update({
        "mtp.hyper_connection_mixer.hc_norm.weight": _bf16(HCH),
        "mtp.layers.0.self_attn.q_proj.weight": _bf16(2 * QH * AHD, H),
        "mtp.layers.0.mlp.experts.gate_up_proj": _bf16(E, 2 * I, H),
        "mtp.layers.0.mlp.experts.down_proj": _bf16(E, H, I),
        "model.visual.blocks.0.attn.qkv.weight": _bf16(3 * H, H),
        "model.visual.merger.norm.weight": _bf16(H),
    })
    if dense_fp8:
        for module in (f"{gdn}.in_proj_qkv", f"{gdn}.in_proj_z", f"{gdn}.out_proj",
                       *(f"{attn}.{p}_proj" for p in "qkvo")):
            weight = raw[f"{module}.weight"]
            raw[f"{module}.weight"] = weight.to(torch.float8_e4m3fn)
            raw[f"{module}.weight_scale_inv"] = _fp8_scale(weight)
    if channel_fp8:
        for module in _channel_fp8_modules(gdn_layers=(0,), attn_layers=(1,), mlp_layers=(0, 1)):
            weight = raw[f"{module}.weight"]
            raw[f"{module}.weight"] = weight.to(torch.float8_e4m3fn)
            raw[f"{module}.weight_scale"] = (torch.rand(weight.shape[0], 1) + 0.5).to(torch.bfloat16)
    if mxfp8_scale is not None:
        for module in (f"{gdn}.in_proj_qkv", f"{gdn}.in_proj_z", f"{gdn}.out_proj", *(f"{attn}.{p}_proj" for p in "qkvo")):
            weight = raw[f"{module}.weight"]
            raw[f"{module}.weight"] = weight.to(torch.float8_e4m3fn)
            raw[f"{module}.{mxfp8_scale}"] = torch.randint(120, 135, (weight.shape[0], weight.shape[1] // 32), dtype=torch.uint8)
    return raw


FP8_DENSE_QUANT = mixed_precision_quant(gdn_layers=(0,), attn_layers=(1,), moe_layers=(0, 1))


# ModelOpt MIXED_PRECISION with MXFP8 attention / GDN projections, as in nvidia/Qwen3.8-Flash-Next-FP4-Local
MXFP8_DENSE_QUANT = {
    **FP8_DENSE_QUANT,
    "quantized_layers": {
        k: ({"quant_algo": "MXFP8", "group_size": 32} if v["quant_algo"] == "FP8_PB_WO" else v)
        for k, v in FP8_DENSE_QUANT["quantized_layers"].items()
    },
}


def _channel_fp8_modules(gdn_layers, attn_layers, mlp_layers) -> list[str]:
    return (
        [f"{LM}.layers.{i}.linear_attn.{p}" for i in gdn_layers for p in ("in_proj_qkv", "in_proj_z", "out_proj")]
        + [f"{LM}.layers.{i}.self_attn.{p}_proj" for i in attn_layers for p in "qkvo"]
        + [f"{LM}.layers.{i}.mlp.shared_expert.{p}_proj" for i in mlp_layers for p in ("gate", "up", "down")]
    )


# llm-compressor mixed-precision as in orcarouter/Qwen3.8-Flash-Next-Uncensored-NVFP4: per-channel fp8 dense, weight-only NVFP4 experts
CT_CHANNEL_FP8_QUANT = {
    "quant_method": "compressed-tensors",
    "format": "mixed-precision",
    "quantization_status": "compressed",
    "config_groups": {
        "group_0": {
            "format": "naive-quantized",
            "targets": _channel_fp8_modules(gdn_layers=(0,), attn_layers=(1,), mlp_layers=(0, 1)),
            "weights": {"num_bits": 8, "type": "float", "strategy": "channel", "symmetric": True, "dynamic": False},
            "input_activations": None,
        },
        "group_1": {
            "format": "nvfp4-pack-quantized",
            "targets": [r"re:.*mlp\.experts\..*proj$"],
            "weights": {"num_bits": 4, "type": "float", "strategy": "tensor_group", "group_size": 16, "symmetric": True, "dynamic": False},
            "input_activations": None,
        },
    },
    "ignore": ["lm_head"],
}


def _config_json(quantization_config) -> dict:
    cfg = hf_config(
        num_layers=2, head_dim=AHD, num_q=QH, num_kv=KVH, index_head_dim=IHD, index_heads=2,
        budget=16, hidden=H, max_position=4096, rope_theta=10000.0,
        layer_types=["linear_attention", "full_attention"],
        linear_num_key_heads=KH, linear_num_value_heads=VH,
        linear_key_head_dim=HD, linear_value_head_dim=HD,
        hc_lowrank=LR, ple_layer_ids=[1],
        num_experts=E, moe_intermediate_size=I, shared_expert_intermediate_size=I,
    )
    return {**vars(cfg), "text_config": vars(cfg.text_config), "quantization_config": quantization_config}


def _ngram_table() -> tuple[dict[str, torch.Tensor], torch.Tensor]:
    prefix = "model.language_model.layers.0.ple.ple_embedding.ngram_embedding"
    shards = {
        f"{prefix}.shard_{i}.weight": (
            torch.arange(i * NGRAM_ROWS * NGRAM_DIM, (i + 1) * NGRAM_ROWS * NGRAM_DIM)
            .remainder(200).to(torch.uint8).view(NGRAM_ROWS, NGRAM_DIM).view(torch.float8_e4m3fn)
        )
        for i in range(NGRAM_SHARDS)
    }
    scale = torch.tensor([0.125], dtype=torch.bfloat16)
    shards[f"{prefix}.weight_scale"] = scale
    return shards, scale


def _write_checkpoint(folder, raw: dict[str, torch.Tensor], quantization_config) -> tuple[str, dict[str, torch.Tensor]]:
    table, _scale = _ngram_table()
    # Spread the dense tensors over two shards so the fusion buffer has to survive a file
    # boundary, and put the n-gram table in its own shards like the real checkpoint does.
    names = sorted(raw)
    save_file({n: raw[n] for n in names[::2]}, str(folder / "model-bf16-00001.safetensors"))
    save_file({n: raw[n] for n in names[1::2]}, str(folder / "model-bf16-00002.safetensors"))
    shard_names = sorted(table)
    save_file({n: table[n] for n in shard_names[:2]}, str(folder / "model-plefp8-00000.safetensors"))
    save_file({n: table[n] for n in shard_names[2:]}, str(folder / "model-plefp8-00001.safetensors"))
    (folder / "config.json").write_text(json.dumps(_config_json(quantization_config)))
    return str(folder), {**raw, **table}


def _load(folder: str, *, vision: bool = True) -> dict[str, torch.Tensor]:
    install_quant_config(folder)
    return {
        name: tensor.clone()
        for name, tensor in iter_weights(
            folder, torch.device("cpu"), include_moe_experts=True, include_non_moe=True, include_vision=vision
        )
    }


@pytest.fixture(scope="module")
def checkpoint(tmp_path_factory) -> tuple[str, dict[str, torch.Tensor]]:
    torch.manual_seed(0)
    return _write_checkpoint(tmp_path_factory.mktemp("qwen4_exp_ckpt"), _raw_checkpoint(), None)


@pytest.fixture(scope="module")
def loaded(checkpoint) -> dict[str, torch.Tensor]:
    return _load(checkpoint[0])


@pytest.fixture(scope="module")
def checkpoint_fp8(tmp_path_factory) -> tuple[str, dict[str, torch.Tensor]]:
    torch.manual_seed(1)
    return _write_checkpoint(
        tmp_path_factory.mktemp("qwen4_exp_fp8_ckpt"), _raw_checkpoint(dense_fp8=True), FP8_DENSE_QUANT
    )


@pytest.fixture(scope="module")
def loaded_fp8(checkpoint_fp8) -> dict[str, torch.Tensor]:
    return _load(checkpoint_fp8[0])


@pytest.fixture(scope="module")
def checkpoint_fp8_channel(tmp_path_factory) -> tuple[str, dict[str, torch.Tensor]]:
    torch.manual_seed(3)
    return _write_checkpoint(
        tmp_path_factory.mktemp("qwen4_exp_fp8_channel_ckpt"), _raw_checkpoint(channel_fp8=True), CT_CHANNEL_FP8_QUANT
    )


def test_tower_keys_come_out_under_the_prefix_load_weight_filters(loaded):
    assert {n for n in loaded if "visual" in n} == {"visual.blocks.0.attn.qkv.weight", "visual.merger.norm.weight"}


def test_mtp_experts_and_table_never_loaded(loaded):
    for name in loaded:
        assert not name.startswith("mtp.")
        assert ".mlp.experts." not in name
        assert "ngram_embedding" not in name
        assert not name.endswith((".weight_scale", ".weight_scale_2", ".input_scale", ".weight_scale_inv"))


def test_hc_merge_is_down_then_inject_then_zero_pad(loaded, checkpoint):
    _folder, raw = checkpoint
    key = "model.layers.0.attn_hyper_connection.input_mix_weight_down_block_inject.weight"
    merged = loaded[key]
    assert merged.shape == (LR + HC + 12, HCH)  # pad = (-(320 + 4)) % 16
    down = raw["model.language_model.layers.0.attn_hyper_connection.input_mix_weight_down.weight"]
    inject = raw["model.language_model.layers.0.attn_hyper_connection.block_inject_weight.weight"]
    assert torch.equal(merged[:LR], down)
    assert torch.equal(merged[LR:LR + HC], inject)
    assert torch.equal(merged[LR + HC:], torch.zeros(12, HCH, dtype=merged.dtype))


def test_top_level_mixer_keeps_the_unmerged_down(loaded, checkpoint):
    _folder, raw = checkpoint
    got = loaded["model.hyper_connection_mixer.input_mix_weight_down.weight"]
    assert got.shape == (LR, HCH)
    assert torch.equal(
        got, raw["model.language_model.hyper_connection_mixer.input_mix_weight_down.weight"]
    )
    assert torch.equal(
        loaded["model.hyper_connection_mixer.input_mix_weight_up.weight"],
        raw["model.language_model.hyper_connection_mixer.input_mix_weight_up.weight"],
    )


def test_qkv_fusion_slices_back_to_q_k_v(loaded, checkpoint):
    _folder, raw = checkpoint
    attn = "model.language_model.layers.1.self_attn"
    parts = [raw[f"{attn}.{p}_proj.weight"] for p in ("q", "k", "v")]
    fused = loaded["model.layers.1.self_attn.qkv_proj.weight"]
    assert fused.shape == (2 * QH * AHD + 2 * KVH * AHD, H)  # q carries the output gate
    for part, back in zip(parts, torch.split(fused, [p.shape[0] for p in parts], dim=0)):
        assert torch.equal(part, back)


def test_gdn_in_proj_slices_round_trip(loaded, checkpoint):
    _folder, raw = checkpoint
    gdn = "model.language_model.layers.0.linear_attn"
    parts = [raw[f"{gdn}.in_proj_{p}.weight"] for p in ("qkv", "z", "b", "a")]
    fused = loaded["model.layers.0.linear_attn.in_proj.weight"]
    assert fused.shape == (sum(p.shape[0] for p in parts), H)
    splits = torch.split(fused, [p.shape[0] for p in parts], dim=0)
    for part, back in zip(parts, splits):
        assert torch.equal(part, back)


def test_shared_expert_gate_up_merge(loaded, checkpoint):
    _folder, raw = checkpoint
    base = "model.language_model.layers.1.mlp.shared_expert"
    merged = loaded["model.layers.1.mlp.shared_expert.gate_up_proj.weight"]
    assert torch.equal(merged[:I], raw[f"{base}.gate_proj.weight"])
    assert torch.equal(merged[I:], raw[f"{base}.up_proj.weight"])


ZERO_CENTERED = (
    "model.layers.0.attn_hyper_connection.hc_norm.weight",
    "model.layers.0.mlp_hyper_connection.hc_norm.weight",
    "model.hyper_connection_mixer.hc_norm.weight",
    "model.layers.0.ple.norm_key.weight",
    "model.layers.0.ple.norm_query.weight",
    "model.layers.0.ple.norm_conv.weight",
    "model.layers.1.self_attn.q_norm.weight",
    "model.layers.1.self_attn.k_norm.weight",
    "model.layers.1.self_attn.indexer.q_layernorm.weight",
    "model.layers.1.self_attn.indexer.k_layernorm.weight",
)


def test_zero_centered_norms_are_loaded_raw(loaded, checkpoint):
    """(1+w) is applied at runtime in fp32, so the loader must not fold it into the bf16 weight."""
    _folder, raw = checkpoint
    for name in ZERO_CENTERED:
        raw_name = name.replace("model.", "model.language_model.", 1)
        assert torch.equal(loaded[name], raw[raw_name]), name


def test_the_zero_centered_suffix_list_covers_every_such_norm():
    assert {n for n in ZERO_CENTERED if n.endswith(_ZERO_CENTERED_NORM_SUFFIXES)} == set(ZERO_CENTERED)
    assert not "model.layers.0.linear_attn.norm.weight".endswith(_ZERO_CENTERED_NORM_SUFFIXES)


def test_gdn_gated_norm_passes_through(loaded, checkpoint):
    _folder, raw = checkpoint
    assert torch.equal(
        loaded["model.layers.0.linear_attn.norm.weight"],
        raw["model.language_model.layers.0.linear_attn.norm.weight"],
    )


def test_hash_constants_stay_int64(loaded):
    for leaf in ("layer_multipliers", "ngram_heads_offsets", "ngram_heads_vocab_sizes"):
        assert loaded[f"model.layers.0.ple.ple_embedding.{leaf}"].dtype is torch.int64


def test_load_ple_table_concatenates_shards_in_index_order(checkpoint):
    folder, raw = checkpoint
    args = SimpleNamespace(split_ngram_parts=NGRAM_SHARDS, ngram_head_dim=NGRAM_DIM)
    table = load_ple_table(folder, args, pin=False)
    assert table.tensor.shape == (NGRAM_SHARDS * NGRAM_ROWS, NGRAM_DIM)
    assert table.tensor.dtype is torch.float8_e4m3fn
    prefix = "model.language_model.layers.0.ple.ple_embedding.ngram_embedding"
    for shard in range(NGRAM_SHARDS):
        rows = table.tensor[shard * NGRAM_ROWS: (shard + 1) * NGRAM_ROWS]
        assert torch.equal(rows.view(torch.uint8),
                           raw[f"{prefix}.shard_{shard}.weight"].view(torch.uint8))
    assert table.weight_scale.dtype is torch.bfloat16
    assert float(table.weight_scale) == 0.125


def test_load_ple_table_reads_an_unscaled_bf16_table(tmp_path):
    prefix = "model.language_model.layers.0.ple.ple_embedding.ngram_embedding"
    shards = {f"{prefix}.shard_{i}.weight": _bf16(NGRAM_ROWS, NGRAM_DIM) for i in range(NGRAM_SHARDS)}
    save_file(shards, str(tmp_path / "model.safetensors"))
    table = load_ple_table(str(tmp_path), SimpleNamespace(split_ngram_parts=NGRAM_SHARDS, ngram_head_dim=NGRAM_DIM), pin=False)
    assert torch.equal(table.tensor, torch.cat([shards[f"{prefix}.shard_{i}.weight"] for i in range(NGRAM_SHARDS)]))
    assert float(table.weight_scale) == 1.0


def test_load_ple_table_rejects_a_shard_count_mismatch(checkpoint):
    folder, _raw = checkpoint
    args = SimpleNamespace(split_ngram_parts=NGRAM_SHARDS + 1, ngram_head_dim=NGRAM_DIM)
    with pytest.raises(ValueError, match="shards 0"):
        load_ple_table(folder, args, pin=False)


# ======================================================================================
# read_range_into: the O_DIRECT byte-range read the PLE table load is built on
# ======================================================================================


@pytest.fixture(scope="module")
def blob(tmp_path_factory) -> tuple[str, bytes]:
    data = random.Random(7).randbytes(5_000_003)
    path = tmp_path_factory.mktemp("blob") / "data.bin"
    path.write_bytes(data)
    return str(path), data


@pytest.fixture(params=["platform", "buffered"])
def range_reader(request, monkeypatch) -> str:
    """Run each read test through the platform's reader and through the buffered one a file system that refuses direct reads gets."""
    if request.param == "buffered":
        import freetoken.moe.host_banks as host_banks

        def refused(path):
            raise OSError(f"{path}: the file system refuses direct reads")

        monkeypatch.setattr(host_banks, "DirectFile", refused)
    return request.param


@pytest.mark.parametrize("file_offset, nbytes, dest_offset", [
    (1, 4095, 0),                 # sub-block, unaligned source
    (2239, 1_000_000, 0),         # the real checkpoint's header-end phase
    (4095, 4097, 1),              # straddles two block boundaries
    (4_999_000, 1003, 123_456),   # runs to EOF
    (0, 5_000_003, 0),            # the whole file, its length off a block
    (4096, 8192, 4096),           # source and destination aligned alike: read straight into the bank
    (12_345, 3_000_000, 777),     # many chunks, every one of them off a block on both sides
])
def test_read_range_into_matches_the_file(blob, range_reader, file_offset, nbytes, dest_offset):
    path, data = blob
    bank = HostBank((6_000_000,), torch.uint8)
    view = bank.memoryview()
    got = read_range_into(view, path, file_offset=file_offset, nbytes=nbytes,
                          dest_offset=dest_offset, chunk=1 << 20)
    assert got == nbytes
    assert bytes(view[dest_offset:dest_offset + nbytes]) == data[file_offset:file_offset + nbytes]


def test_read_range_into_is_chunk_and_thread_safe(blob, range_reader):
    path, data = blob
    bank = HostBank((6_000_000,), torch.uint8)
    view = bank.memoryview()
    read_range_into(view, path, file_offset=2239, nbytes=4_000_000, dest_offset=1024,
                    workers=8, chunk=64 << 10)
    assert bytes(view[1024:1024 + 4_000_000]) == data[2239:2239 + 4_000_000]


@pytest.mark.skipif(sys.platform != "win32", reason="which reader Windows takes")
def test_windows_reads_a_range_unbuffered(blob, monkeypatch):
    # through the file cache a reader at very low I/O priority crawls; unbuffered it keeps the disk's pace
    import freetoken.moe.host_banks as host_banks

    def through_the_cache(*args, **kwargs):
        raise AssertionError("read the range through the file cache")

    monkeypatch.setattr(host_banks, "_read_range_buffered", through_the_cache)
    path, data = blob
    bank = HostBank((6_000_000,), torch.uint8)
    view = bank.memoryview()
    read_range_into(view, path, file_offset=2239, nbytes=4_000_000, dest_offset=1024, chunk=1 << 20)
    assert bytes(view[1024:1024 + 4_000_000]) == data[2239:2239 + 4_000_000]


def test_read_range_into_rejects_a_short_destination(blob, range_reader):
    path, _data = blob
    bank = HostBank((1024,), torch.uint8)
    with pytest.raises(ValueError, match="destination holds"):
        read_range_into(bank.memoryview(), path, file_offset=0, nbytes=1 << 20)


# ======================================================================================
# iter_expert_tensors_parallel: the whole-shard read the expert banks are built from
# ======================================================================================


@pytest.fixture(scope="module")
def expert_checkpoint(tmp_path_factory) -> tuple[str, dict[str, torch.Tensor]]:
    """Two shards, experts beside dense tensors, sizes that leave every shard's tail off a block."""
    folder = tmp_path_factory.mktemp("experts")
    generator = torch.Generator().manual_seed(3)
    shards = {
        "model-00001-of-00002.safetensors": {
            f"{LM}.layers.0.mlp.experts.{e}.gate_proj.weight": torch.randint(0, 255, (640, 1281), generator=generator, dtype=torch.uint8)
            for e in range(3)
        } | {f"{LM}.layers.0.self_attn.o_proj.weight": torch.randn(64, 32, generator=generator).bfloat16()},
        "model-00002-of-00002.safetensors": {
            f"{LM}.layers.1.mlp.experts.{e}.down_proj.weight_scale": torch.randn(33, 7, generator=generator).to(torch.float8_e4m3fn)
            for e in range(2)
        },
    }
    weight_map = {}
    for shard, tensors in shards.items():
        save_file(tensors, str(folder / shard))
        weight_map.update({name: shard for name in tensors})
    (folder / "model.safetensors.index.json").write_text(json.dumps({"weight_map": weight_map}))
    everything = {name: tensor for tensors in shards.values() for name, tensor in tensors.items()}
    return str(folder), everything


def test_the_parallel_shard_read_yields_every_expert_tensor_exactly(expert_checkpoint, range_reader):
    from freetoken.models.weight import iter_expert_tensors_parallel

    folder, everything = expert_checkpoint
    got = dict(iter_expert_tensors_parallel(folder, lambda name: ".experts." in name, workers=4, chunk=64 << 10))
    expected = {name: tensor for name, tensor in everything.items() if ".experts." in name}
    assert sorted(got) == sorted(expected)
    for name, tensor in expected.items():
        assert got[name].dtype == tensor.dtype and got[name].shape == tensor.shape, name
        assert torch.equal(got[name].view(torch.uint8), tensor.view(torch.uint8)), name


# ======================================================================================
# AOT shape table
# ======================================================================================


def test_aot_entry_carries_the_checkpoint_geometry():
    entry = next(m for m in SUPPORTED_MODELS
                 if m.architecture == "Qwen4ExpForConditionalGeneration")
    assert (entry.hidden_size, entry.moe_intermediate_size, entry.top_k) == (2560, 640, 10)
    assert entry.kv_groups == ((2, 256),)
    rows = expert_bank_row_bytes("nvfp4", entry.hidden_size, entry.moe_intermediate_size)
    assert set(rows) == {"gate_up_packed", "gate_up_scale", "gate_up_global",
                         "down_packed", "down_scale", "down_global"}
    for name, nbytes in rows.items():
        assert nbytes % 16 == 0, name  # fused multi-bank copy only engages on 16B multiples


def test_every_registry_architecture_is_claimed_by_an_aot_entry():
    from freetoken.models.register import _MODEL_REGISTRY

    claimed = {m.architecture for m in SUPPORTED_MODELS}
    claimed |= {a for m in SUPPORTED_MODELS for a in m.arch_aliases}
    assert "Qwen4ExpForConditionalGeneration" in claimed
    assert set(_MODEL_REGISTRY) - claimed == set()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs cuda")
def test_fusion_pad_rides_the_tensor_device():
    """safetensors loads straight to cuda; a cpu-allocated pad row would break torch.cat."""
    reader = _DenseReader(None, get_model_spec("Qwen4ExpForConditionalGeneration").packed_modules_mapping)
    down = torch.randn(320, 64, device="cuda", dtype=torch.bfloat16)
    inject = torch.randn(4, 64, device="cuda", dtype=torch.bfloat16)
    assert reader.add("model.layers.0.attn_hyper_connection.input_mix_weight_down.weight", down) == []
    [(key, fused)] = reader.add("model.layers.0.attn_hyper_connection.block_inject_weight.weight", inject)
    assert key == "model.layers.0.attn_hyper_connection.input_mix_weight_down_block_inject.weight"
    assert fused.device.type == "cuda" and fused.shape[0] == 336
    assert torch.equal(fused[324:], torch.zeros(12, 64, device="cuda", dtype=torch.bfloat16))


# ======================================================================================
# the reader against the model the engine builds, for each released quant layout
# ======================================================================================


@pytest.fixture(scope="module")
def checkpoint_nvfp4(tmp_path_factory) -> tuple[str, dict[str, torch.Tensor]]:
    """bf16 dense tensors under a real ModelOptConfig whose ignore list covers them (RadixArk)."""
    torch.manual_seed(2)
    return _write_checkpoint(tmp_path_factory.mktemp("qwen4_exp_nvfp4_ckpt"), _raw_checkpoint(), RADIXARK_NVFP4)


FP8_MODULES = (
    "model.layers.1.self_attn.qkv_proj", "model.layers.1.self_attn.o_proj",
    "model.layers.0.linear_attn.in_proj_qkvz", "model.layers.0.linear_attn.out_proj",
)


@pytest.mark.parametrize("fixture", ["checkpoint", "checkpoint_nvfp4", "checkpoint_fp8", "checkpoint_fp8_channel"])
def test_emitted_keys_are_the_model_state_dict(fixture, request):
    """The reader fills exactly the buffers the engine builds from the same config, fp8 ones with the stored weight dtype and fp32 scales."""
    folder, _raw = request.getfixturevalue(fixture)
    loaded, state = _load(folder, vision=False), meta_state_dict(folder)
    assert set(loaded) == set(state)
    if fixture in ("checkpoint", "checkpoint_nvfp4"):
        assert loaded["model.layers.0.linear_attn.in_proj.weight"].dtype is torch.bfloat16
        return
    scale = ".weight_scale_inv" if fixture == "checkpoint_fp8" else ".weight_scale"
    for module in FP8_MODULES:
        for kind in (".weight", scale):
            assert loaded[module + kind].shape == state[module + kind].shape, module + kind
        assert loaded[module + ".weight"].dtype is state[module + ".weight"].dtype is torch.float8_e4m3fn
        assert loaded[module + scale].dtype is torch.float32  # the engine casts it to the buffer dtype at load


def test_channel_fp8_scales_fuse_as_fp32_rows(checkpoint_fp8_channel):
    folder, raw = checkpoint_fp8_channel
    loaded = _load(folder)
    gdn, shared = f"{LM}.layers.0.linear_attn", f"{LM}.layers.1.mlp.shared_expert"
    for fused, parts in (
        ("model.layers.0.linear_attn.in_proj_qkvz", [f"{gdn}.in_proj_qkv", f"{gdn}.in_proj_z"]),
        ("model.layers.1.mlp.shared_expert.gate_up_proj", [f"{shared}.gate_proj", f"{shared}.up_proj"]),
    ):
        assert torch.equal(loaded[f"{fused}.weight_scale"], torch.cat([raw[f"{p}.weight_scale"].reshape(-1).float() for p in parts]))
        assert torch.equal(loaded[f"{fused}.weight"].view(torch.uint8), torch.cat([raw[f"{p}.weight"].view(torch.uint8) for p in parts]))


@pytest.mark.parametrize("scale_name", ["weight_scale_inv", "weight_scale"])
def test_mxfp8_scales_load_under_either_modelopt_name(tmp_path, scale_name):
    folder, raw = _write_checkpoint(tmp_path, _raw_checkpoint(mxfp8_scale=scale_name), MXFP8_DENSE_QUANT)
    loaded, state = _load(folder, vision=False), meta_state_dict(folder)
    assert set(loaded) == set(state)
    gdn = f"{LM}.layers.0.linear_attn"
    assert torch.equal(
        loaded["model.layers.0.linear_attn.in_proj_qkvz.weight_scale_inv"],
        torch.cat([raw[f"{gdn}.{p}.{scale_name}"] for p in ("in_proj_qkv", "in_proj_z")]),
    )


def test_expert_spec_reads_the_llm_compressor_names(checkpoint_fp8_channel):
    folder, _raw = checkpoint_fp8_channel
    install_quant_config(folder)
    spec = nvfp4_expert_spec(folder, None)
    base = f"{LM}.layers.1.mlp.experts.2.down_proj"
    kinds = {spec.kind_map[spec.key_pattern.match(f"{base}.{k}")["kind"]] for k in ("weight_packed", "weight_scale", "weight_global_scale")}
    assert kinds == {"weight", "weight_scale", "weight_scale_2"}
    assert spec.global_reciprocal


def _assert_fused_per_kind(loaded, raw, fused: str, parts: list[str]) -> None:
    for kind in (".weight", ".weight_scale_inv"):
        sources = [raw[f"{p}{kind}"].view(torch.uint8) for p in parts]
        merged = loaded[fused + kind]
        assert merged.dtype is raw[f"{parts[0]}{kind}"].dtype
        for source, back in zip(sources, torch.split(merged.view(torch.uint8), [s.shape[0] for s in sources], dim=0)):
            assert torch.equal(source, back)


def test_fp8_projections_fuse_per_kind(loaded_fp8, checkpoint_fp8):
    _folder, raw = checkpoint_fp8
    attn, gdn = f"{LM}.layers.1.self_attn", f"{LM}.layers.0.linear_attn"
    _assert_fused_per_kind(loaded_fp8, raw, "model.layers.1.self_attn.qkv_proj", [f"{attn}.{p}_proj" for p in "qkv"])
    _assert_fused_per_kind(loaded_fp8, raw, "model.layers.0.linear_attn.in_proj_qkvz", [f"{gdn}.in_proj_qkv", f"{gdn}.in_proj_z"])
    assert torch.equal(loaded_fp8["model.layers.0.linear_attn.out_proj.weight_scale_inv"], raw[f"{gdn}.out_proj.weight_scale_inv"])
    assert torch.equal(
        loaded_fp8["model.layers.0.linear_attn.in_proj_ba.weight"],
        torch.cat([raw[f"{gdn}.in_proj_b.weight"], raw[f"{gdn}.in_proj_a.weight"]], dim=0),
    )
    for name in ("model.layers.0.linear_attn.in_proj_ba.weight", "model.layers.1.mlp.shared_expert.gate_up_proj.weight",
                 "model.layers.1.self_attn.indexer.index_qk_proj.weight", "lm_head.weight",
                 "model.hyper_connection_mixer.input_mix_weight_down.weight",
                 "model.layers.0.attn_hyper_connection.input_mix_weight_down_block_inject.weight"):
        assert loaded_fp8[name].dtype is torch.bfloat16


ATTN = f"{LM}.layers.1.self_attn"
REJECTED = [
    pytest.param(None, lambda w: {f"{ATTN}.q_proj.weight": w, f"{ATTN}.q_proj.weight_scale_inv": _fp8_scale(w)},
                 r"q_proj\.weight_scale_inv", id="scale the config does not declare"),
    pytest.param(None, lambda w: {f"{ATTN}.o_proj.weight": w.to(torch.float8_e4m3fn)},
                 r"o_proj\.weight is torch\.float8", id="fp8 weight the config declares bf16"),
    pytest.param(FP8_DENSE_QUANT, lambda w: {f"{ATTN}.{p}_proj.weight": w.clone() for p in "qkv"},
                 r"[qkv]_proj\.weight is torch\.bfloat16", id="bf16 weight the config declares fp8"),
    pytest.param(FP8_DENSE_QUANT, lambda w: {f"{ATTN}.q_proj.weight": w[:-64].to(torch.float8_e4m3fn), f"{ATTN}.q_proj.weight_scale_inv": _fp8_scale(w)},
                 "128x128", id="part that is not a 128-row multiple"),
]


@pytest.mark.parametrize("quantization_config, tensors, match", REJECTED)
def test_checkpoint_disagreeing_with_its_quant_config_is_rejected(tmp_path, quantization_config, tensors, match):
    save_file(tensors(_bf16(2 * QH * AHD, H)), str(tmp_path / "model.safetensors"))
    (tmp_path / "config.json").write_text(json.dumps(_config_json(quantization_config)))
    with pytest.raises(ValueError, match=match):
        _load(str(tmp_path))


# =====================================================================================
# llama.cpp qwen4exp GGUF files: shared-input tensors merged or split, and the nextn MTP
# block in the trunk or in an mtp-*.gguf sidecar. One toy file per layout, tensors in the
# released files' ggml type mix (Q8_0 stands in for the K-quants gguf-py cannot write).
# =====================================================================================

G_F32, G_BF16, G_Q8_0, G_Q5_K = 0, 30, 8, 13  # ggml types
G_E, G_I = 4, 32  # routed experts and expert / shared-expert width: Q8_0 down rows need K % 32 == 0
G_IH = 2  # indexer heads
G_V = 256  # vocab
G_PLE_DIM = 16  # embedding_length_per_layer_input: ple_embed_dim = 16 * (3 - 1) * 2 = 64
G_NEXTN = 2  # the nextn block follows decoder blocks 0 (GDN + PLE) and 1 (QSA)


def _g_kv(value) -> tuple[int, bytes]:
    import struct

    if isinstance(value, str):
        return 8, struct.pack("<Q", len(value)) + value.encode()
    if isinstance(value, float):
        return 6, struct.pack("<f", value)
    if isinstance(value, (list, tuple)):
        # u64 when a value needs it: the PLE hash multipliers are 45-bit
        wide = any(int(v) >= 1 << 32 for v in value)
        fmt, vtype = ("<Q", 10) if wide else ("<I", 4)
        return 9, struct.pack("<IQ", vtype, len(value)) + b"".join(struct.pack(fmt, int(v)) for v in value)
    return 4, struct.pack("<I", int(value))


def _g_write(path, kv: dict, tensors: dict[str, tuple[int, torch.Tensor]]) -> str:
    """A minimal qwen4exp GGUF: header, the given KVs and tensors ``name -> (ggml type, torch-order tensor or packed rows)``."""
    import struct

    from freetoken.third_party.gguf import GGML_QUANT_SIZES, GGMLQuantizationType, quants

    path.parent.mkdir(parents=True, exist_ok=True)
    out = bytearray(b"GGUF" + struct.pack("<IQQ", 3, len(tensors), len(kv) + 1))
    for name, (vtype, payload) in [("general.architecture", _g_kv("qwen4exp")), *((f"qwen4exp.{k}", _g_kv(v)) for k, v in kv.items())]:
        out += struct.pack("<Q", len(name)) + name.encode() + struct.pack("<I", vtype) + payload
    data, infos = bytearray(), []
    for name, (ggml_type, t) in tensors.items():
        if t.dtype is torch.uint8:  # already packed rows: ne comes from the row count and the type's block geometry
            block, size = GGML_QUANT_SIZES[GGMLQuantizationType(ggml_type)]
            ne, raw = (t.shape[1] // size * block, t.shape[0]), t.numpy().tobytes()
        elif ggml_type == G_F32:
            ne, raw = tuple(reversed(t.shape)), t.float().numpy().tobytes()
        elif ggml_type == G_BF16:
            ne, raw = tuple(reversed(t.shape)), t.to(torch.bfloat16).view(torch.uint16).numpy().tobytes()
        else:
            ne, raw = tuple(reversed(t.shape)), quants.quantize(t.float().numpy(), GGMLQuantizationType(ggml_type)).tobytes()
        infos.append((name, ggml_type, ne, len(data)))
        data += raw + b"\0" * (-len(raw) % 32)
    for name, ggml_type, ne, offset in infos:
        out += struct.pack("<Q", len(name)) + name.encode() + struct.pack("<I", len(ne))
        out += b"".join(struct.pack("<Q", d) for d in ne) + struct.pack("<IQ", ggml_type, offset)
    out += b"\0" * (-len(out) % 32)
    path.write_bytes(bytes(out + data))
    return str(path)


def _g_stored(t: torch.Tensor, ggml_type: int) -> torch.Tensor:
    """``t`` as the file stores it: packed ggml rows for a quantized type, else bf16 rows."""
    from freetoken.third_party.gguf import GGMLQuantizationType, quants

    if ggml_type in (G_F32, G_BF16):
        return t.to(torch.bfloat16)
    return torch.from_numpy(quants.quantize(t.float().numpy(), GGMLQuantizationType(ggml_type)))


def _g_metadata(nextn: bool, ple: bool = True) -> dict:
    kv = {
        "block_count": G_NEXTN + nextn, "context_length": 4096, "embedding_length": H,
        "attention.head_count": QH, "attention.head_count_kv": KVH, "attention.key_length": AHD, "attention.value_length": AHD,
        "rope.dimension_sections": [2, 3, 3, 0], "rope.freq_base": 10000000.0, "attention.layer_norm_rms_epsilon": 1e-6,
        "expert_count": G_E, "expert_used_count": 2, "expert_feed_forward_length": G_I, "expert_shared_feed_forward_length": G_I,
        "ssm.conv_kernel": 4, "ssm.state_size": HD, "ssm.group_count": KH, "ssm.time_step_rank": VH, "ssm.inner_size": VH * HD,
        "full_attention_interval": 2, "rope.dimension_count": AHD // 4,
        "hyper_connection.count": HC, "hyper_connection.low_rank": LR,
        "attention.indexer.head_count": G_IH, "attention.indexer.key_length": IHD, "attention.indexer.top_k": 16,
        "attention.compress_ratios": [0, 4] + [4] * nextn,
    }
    if nextn:
        kv["nextn_predict_layers"] = 1
    if ple:  # an MTP-only file carries no PLE keys
        kv.update({
            "ple.layers": [0], "ple.ngram_size": 3, "ple.heads_per_ngram": 2, "ple.conv_kernel": 4, "ple.eos_token_id": 7,
            "embedding_length_per_layer_input": G_PLE_DIM, "ple.layer_multipliers": [23703573157769, 5, 7],
            "ple.head_vocab_sizes": [11, 13, 17, 19], "ple.head_offsets": [0, 11, 24, 41],
        })
    return kv


def _g_type(leaf: str, mix: str) -> int:
    """The ggml type of a tensor leaf: ``ggml-org`` (Q4_K_M and mtp-Q8_0: hc and beta|alpha bf16), ``unsloth`` (UD-Q4_K_XL: those quantized too) or ``bf16`` (mtp-BF16)."""
    if leaf.endswith(("norm", "ffn_gate_inp", "ffn_gate_inp_shexp", "ssm_a", "ssm_dt.bias", "ssm_conv1d")) or leaf.startswith("ple_norm_"):
        return G_F32
    if mix == "bf16" or leaf in ("token_embd", "output", "ple_conv1d") or leaf.startswith("indexer."):
        return G_BF16
    if leaf.startswith(("hc_", "output_hc_", "nextn.hc_head_", "ssm_beta", "ssm_alpha")):
        return G_Q8_0 if mix == "unsloth" else G_BF16
    return G_Q8_0


def _g_block(blk: int, gdn: bool, ple: bool) -> dict[str, torch.Tensor]:
    """One decoder block's GGUF tensors in torch order, the shared-input pairs split; norms already stored as ``w + 1``."""
    t = {
        "hc_attn_down": _bf16(LR, HCH), "hc_attn_inject": _bf16(HC, HCH), "hc_attn_up": _bf16(HCH, LR), "hc_attn_norm": _bf16(HCH) + 1,
        "hc_ffn_down": _bf16(LR, HCH), "hc_ffn_inject": _bf16(HC, HCH), "hc_ffn_up": _bf16(HCH, LR), "hc_ffn_norm": _bf16(HCH) + 1,
        "ffn_gate_inp": _bf16(G_E, H), "ffn_gate_inp_shexp": _bf16(H),
        "ffn_gate_shexp": _bf16(G_I, H), "ffn_up_shexp": _bf16(G_I, H), "ffn_down_shexp": _bf16(H, G_I),
        "ffn_gate_exps": _bf16(G_E, G_I, H), "ffn_up_exps": _bf16(G_E, G_I, H), "ffn_down_exps": _bf16(G_E, H, G_I),
    }
    if gdn:
        t.update({
            "attn_qkv": _bf16(2 * KH * HD + VH * HD, H), "attn_gate": _bf16(VH * HD, H),
            "ssm_beta": _bf16(VH, H), "ssm_alpha": _bf16(VH, H), "ssm_conv1d": _bf16(2 * KH * HD + VH * HD, 4),
            "ssm_a": -torch.rand(VH) - 0.5, "ssm_dt.bias": _bf16(VH), "ssm_norm": _bf16(HD), "ssm_out": _bf16(H, VH * HD),
        })
    else:
        t.update({
            "attn_q": _bf16(2 * QH * AHD, H), "attn_k": _bf16(KVH * AHD, H), "attn_v": _bf16(KVH * AHD, H),
            "attn_output": _bf16(H, QH * AHD), "attn_q_norm": _bf16(AHD) + 1, "attn_k_norm": _bf16(AHD) + 1,
            "indexer.q_proj": _bf16(G_IH * IHD, H), "indexer.k_proj": _bf16(IHD, H),
            "indexer.q_norm": _bf16(IHD) + 1, "indexer.k_norm": _bf16(IHD) + 1,
        })
    if ple:
        width = G_PLE_DIM * 2 * 2
        t.update({
            "ple_key": _bf16(HCH, width), "ple_value": _bf16(H, width), "ple_conv1d": _bf16(HCH, 4),
            "ple_norm_key": _bf16(HCH) + 1, "ple_norm_query": _bf16(HCH) + 1, "ple_norm_conv": _bf16(HCH) + 1,
        })
    return {f"blk.{blk}.{leaf}": v for leaf, v in t.items()}


def _g_trunk(seed: int) -> dict[str, torch.Tensor]:
    torch.manual_seed(seed)
    return {
        "token_embd": _bf16(G_V, H), "output": _bf16(G_V, H),
        "output_hc_down": _bf16(LR, HCH), "output_hc_up": _bf16(HCH, LR), "output_hc_norm": _bf16(HCH) + 1,
        **_g_block(0, gdn=True, ple=True), **_g_block(1, gdn=False, ple=False),
    }


# llama.cpp _SHARED_INPUT_MERGES, rows [first | second]
_G_MERGES = {"hc_attn_down_inject": ("hc_attn_down", "hc_attn_inject"), "hc_ffn_down_inject": ("hc_ffn_down", "hc_ffn_inject"),
             "attn_qkv_gate": ("attn_qkv", "attn_gate"), "ssm_beta_alpha": ("ssm_beta", "ssm_alpha")}


def _g_layout(tensors: dict[str, torch.Tensor], merged: bool, mix: str) -> dict[str, tuple[int, torch.Tensor]]:
    """The GGUF tensor table: types by ``mix``, every shared-input pair concatenated into its merged tensor when ``merged``."""
    tensors = dict(tensors)
    if merged:
        for name in [n for n in tensors if n.startswith("blk.")]:
            blk, _, leaf = name.partition(".")[2].partition(".")
            for into, (first, second) in _G_MERGES.items():
                if leaf == first:
                    tensors[f"blk.{blk}.{into}"] = torch.cat([tensors.pop(name), tensors.pop(f"blk.{blk}.{second}")])
    out = {}
    for name, t in tensors.items():
        leaf = name.split(".", 2)[2] if name.startswith("blk.") else name
        out[f"{name}.weight" if leaf not in ("ssm_a", "ssm_dt.bias") else name] = (_g_type(leaf, mix), t)
    return out


def _g_mtp_hf(seed: int) -> dict[str, torch.Tensor]:
    """The checkpoint's mtp.* tensors (HF names and orientation), the source both llama.cpp MTP layouts are written from."""
    torch.manual_seed(seed)
    hf = {
        "mtp.fc_embedding.weight": _bf16(H, H), "mtp.fc_hidden.weight": _bf16(H, H),
        "mtp.pre_fc_norm_embedding.weight": _bf16(H), "mtp.pre_fc_norm_hidden.weight": _bf16(HCH),
        **_hc_weights("mtp.hyper_connection_mixer", inject=False),
        **_hc_weights("mtp.layers.0.attn_hyper_connection", inject=True),
        **_hc_weights("mtp.layers.0.mlp_hyper_connection", inject=True),
    }
    sa, mlp = "mtp.layers.0.self_attn", "mtp.layers.0.mlp"
    hf.update({
        f"{sa}.q_proj.weight": _bf16(2 * QH * AHD, H), f"{sa}.k_proj.weight": _bf16(KVH * AHD, H),
        f"{sa}.v_proj.weight": _bf16(KVH * AHD, H), f"{sa}.o_proj.weight": _bf16(H, QH * AHD),
        f"{sa}.q_norm.weight": _bf16(AHD), f"{sa}.k_norm.weight": _bf16(AHD),
        f"{sa}.indexer.index_qk_proj.weight": _bf16((G_IH + 1) * IHD, H),
        f"{sa}.indexer.q_layernorm.weight": _bf16(IHD), f"{sa}.indexer.k_layernorm.weight": _bf16(IHD),
        f"{mlp}.gate.weight": _bf16(G_E, H), f"{mlp}.shared_expert_gate.weight": _bf16(1, H),
        f"{mlp}.shared_expert.gate_proj.weight": _bf16(G_I, H), f"{mlp}.shared_expert.up_proj.weight": _bf16(G_I, H),
        f"{mlp}.shared_expert.down_proj.weight": _bf16(H, G_I),
        f"{mlp}.experts.gate_up_proj": _bf16(G_E, 2 * G_I, H), f"{mlp}.experts.down_proj": _bf16(G_E, H, G_I),
    })
    return hf


def _g_nextn(hf: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """llama.cpp's conversion of the mtp.* tensors (conversion/qwen4exp.py, _QwenMtpMixin): block G_NEXTN, eh_proj = [fc_embedding | fc_hidden] by input columns, norms + 1, the indexer projection split."""
    sa, mlp, n_q = "mtp.layers.0.self_attn", "mtp.layers.0.mlp", G_IH * IHD
    t = {
        "nextn.eh_proj": torch.cat([hf["mtp.fc_embedding.weight"], hf["mtp.fc_hidden.weight"]], dim=1),
        "nextn.enorm": hf["mtp.pre_fc_norm_embedding.weight"].float() + 1, "nextn.hnorm": hf["mtp.pre_fc_norm_hidden.weight"].float() + 1,
        "nextn.hc_head_down": hf["mtp.hyper_connection_mixer.input_mix_weight_down.weight"],
        "nextn.hc_head_up": hf["mtp.hyper_connection_mixer.input_mix_weight_up.weight"],
        "nextn.hc_head_norm": hf["mtp.hyper_connection_mixer.hc_norm.weight"].float() + 1,
        "attn_q": hf[f"{sa}.q_proj.weight"], "attn_k": hf[f"{sa}.k_proj.weight"], "attn_v": hf[f"{sa}.v_proj.weight"],
        "attn_output": hf[f"{sa}.o_proj.weight"],
        "attn_q_norm": hf[f"{sa}.q_norm.weight"].float() + 1, "attn_k_norm": hf[f"{sa}.k_norm.weight"].float() + 1,
        "indexer.q_proj": hf[f"{sa}.indexer.index_qk_proj.weight"][:n_q], "indexer.k_proj": hf[f"{sa}.indexer.index_qk_proj.weight"][n_q:],
        "indexer.q_norm": hf[f"{sa}.indexer.q_layernorm.weight"].float() + 1, "indexer.k_norm": hf[f"{sa}.indexer.k_layernorm.weight"].float() + 1,
        "ffn_gate_inp": hf[f"{mlp}.gate.weight"], "ffn_gate_inp_shexp": hf[f"{mlp}.shared_expert_gate.weight"].reshape(-1),
        "ffn_gate_shexp": hf[f"{mlp}.shared_expert.gate_proj.weight"], "ffn_up_shexp": hf[f"{mlp}.shared_expert.up_proj.weight"],
        "ffn_down_shexp": hf[f"{mlp}.shared_expert.down_proj.weight"],
        "ffn_gate_exps": hf[f"{mlp}.experts.gate_up_proj"][:, :G_I], "ffn_up_exps": hf[f"{mlp}.experts.gate_up_proj"][:, G_I:],
        "ffn_down_exps": hf[f"{mlp}.experts.down_proj"],
    }
    for hc, short in (("attn_hyper_connection", "hc_attn"), ("mlp_hyper_connection", "hc_ffn")):
        p = f"mtp.layers.0.{hc}"
        t[f"{short}_down"] = hf[f"{p}.input_mix_weight_down.weight"]
        t[f"{short}_inject"] = hf[f"{p}.block_inject_weight.weight"]
        t[f"{short}_up"] = hf[f"{p}.input_mix_weight_up.weight"]
        t[f"{short}_norm"] = hf[f"{p}.hc_norm.weight"].float() + 1
    return {f"blk.{G_NEXTN}.{leaf}": v for leaf, v in t.items()}


def _g_iter(path: str) -> dict[str, torch.Tensor]:
    from freetoken.models.qwen4_exp.gguf import iter_gguf_weights

    return {n: t.clone() for n, t in iter_gguf_weights(path, torch.device("cpu"), include_moe_experts=True, include_non_moe=True, include_vision=False)}


@pytest.mark.parametrize("mix", ["ggml-org", "unsloth", "bf16"])
def test_merged_shared_input_tensors_load_like_split_ones(tmp_path, mix):
    """hc down|inject, GDN qkv|gate and beta|alpha written as one tensor each (llama.cpp since 2026-10-25) fill the same state dict as
    the split tensors of an older file, and exactly the buffers the engine builds; the quant lookup names the merged tensor.
    Red without the merged names in parse_gguf_config's layer guard, the hc / GDN readers or to_gguf."""
    trunk = _g_trunk(seed=11)
    split = _g_write(tmp_path / "split" / "m.gguf", _g_metadata(nextn=False), _g_layout(trunk, merged=False, mix=mix))
    merged = _g_write(tmp_path / "merged" / "m.gguf", _g_metadata(nextn=False), _g_layout(trunk, merged=True, mix=mix))
    from freetoken.models.gguf.reader import gguf_tensor_index

    assert "blk.0.attn_qkv_gate.weight" in gguf_tensor_index(merged) and "blk.0.attn_qkv.weight" in gguf_tensor_index(split)
    got = {path: _g_iter(path) for path in (split, merged)}
    assert set(got[split]) == set(got[merged])
    for name, tensor in got[split].items():
        assert got[merged][name].dtype is tensor.dtype and torch.equal(got[merged][name], tensor), name
    gdn = "model.layers.0.linear_attn"
    if mix == "bf16":
        assert got[merged][f"{gdn}.in_proj.weight"].dtype is torch.bfloat16
    else:
        assert got[merged][f"{gdn}.in_proj_qkvz.weight"].dtype is torch.uint8
    for path in (split, merged):
        state = meta_state_dict(path)
        assert set(got[path]) == set(state), path
        for name, tensor in got[path].items():
            assert tensor.shape == state[name].shape, (path, name)
            if tensor.dtype is torch.uint8:
                assert state[name].dtype is torch.uint8, (path, name)


def _g_draft(target: str, draft: str):
    """The MTP draft the proposer builds for ``target`` from ``draft`` (the target's own file or a sidecar)."""
    from freetoken.layers import rotary
    from freetoken.models.qwen4_exp.gguf import parse_gguf_config
    from freetoken.models.qwen4_exp.mtp import Qwen4ExpMTPDraft
    from freetoken.spec.mtp.proposer import with_resident_moe
    from freetoken.utils import cached_load_hf_config

    Qwen4ExpMTPDraft.check_source(draft, target)
    config = parse_gguf_config(cached_load_hf_config(target))
    saved = rotary._ROPE_DEVICE
    rotary.set_rope_device(torch.device("cpu"))
    rotary.get_rope.cache_clear()
    try:
        return Qwen4ExpMTPDraft.load(with_resident_moe(config), SimpleNamespace(model=SimpleNamespace(embed_tokens=None)),
                                     draft, torch.device("cpu"), torch.bfloat16)
    finally:
        rotary.set_rope_device(saved)
        rotary.get_rope.cache_clear()


# the three released llama.cpp MTP layouts: unsloth's block inside UD-Q4_K_XL, ggml-org's mtp-Q8_0.gguf and mtp-BF16.gguf
MTP_SOURCES = [("in-file", "unsloth"), ("sidecar", "ggml-org"), ("sidecar", "bf16")]


@pytest.mark.parametrize("source, mix", MTP_SOURCES, ids=[f"{s}-{m}" for s, m in MTP_SOURCES])
def test_nextn_draft_holds_the_checkpoints_mtp_tensors(tmp_path, source, mix):
    """The draft read from a llama.cpp nextn block equals the HF mtp.* tensors the file was written from: eh_proj split back into
    fc_embedding and fc_hidden by input columns (packed rows included), norms back from w + 1, hc down|inject merged, the experts
    as one resident bank. Red without the nextn reader: the old loader takes any GGUF draft for a Strata pack (mtp.* names)."""
    from freetoken.layers.quantization.ggml_types import row_bytes

    hf = _g_mtp_hf(seed=13)
    nextn = _g_nextn(hf)
    trunk_tensors = _g_trunk(seed=12)
    if source == "in-file":
        target = draft = _g_write(tmp_path / "t" / "m.gguf", _g_metadata(nextn=True), _g_layout({**trunk_tensors, **nextn}, merged=True, mix=mix))
    else:
        target = _g_write(tmp_path / "t" / "m.gguf", _g_metadata(nextn=False), _g_layout(trunk_tensors, merged=True, mix="ggml-org"))
        side = {"token_embd": trunk_tensors["token_embd"], "output": trunk_tensors["output"], **nextn}
        draft = _g_write(tmp_path / "mtp" / "mtp-m.gguf", _g_metadata(nextn=True, ple=False), _g_layout(side, merged=True, mix=mix))
    model = _g_draft(target, draft)
    state = model.state_dict()

    def stored(name: str, t: torch.Tensor, leaf: str) -> None:
        ggml_type = _g_type(leaf, mix)
        want = _g_stored(t, ggml_type)
        assert torch.equal(state[name][: want.shape[0]], want), name

    q8 = _g_type("nextn.eh_proj", mix) == G_Q8_0
    for name in ("fc_embedding", "fc_hidden"):
        stored(f"{name}.weight", hf[f"mtp.{name}.weight"], "nextn.eh_proj")
        assert state[f"{name}.weight"].shape[1] == (row_bytes(G_Q8_0, H) if q8 else H)
    for name in ("pre_fc_norm_embedding", "pre_fc_norm_hidden", "hyper_connection_mixer.hc_norm", "layers.0.self_attn.q_norm",
                 "layers.0.self_attn.indexer.k_layernorm", "layers.0.attn_hyper_connection.hc_norm"):
        torch.testing.assert_close(state[f"{name}.weight"].float(), hf[f"mtp.{name}.weight"].float())
    sa, mlp = "layers.0.self_attn", "layers.0.mlp"
    stored(f"{sa}.qkv_proj.weight", torch.cat([hf[f"mtp.{sa}.{p}_proj.weight"] for p in "qkv"]), "attn_q")
    stored(f"{sa}.indexer.index_qk_proj.weight", hf[f"mtp.{sa}.indexer.index_qk_proj.weight"], "indexer.q_proj")
    stored(f"{mlp}.shared_expert.gate_up_proj.weight",
           torch.cat([hf[f"mtp.{mlp}.shared_expert.{p}_proj.weight"] for p in ("gate", "up")]), "ffn_gate_shexp")
    for hc in ("attn_hyper_connection", "mlp_hyper_connection"):
        p = f"layers.0.{hc}"
        down_inject = torch.cat([hf[f"mtp.{p}.input_mix_weight_down.weight"], hf[f"mtp.{p}.block_inject_weight.weight"]])
        stored(f"{p}.input_mix_weight_down_block_inject.weight", down_inject, "hc_attn_down_inject")
        stored(f"{p}.input_mix_weight_up.weight", hf[f"mtp.{p}.input_mix_weight_up.weight"], "hc_attn_up")
    for proj in ("down", "up"):
        stored(f"hyper_connection_mixer.input_mix_weight_{proj}.weight",
               hf[f"mtp.hyper_connection_mixer.input_mix_weight_{proj}.weight"], f"nextn.hc_head_{proj}")
    assert torch.equal(state[f"{mlp}.gate.weight"].float(), hf[f"mtp.{mlp}.gate.weight"].float())
    banks = model.layers.op_list[0].mlp.experts._expert_banks
    gate_up, down = hf[f"mtp.{mlp}.experts.gate_up_proj"], hf[f"mtp.{mlp}.experts.down_proj"]
    for e in range(G_E):
        assert torch.equal(banks["gate_up"][e].reshape(2 * G_I, -1), _g_stored(gate_up[e], _g_type("ffn_gate_exps", mix))), e
        assert torch.equal(banks["down"][e].reshape(H, -1), _g_stored(down[e], _g_type("ffn_down_exps", mix))), e


def test_nextn_draft_source_is_the_trunk_block_or_a_sidecar_of_the_same_model(tmp_path):
    """A trunk without a nextn block names the sidecar to pass; another trunk is not a sidecar."""
    from freetoken.models.qwen4_exp.mtp import Qwen4ExpMTPDraft

    trunk = _g_trunk(seed=14)
    bare = _g_write(tmp_path / "a" / "m.gguf", _g_metadata(nextn=False), _g_layout(trunk, merged=True, mix="ggml-org"))
    with_mtp = _g_write(tmp_path / "b" / "m.gguf", _g_metadata(nextn=True),
                        _g_layout({**trunk, **_g_nextn(_g_mtp_hf(seed=15))}, merged=True, mix="ggml-org"))
    with pytest.raises(ValueError, match=r"no MTP \(nextn\) block.*mtp-\*\.gguf"):
        Qwen4ExpMTPDraft.check_source(bare, bare)
    with pytest.raises(ValueError, match="sidecar"):
        Qwen4ExpMTPDraft.check_source(with_mtp, bare)


def test_eh_proj_column_split_keeps_whole_k_quant_blocks(tmp_path):
    """unsloth ships eh_proj as Q5_K (256-value blocks): each half of a packed row dequantizes to the same half of the whole row."""
    import numpy as np

    from freetoken.models.gguf.reader import gguf_tensor_index
    from freetoken.models.gguf.tensors import matrix_columns
    from freetoken.third_party.gguf import GGMLQuantizationType, quants

    torch.manual_seed(16)
    rows, cols, block_bytes = 3, 4096, 176
    packed = torch.randint(0, 256, (rows, cols // 256, block_bytes), dtype=torch.uint8)
    # finite block scales (d, dmin: the first two f16 of a Q5_K block)
    packed[:, :, :4] = torch.tensor([0.01, 0.002], dtype=torch.float16).view(torch.uint8)
    path = _g_write(tmp_path / "eh.gguf", {}, {"blk.0.nextn.eh_proj.weight": (G_Q5_K, packed.reshape(rows, -1))})
    info = gguf_tensor_index(path)["blk.0.nextn.eh_proj.weight"]
    whole = quants.dequantize(np.array(info.data()), GGMLQuantizationType.Q5_K).reshape(rows, cols)
    for start, stop in ((0, cols // 2), (cols // 2, cols)):
        half = matrix_columns(info, start, stop)
        assert half.shape == (rows, (stop - start) // 256 * block_bytes)
        assert np.array_equal(quants.dequantize(half.numpy(), GGMLQuantizationType.Q5_K).reshape(rows, -1), whole[:, start:stop])
    with pytest.raises(ValueError, match="multiple of 256"):
        matrix_columns(info, 0, 100)


# words that are one vocabulary token (where ignore_merges shows), CJK, decomposed accents, digit runs, whitespace runs
QWEN4_TOKENIZER_TEXTS = [
    "HelloWorld camelCase XMLHTTPRequest don't we're I'LL internationalization",
    "1234567890 3.1415926535 -42 1e-10 2026-12-03",
    "漢字かなカナ 中文测试 한국어 café é ño Å 👩‍💻",
    "def f(x):\n\treturn {'value': x + 1}\n\n\n# EOF   \r\n  \t\t end",
    "<|im_start|>user\nHi<|im_end|>\n<|im_start|>assistant\n<think>\nok\n</think>\n\n42<|im_end|>",
]


@pytest.mark.needs_weights
def test_gguf_tokenizer_matches_the_compat_tokenizer_json():
    """``tokenizer.ggml.pre = qwen4``: the GGUF tokenizer gives the ids of the checkpoint's tokenizer-compat/tokenizer.json (no
    normalizer, the Qwen3.5 split, ignore_merges); llama.cpp converts from that file."""
    import os

    from tokenizers import Tokenizer

    from freetoken.models.gguf.tokenizer import load_gguf_tokenizer

    gguf, model = os.environ.get("FREETOKEN_QWEN4_GGUF"), os.environ.get("FREETOKEN_QWEN4_MODEL")
    if not gguf or not model:
        pytest.skip("set FREETOKEN_QWEN4_GGUF and FREETOKEN_QWEN4_MODEL")
    want, got = Tokenizer.from_file(os.path.join(model, "tokenizer-compat", "tokenizer.json")), load_gguf_tokenizer(gguf)
    for text in QWEN4_TOKENIZER_TEXTS:
        assert got.encode(text, add_special_tokens=False) == want.encode(text, add_special_tokens=False).ids, text
