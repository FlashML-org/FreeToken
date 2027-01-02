"""``ExpertExtents``: row addressing over a per-layer FTW, checked against the bytes the writer
was given (CPU only)."""

from __future__ import annotations

import pytest
import torch

from freetoken.checkpoint.ftw import ALIGN, ExpertExtents, FTWWriter, layer_bank_entry_name

L, E = 2, 4


def _write(out_dir, *, flat=False, seed=0):
    """Two roles: a page-multiple direct role and a sub-page one; random bytes; returns the tensors."""
    gen = torch.Generator().manual_seed(seed)
    packed = torch.randint(0, 256, (L, E, 2 * ALIGN), dtype=torch.uint8, generator=gen)
    scale = torch.randint(0, 256, (L, E, 96), dtype=torch.uint8, generator=gen)
    w = FTWWriter(str(out_dir), shard_limit=8 * ALIGN * E)  # small shards: layers roll across files
    w.add_tensor("model.norm", torch.zeros(8, dtype=torch.bfloat16))
    if flat:
        w.add_tensor("gate_up_packed", packed.reshape(L * E, -1), kind="experts_bank")
    else:
        for layer in range(L):
            w.add_tensor(layer_bank_entry_name("gate_up_packed", layer), packed[layer], kind="experts_bank")
            w.add_tensor(layer_bank_entry_name("gate_up_scale", layer), scale[layer], kind="experts_bank")
    w.add_tensor("gate_up_alpha", torch.ones(L * E, dtype=torch.float16), kind="experts_bank")
    w.finalize({"quant_format": "ds_fp4", "expert_bank_num_layers": L})
    return packed, scale


def _bytes_at(extents, file_index, off, length):
    with open(extents.paths[file_index], "rb") as f:
        f.seek(off)
        return f.read(length)


def test_rows_resolve_to_the_written_bytes(tmp_path):
    packed, scale = _write(tmp_path)
    ex = ExpertExtents(str(tmp_path), num_layers=L)
    assert ex.roles == ("gate_up", "gate_up_scale") and ex.num_experts == E
    assert ex.bytes_per_expert == 2 * ALIGN + 96 and ex.quant_format == "ds_fp4"
    assert ex.extent("gate_up", 0).direct and not ex.extent("gate_up_scale", 1).direct
    for layer in range(L):
        for expert in range(E):
            for role, src in (("gate_up", packed), ("gate_up_scale", scale)):
                file, off, length = ex.extent(role, layer).row(expert)
                assert _bytes_at(ex, file, off, length) == src[layer, expert].numpy().tobytes()
    # entry starts are page aligned, direct rows too
    assert all(x.file_off % ALIGN == 0 for x in ex.extents.values())


def test_request_rows_carry_the_mode(tmp_path):
    _write(tmp_path)
    ex = ExpertExtents(str(tmp_path), num_layers=L)
    file, off, length, dst, mode = ex.request("gate_up", 1, 2, 4096)
    assert (length, dst, mode) == (2 * ALIGN, 4096, ExpertExtents.REQUEST_DIRECT)
    assert off == ex.extent("gate_up", 1).file_off + 2 * 2 * ALIGN
    assert ex.request("gate_up_scale", 0, 3, 0)[4] == ExpertExtents.REQUEST_BOUNCE
    with pytest.raises(IndexError):
        ex.extent("gate_up", 0).row(E)


def test_flat_layout_is_rejected_with_a_reconvert_hint(tmp_path):
    _write(tmp_path, flat=True)
    with pytest.raises(ValueError, match="reconvert"):
        ExpertExtents(str(tmp_path), num_layers=L)


def test_layer_count_mismatch_is_rejected(tmp_path):
    _write(tmp_path)
    with pytest.raises(ValueError, match="expected range"):
        ExpertExtents(str(tmp_path), num_layers=L + 1)


def _write_rows(out_dir, rows_by_layer):
    """One ``down`` bank whose layer ``i`` rows have shape ``rows_by_layer[i]`` (uint8 zeros)."""
    w = FTWWriter(str(out_dir))
    for layer, row_shape in enumerate(rows_by_layer):
        w.add_tensor(layer_bank_entry_name("down", layer), torch.zeros((E, *row_shape), dtype=torch.uint8), kind="experts_bank")
    w.finalize({"quant_format": "bf16", "expert_bank_num_layers": len(rows_by_layer)})


def test_rows_too_large_to_bounce_are_rejected(tmp_path):
    # like gpt-oss mxfp4 rows (1440 x 2880 bytes): not a page multiple and over the bounce span
    _write_rows(tmp_path, [(32 * ALIGN + 96,)] * L)
    with pytest.raises(ValueError, match="cannot read them"):
        ExpertExtents(str(tmp_path), num_layers=L)


def test_layer_row_geometry_mismatch_is_rejected(tmp_path):
    _write_rows(tmp_path, [(2 * ALIGN,), (3 * ALIGN,)])
    with pytest.raises(ValueError, match="layer 1 rows"):
        ExpertExtents(str(tmp_path), num_layers=L)
