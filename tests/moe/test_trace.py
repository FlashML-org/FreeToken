"""Routing trace recorder: files appear only while ENABLE exists, with the documented layout,
are reopened when recording switches or the directory is deleted under it, and are written by
the primary tensor-parallel rank outside any graph capture. Also the MoE layer handing it router
logits, and benchmarks/expert_forecaster/traces.py reading the files back."""

from __future__ import annotations

import os
import shutil
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from freetoken.distributed import DistributedInfo
from freetoken.moe.trace import RoutingTraceRecorder


def _call(rec, L, n=5, k=4, H=8, mode="prefill", logits=None):
    ids = torch.randint(0, 64, (n, k), dtype=torch.int32)
    for l in range(L):
        rec.record(mode, l, L, torch.arange(n, dtype=torch.int32), torch.randn(n, H), torch.rand(n, k), ids,
                   router_logits=None if logits is None else logits[l])
    return ids


def _enable(root):
    open(os.path.join(root, "ENABLE"), "w").close()


def test_recorder_writes_the_documented_files_only_while_enabled(tmp_path):
    rec = RoutingTraceRecorder(str(tmp_path))
    L, n, k, H = 2, 5, 4, 8
    ids = torch.randint(0, 64, (n, k), dtype=torch.int32)
    hid = torch.randn(n, H)
    w = torch.rand(n, k)
    tok = torch.arange(n, dtype=torch.int32)
    for l in range(L):  # disabled: nothing written
        rec.record("prefill", l, L, tok, hid, w, ids)
    assert not list(tmp_path.glob("*.bin"))
    open(os.path.join(tmp_path, "ENABLE"), "w").close()
    for l in range(L):
        rec.record("prefill", l, L, tok, hid, w, ids)
    rec.record("decode", 0, L, tok, hid, w, ids)  # decode needs FREETOKEN_TRACE_DECODE=1
    assert np.fromfile(tmp_path / "prefill_len.bin", dtype=np.int32).tolist() == [n]
    assert np.fromfile(tmp_path / "prefill_tok.bin", dtype=np.int32).tolist() == list(range(n))
    got = np.fromfile(tmp_path / "prefill_ids_L01.bin", dtype=np.int16).reshape(n, k)
    assert (got == ids.numpy()).all()
    assert np.fromfile(tmp_path / "prefill_h_L00.bin", dtype=np.float16).reshape(n, H).shape == (n, H)
    assert not (tmp_path / "decode_len.bin").exists()


def test_a_directory_deleted_while_recording_is_written_afresh(tmp_path):
    root = tmp_path / "trace"
    root.mkdir()
    rec = RoutingTraceRecorder(str(root))
    _enable(root)
    _call(rec, 2)
    # capture.py removes ENABLE at the end and makes it again for the next run; if the directory
    # is deleted in between with no call to see ENABLE gone, the cached handles are unlinked
    shutil.rmtree(root)
    root.mkdir()
    _enable(root)
    ids = _call(rec, 2, n=3)
    assert np.fromfile(root / "prefill_len.bin", dtype=np.int32).tolist() == [3]
    assert (np.fromfile(root / "prefill_ids_L01.bin", dtype=np.int16).reshape(3, 4) == ids.numpy()).all()


def test_turning_enable_off_closes_the_files_so_a_moved_run_is_not_appended_to(tmp_path):
    rec = RoutingTraceRecorder(str(tmp_path))
    _enable(tmp_path)
    _call(rec, 2)
    os.remove(tmp_path / "ENABLE")
    _call(rec, 2)
    assert not rec.files
    done = tmp_path / "done"
    done.mkdir()
    for p in tmp_path.glob("*.bin"):
        p.rename(done / p.name)  # still linked, so only the switch can close the handles
    _enable(tmp_path)
    _call(rec, 2, n=7)
    assert np.fromfile(tmp_path / "prefill_len.bin", dtype=np.int32).tolist() == [7]
    assert np.fromfile(done / "prefill_len.bin", dtype=np.int32).tolist() == [5]


@pytest.mark.parametrize("spec,written", [("1", [0, 1, 2]), ("0", []), ("0,2", [0, 2]), ("1,", [1])])
def test_trace_hidden_picks_the_layers_whose_router_inputs_are_written(tmp_path, monkeypatch, spec, written):
    monkeypatch.setenv("FREETOKEN_TRACE_HIDDEN", spec)
    rec = RoutingTraceRecorder(str(tmp_path))
    _enable(tmp_path)
    _call(rec, 3)
    assert sorted(int(p.name[-6:-4]) for p in tmp_path.glob("prefill_h_L*.bin")) == written
    assert len(list(tmp_path.glob("prefill_ids_L*.bin"))) == 3


def test_an_unreadable_trace_hidden_names_the_variable(tmp_path, monkeypatch):
    monkeypatch.setenv("FREETOKEN_TRACE_HIDDEN", "false")
    with pytest.raises(ValueError, match="FREETOKEN_TRACE_HIDDEN='false'"):
        RoutingTraceRecorder(str(tmp_path))


def test_trace_logits_writes_the_router_logits_when_the_layer_has_them(tmp_path, monkeypatch):
    L, n, E = 2, 5, 16
    logits = torch.randn(L, n, E)
    monkeypatch.delenv("FREETOKEN_TRACE_LOGITS", raising=False)
    off = tmp_path / "off"
    off.mkdir()
    rec = RoutingTraceRecorder(str(off))
    _enable(off)
    _call(rec, L, n=n, logits=logits)
    assert not list(off.glob("*logits*"))
    monkeypatch.setenv("FREETOKEN_TRACE_LOGITS", "1")
    rec = RoutingTraceRecorder(str(tmp_path))
    _enable(tmp_path)
    _call(rec, L, n=n, logits=logits)
    got = np.fromfile(tmp_path / "prefill_logits_L01.bin", dtype=np.float16).reshape(n, E)
    assert (got == logits[1].half().numpy()).all()
    _call(rec, L, n=n)  # a layer without router logits leaves the file alone
    assert os.path.getsize(tmp_path / "prefill_logits_L01.bin") == n * E * 2


def test_a_layer_hands_its_router_logits_to_the_logits_trace(tmp_path, monkeypatch):
    import freetoken.moe.trace as trace
    from freetoken.distributed import set_tp_info, try_get_tp_info
    from freetoken.layers.moe import OffloadMoELayer
    from freetoken.layers.quantization import NoQuantConfig
    from freetoken.moe.offload_cache import OffloadMoeCache

    if try_get_tp_info() is None:
        set_tp_info(rank=0, size=1)
    monkeypatch.setenv("FREETOKEN_TRACE_LOGITS", "1")
    rec = RoutingTraceRecorder(str(tmp_path))
    _enable(tmp_path)
    monkeypatch.setattr(trace, "_RECORDER", rec)
    n, E, k, H = 5, 8, 2, 12
    cache = OffloadMoeCache(num_layers=1, num_experts=E, cache_size=2 * E, device=torch.device("cpu"),
                            cache_policy="lrfu", quant_format="bf16", prefill_overlap=False)
    layer = OffloadMoELayer(0, E, k, H, 16, quant_config=NoQuantConfig(), prefix="model.layers.0.mlp.experts")
    layer.offload_cache = cache  # no forecaster: only the logits trace asks for the logits
    batch = SimpleNamespace(is_prefill=True, input_ids=torch.arange(n), reqs=[SimpleNamespace(uid=1)])
    monkeypatch.setattr("freetoken.layers.moe.get_global_ctx", lambda: SimpleNamespace(batch=batch))
    ids, w, lg = torch.randint(0, E, (n, k), dtype=torch.int32), torch.rand(n, k), torch.randn(n, E)
    monkeypatch.setattr("freetoken.layers.moe.fused_topk", lambda **kw: (w, ids.clone()))
    monkeypatch.setattr(layer, "_stream_prefill", lambda h, tw, ti: h)
    layer.prefill_forward(torch.randn(n, H), lg)
    got = np.fromfile(tmp_path / "prefill_logits_L00.bin", dtype=np.float16).reshape(n, E)
    assert (got == lg.half().numpy()).all() and layer._router_logits is None


def test_decode_recording_refuses_a_graph_capture(tmp_path, monkeypatch):
    monkeypatch.setenv("FREETOKEN_TRACE_DECODE", "1")
    rec = RoutingTraceRecorder(str(tmp_path))
    _enable(tmp_path)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
    with pytest.raises(RuntimeError, match="--cuda-graph-max-bs 0"):
        _call(rec, 2, n=1, mode="decode")
    assert not list(tmp_path.glob("*.bin"))


def test_a_graph_capture_without_decode_tracing_is_left_alone(tmp_path, monkeypatch):
    # the default: prefill-only tracing with decode graphs on
    monkeypatch.delenv("FREETOKEN_TRACE_DECODE", raising=False)
    rec = RoutingTraceRecorder(str(tmp_path))
    _enable(tmp_path)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
    _call(rec, 2, n=1, mode="decode")
    assert not list(tmp_path.glob("*.bin"))


def test_only_the_primary_tensor_parallel_rank_records(tmp_path, monkeypatch):
    import freetoken.moe.trace as trace

    rec = RoutingTraceRecorder(str(tmp_path))
    monkeypatch.setattr(trace, "_RECORDER", rec)
    monkeypatch.setattr(trace, "try_get_tp_info", lambda: DistributedInfo(rank=1, size=2))
    assert trace.recorder() is None
    monkeypatch.setattr(trace, "try_get_tp_info", lambda: DistributedInfo(rank=0, size=2))
    assert trace.recorder() is rec


def test_traces_load_aligns_warm_up_and_chunked_calls_before_merging(tmp_path, monkeypatch):
    from pathlib import Path

    monkeypatch.delenv("FREETOKEN_TRACE_HIDDEN", raising=False)
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "benchmarks" / "expert_forecaster"))
    import traces

    rec = RoutingTraceRecorder(str(tmp_path))
    _enable(tmp_path)
    ids = [_call(rec, 2, n=n) for n in (3, 4, 2, 5, 1)]  # warm-up, two chunks, one call, unmanifested
    (tmp_path / "manifest.jsonl").write_text(
        '{"id": 0, "domain": "x", "n_prompt": 4, "n_total": 6, "n_calls": 2}\n'
        '{"id": 1, "domain": "x", "n_prompt": 5, "n_total": 5, "n_calls": 1}\n')
    t = traces.load(str(tmp_path))
    assert t.skip_tokens == 3 and t.top_k == 4 and t.hidden == 8 and t.lens.tolist() == [6, 5]
    assert (t.ids[1] == torch.cat(ids[1:4]).numpy()).all()
