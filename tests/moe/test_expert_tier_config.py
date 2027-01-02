"""NVMe expert tier sizing and source resolution: the pure helpers the engine calls (CPU only)."""

from __future__ import annotations

import pytest

from freetoken.moe.expert_pool import host_pool_bytes, parse_host_pool, resolve_expert_source

G = 1 << 30
TOTAL = 137 * G


def test_parse_host_pool_reads_bytes_and_fractions():
    assert parse_host_pool(None, TOTAL) is None
    assert parse_host_pool("64G", TOTAL) == 64 * G
    assert parse_host_pool("512M", TOTAL) == 512 << 20
    assert parse_host_pool("0.5", TOTAL) == TOTAL // 2
    assert parse_host_pool("1.0", TOTAL) == TOTAL
    assert parse_host_pool("70000000000", TOTAL) == 70000000000


def test_host_pool_bytes_defaults_to_available_ram_minus_staging_and_headroom():
    got = host_pool_bytes(None, total_bank_bytes=TOTAL, avail_bytes=100 * G, staging_bytes=6 * G, pin_cap=None)
    assert got == int(100 * G * 0.9) - 6 * G
    # an explicit request is honoured up to the pin cap, which staging also comes out of
    assert host_pool_bytes("64G", total_bank_bytes=TOTAL, avail_bytes=100 * G, staging_bytes=6 * G, pin_cap=None) == 64 * G
    assert host_pool_bytes("64G", total_bank_bytes=TOTAL, avail_bytes=100 * G, staging_bytes=6 * G, pin_cap=40 * G) == 34 * G
    assert host_pool_bytes("1G", total_bank_bytes=TOTAL, avail_bytes=100 * G, staging_bytes=6 * G, pin_cap=2 * G) == 0


@pytest.mark.parametrize("source,total,pool,expected", [
    ("ram", TOTAL, 200 * G, False),
    ("disk", 30 * G, 200 * G, True),
    ("auto", TOTAL, 64 * G, True),
    ("auto", 30 * G, 64 * G, False),
])
def test_resolve_expert_source(source, total, pool, expected):
    assert resolve_expert_source(source, total, pool) is expected


# The engine's decision


def _write_tiny_ftw(out_dir):
    import torch

    from freetoken.checkpoint.ftw import ALIGN, FTWWriter, layer_bank_entry_name

    L, E = 3, 8
    w = FTWWriter(str(out_dir), shard_limit=16 * ALIGN * E)
    for layer in range(L):
        for role, shape in {"gate_up": (2 * ALIGN,), "down": (ALIGN,)}.items():
            w.add_tensor(layer_bank_entry_name(role, layer), torch.zeros((E, *shape), dtype=torch.uint8), kind="experts_bank")
    w.finalize({"quant_format": "bf16", "expert_bank_num_layers": L})
    return L, E, 3 * ALIGN * L * E


def _plan(path, monkeypatch, L, E, *, avail, source, policy="lrfu", strategy="offload", cpu_layers=(), pin_cap=None, codec="none"):
    import sys
    from types import SimpleNamespace

    import freetoken.engine.engine as eng
    import freetoken.moe.expert_pool as ep

    monkeypatch.setattr(ep, "mem_available_bytes", lambda: avail)
    monkeypatch.setattr(eng, "_pin_budget_bytes", lambda reserved=0: pin_cap)
    monkeypatch.setattr(sys, "platform", "linux")
    config = SimpleNamespace(
        model_path=str(path), moe_expert_source=source, moe_disk_pool=None, moe_cache_policy=policy,
        moe_strategy=strategy, tp_info=SimpleNamespace(size=1), model_config=SimpleNamespace(num_moe_layers=L, num_experts=E),
        moe_expert_codec=codec,
    )
    return eng.Engine._plan_expert_source(SimpleNamespace(_host_tables_bytes=0), config, list(cpu_layers), None)


def test_auto_picks_the_tier_only_when_the_banks_do_not_fit_and_it_can_serve(tmp_path, monkeypatch):
    L, E, total = _write_tiny_ftw(tmp_path)
    # the banks fit with a margin: resident, whatever the policy
    assert _plan(tmp_path, monkeypatch, L, E, avail=4 * total, source="auto", policy="lru") is None
    # they do not fit and the tier can serve: a plan, with staging and headroom charged
    plan = _plan(tmp_path, monkeypatch, L, E, avail=total + 5000, source="auto")
    assert plan is not None
    extents, pool_bytes = plan
    assert extents.num_experts == E and pool_bytes == int((total + 5000) * 0.9) - 2 * E * extents.bytes_per_expert
    # they do not fit but a prerequisite is missing: auto never asked for the tier, so the
    # resident path is taken and the reason is logged, not raised
    assert _plan(tmp_path, monkeypatch, L, E, avail=total + 5000, source="auto", policy="lru") is None
    assert _plan(tmp_path, monkeypatch, L, E, avail=total + 5000, source="auto", strategy="cpu") is None
    # ram never streams
    assert _plan(tmp_path, monkeypatch, L, E, avail=1000, source="ram") is None
    # a pin budget below the banks is the tier's case even when RAM would hold them: the pool
    # is sized to the budget, with staging charged
    cap = total - 1000  # below the banks, above the staging charge
    plan = _plan(tmp_path, monkeypatch, L, E, avail=4 * total, source="auto", pin_cap=cap)
    assert plan is not None and plan[1] == cap - 2 * E * plan[0].bytes_per_expert


@pytest.mark.parametrize("kw,needs", [
    ({"policy": "lru"}, "--moe-cache-policy lrfu"),
    ({"strategy": "hybrid"}, "--moe-strategy offload"),
    ({"cpu_layers": [0]}, "no --moe-cpu-layers"),
])
def test_disk_names_the_missing_prerequisite(tmp_path, monkeypatch, kw, needs):
    L, E, total = _write_tiny_ftw(tmp_path)
    with pytest.raises(ValueError, match=needs):
        _plan(tmp_path, monkeypatch, L, E, avail=4 * total, source="disk", **kw)


def test_the_expert_codec_keeps_the_banks_resident(tmp_path, monkeypatch):
    import freetoken.engine.engine as eng

    L, E, total = _write_tiny_ftw(tmp_path)
    lines = []
    monkeypatch.setattr(eng.logger, "info_rank0", lines.append)
    # the banks fit: resident, quietly
    assert _plan(tmp_path, monkeypatch, L, E, avail=4 * total, source="auto", codec="exp-huffman") is None
    assert lines == []
    # auto would take the tier here, but its pool holds raw FTW rows the codec cannot decode:
    # resident anyway, and the log names the codec and the RAM the banks are loaded into
    assert _plan(tmp_path, monkeypatch, L, E, avail=total + 5000, source="auto", codec="exp-huffman") is None
    assert len(lines) == 1 and "no --moe-expert-codec" in lines[0] and "GiB available" in lines[0]
    with pytest.raises(ValueError, match="--moe-expert-codec"):
        _plan(tmp_path, monkeypatch, L, E, avail=4 * total, source="disk", codec="exp-huffman")


def test_the_pin_hint_under_the_expert_codec_points_at_the_codec(monkeypatch):
    import freetoken.engine.engine as eng

    for cap in (None, 1 << 30):
        monkeypatch.setattr(eng, "_pin_budget_bytes", lambda reserved=0, cap=cap: cap)
        # the codec refuses --moe-cpu-layers, so the hint must not suggest it
        hint = eng._pin_hint(0, codec=True)
        assert "drop --moe-expert-codec" in hint and "--moe-cpu-layers" not in hint
        assert "--moe-expert-codec" not in eng._pin_hint(0)
