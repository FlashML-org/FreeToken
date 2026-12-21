"""CPU-only tests for the /v1/stats document builder (build_stats)."""

from __future__ import annotations

from types import SimpleNamespace

from freetoken.message import UserReply
from freetoken.server.stats import StatsTracker, build_stats


def _config(*, moe: bool):
    model_config = SimpleNamespace(
        num_experts=256 if moe else 0, num_moe_layers=40 if moe else 0, is_moe=moe
    )
    return SimpleNamespace(
        served_model_name="model-a",
        max_seq_len=8192,
        served_modalities=frozenset(),
        page_size=1,
        model_config=model_config,
        moe_cache_policy="lru",
        moe_cache_size=700,
    )


def _state(config):
    return SimpleNamespace(
        config=config, stats=StatsTracker(), ready_at=None, instance_id="generation-1", gpus=[]
    )


def test_moe_cache_block_is_null_for_a_dense_model():
    doc = build_stats(_state(_config(moe=False)), 0, 0)
    assert doc["moe_cache"] is None


def test_moe_cache_block_reports_policy_and_null_rate_before_any_finished_request():
    doc = build_stats(_state(_config(moe=True)), 0, 0)
    assert doc["moe_cache"] == {
        "policy": "lru",
        "slots": 700,
        "age_period": None,
        "freq_weight": None,
        "calls": 0,
        "active": 0,
        "missing": 0,
        "active_per_call": None,
        "missing_per_call": None,
        "miss_rate": None,
        "expert_source": None,
        "disk_rows": 0,
        "staged_rows": 0,
        "disk_bytes": 0,
        "promotions": 0,
        "disk_rate": None,
        "prefetch": None,
        "prefetched": 0,
        "expert_codec": None,
    }


def test_moe_cache_block_prefers_the_last_rebuild_size():
    state = _state(_config(moe=True))
    state.last_rebuild = {"moe_cache_size": 900}
    assert build_stats(state, 0, 0)["moe_cache"]["slots"] == 900


def test_moe_cache_block_follows_the_last_finished_reply():
    state = _state(_config(moe=True))
    state.stats.on_new_user(7)
    state.stats.observe(
        UserReply(
            uid=7, incremental_output="", finished=True,
            moe_calls=80, moe_active=1920, moe_missing=1536,
        )
    )
    block = build_stats(state, 0, 0)["moe_cache"]
    assert (block["calls"], block["active"], block["missing"]) == (80, 1920, 1536)
    assert block["active_per_call"] == 24.0
    assert block["missing_per_call"] == 19.2
    assert block["miss_rate"] == 0.8


def test_moe_cache_block_reports_the_nvme_tier_with_stats_off():
    state = _state(_config(moe=True))
    state.stats.on_new_user(7)
    state.stats.observe(
        UserReply(
            uid=7, incremental_output="", finished=True,
            moe_disk_rows=96, moe_staged_rows=1280, moe_disk_bytes=3 << 30, moe_promotions=40,
        )
    )
    block = build_stats(state, 0, 0)["moe_cache"]
    assert (block["calls"], block["miss_rate"], block["disk_rate"]) == (0, None, None)
    assert (block["disk_rows"], block["staged_rows"], block["disk_bytes"], block["promotions"]) == (
        96, 1280, 3 << 30, 40,
    )


def test_moe_cache_block_reports_the_knobs_under_lrfu_only():
    config = _config(moe=True)
    config.moe_cache_age_period = 128
    config.moe_cache_freq_weight = 32
    block = build_stats(_state(config), 0, 0)["moe_cache"]
    assert (block["age_period"], block["freq_weight"]) == (None, None)  # lru
    config.moe_cache_policy = "lrfu"
    block = build_stats(_state(config), 0, 0)["moe_cache"]
    assert (block["policy"], block["age_period"], block["freq_weight"]) == ("lrfu", 128, 32)
