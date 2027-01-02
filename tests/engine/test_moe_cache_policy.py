"""--moe-cache-policy / --moe-cache-age-period resolution (CPU-only)."""

from __future__ import annotations

import pytest

from freetoken.engine.engine import _validate_cache_policy as validate


def test_lrfu_is_allowed_on_gpu_offload_decode():
    validate("lrfu", "offload", 512)


@pytest.mark.parametrize("strategy", ["cpu", "hybrid"])
def test_lrfu_is_rejected_off_the_gpu_offload_path(strategy):
    with pytest.raises(ValueError, match="lrfu"):
        validate("lrfu", strategy, 512)


def test_lru_accepts_every_strategy():
    for strategy in ("offload", "cpu", "hybrid"):
        validate("lru", strategy, 512)


@pytest.mark.parametrize("period", [0, -1, 16385])
def test_age_period_must_fit_the_counter_bound(period):
    with pytest.raises(ValueError, match="age-period"):
        validate("lrfu", "offload", period)


def test_age_period_bounds_are_inclusive():
    validate("lrfu", "offload", 1)
    validate("lrfu", "offload", 16384)


@pytest.mark.parametrize("weight", [-1, 65537])
def test_freq_weight_must_fit_the_key_bound(weight):
    with pytest.raises(ValueError, match="freq-weight"):
        validate("lrfu", "offload", 128, weight)


def test_freq_weight_bounds_are_inclusive():
    validate("lrfu", "offload", 128, 0)
    validate("lrfu", "offload", 128, 65536)


def _parse(*flags):
    from types import SimpleNamespace
    from unittest.mock import patch

    from freetoken.server.args import parse_args

    hf = SimpleNamespace(to_dict=lambda: {"architectures": ["Qwen3MoeForCausalLM"], "torch_dtype": "bfloat16"})
    with patch("freetoken.utils.cached_load_hf_config", lambda _path: hf):
        return parse_args(["--model", "/models/anon", *flags])[0]


@pytest.mark.parametrize(
    "flag,value",
    [
        ("--moe-cache-age-period", 0),
        ("--moe-cache-age-period", 16385),
        ("--moe-cache-freq-weight", -1),
        ("--moe-cache-freq-weight", 65537),
    ],
)
def test_parse_args_rejects_lrfu_knobs_out_of_range(flag, value, capsys):
    with pytest.raises(SystemExit):  # argparse reports the bad value and exits
        _parse(f"{flag}={value}")
    assert f"{flag} must be in" in capsys.readouterr().err


def test_parse_args_accepts_the_inclusive_lrfu_bounds():
    low = _parse("--moe-cache-age-period=1", "--moe-cache-freq-weight=0")
    high = _parse("--moe-cache-age-period=16384", "--moe-cache-freq-weight=65536")
    assert (low.moe_cache_age_period, low.moe_cache_freq_weight) == (1, 0)
    assert (high.moe_cache_age_period, high.moe_cache_freq_weight) == (16384, 65536)


def test_disk_capacity_is_independent_of_host_pool_placement():
    config = _parse("--moe-disk-pool=64G", "--moe-host-pool=rank", "--moe-collect-stats")
    assert config.moe_disk_pool == "64G"
    assert config.moe_host_pool == "rank"
    assert config.moe_collect_stats
    assert _parse().moe_disk_pool is None
