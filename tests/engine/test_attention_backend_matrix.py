"""Type x backend capability matrix: config-time resolution and rejection.

Golden table for the unified validation that replaced the per-model gates: every
model family stub declares its attention types through the group-spec walk, auto
must resolve to the historical winner, and every illegal explicit combination must
be rejected before weights load (in particular DSV4 x generic backends, which used
to pass config and crash post-load).
"""

from types import SimpleNamespace

import pytest
import torch

from freetoken.attention import AttnType
from freetoken.models.config import (
    DSV4AttentionGroupConfig,
    FullAttentionGroupConfig,
    KVCacheGroupSpec,
    LinearGatedDeltaGroupConfig,
    ModelConfig,
    RotaryConfig,
    SWAAttentionGroupConfig,
)


def _spec(name, attn_type, *, mla=False, sliding_window=None, index_head_dim=0, index_ratio=1):
    return KVCacheGroupSpec(
        name=name,
        layer_ids=(0, 1),
        num_kv_heads=1,
        head_dim=64,
        sliding_window=sliding_window,
        mla=mla,
        index_head_dim=index_head_dim,
        num_index_layers=2 if index_head_dim else 0,
        index_ratio=index_ratio,
        attn_type=attn_type,
    )


def _model_config(kind):
    from freetoken.models.config import RotaryConfig

    mc = SimpleNamespace(
        model_type=kind,
        single_stream_only=False,
        is_moe=False,
        expert_quant="none",
        has_swa_attention=False,
        has_linear_attention=False,
        num_layers=4,
        slot_states=(),
        model_is_mrope=False,
        rotary_config=RotaryConfig(head_dim=128, rotary_dim=128, max_position=1024, base=1e4, scaling=None),
    )
    if kind == "full":
        specs = (_spec("full", AttnType.FULL),)
    elif kind == "swa":
        mc.has_swa_attention = True
        specs = (
            _spec("full", AttnType.FULL),
            _spec("swa", AttnType.SWA, sliding_window=128),
        )
    elif kind == "mla":
        specs = (_spec("full", AttnType.MLA, mla=True),)
    elif kind == "dsa":
        specs = (_spec("full", AttnType.DSA, mla=True, index_head_dim=128),)
    elif kind == "dsv4":
        mc.dsv4_args = SimpleNamespace(window_size=128)
        specs = (_spec("dsv4", AttnType.DSV4, sliding_window=128),)
    elif kind == "bsa":
        # MiniMax-M3 shape: one FULL-family group, mla=False + index dims -> BSA.
        specs = (_spec("full", AttnType.BSA, index_head_dim=128),)
    elif kind == "qsa":
        # Qwen3.8-Flash-Next shape: hybrid-linear + one FULL-family group whose index keys
        # are compressed index_ratio:1 -> QSA.
        mc.has_linear_attention = True
        mc.qwen4_args = SimpleNamespace(index_budget=2048)
        specs = (_spec("full", AttnType.QSA, index_head_dim=128, index_ratio=4),)
    elif kind == "linear_hybrid":
        mc.has_linear_attention = True
        specs = (_spec("full", AttnType.FULL),)
    else:
        raise AssertionError(kind)
    mc.kv_cache_group_specs = lambda: specs
    return mc


def _config(kind, **overrides):
    from freetoken.distributed import DistributedInfo
    from freetoken.engine.config import EngineConfig

    config = EngineConfig(
        model_path="/tmp/freetoken-test-model",
        tp_info=DistributedInfo(rank=0, size=1),
        dtype=torch.bfloat16,
        **overrides,
    )
    object.__setattr__(config, "model_config", _model_config(kind))
    return config


def _patch_env(monkeypatch, *, major=9, flashinfer=True, sgl=True):
    from freetoken.engine import engine

    monkeypatch.setattr(engine, "is_sm100_family", lambda: major == 10)
    monkeypatch.setattr(engine, "is_sm90_family", lambda: major == 9)
    monkeypatch.setattr(engine, "_flashinfer_available", lambda: flashinfer)
    monkeypatch.setattr(engine, "_sgl_flash_attn_available", lambda: sgl)


@pytest.mark.parametrize(
    "kind, expected",
    [
        ("full", "fa,fi"),  # sm90 tree
        ("linear_hybrid", "fa,fi"),  # LINEAR never constrains backend choice
        ("swa", "triton"),
        ("mla", "dsa"),  # plain latent MLA
        ("dsa", "dsa"),  # MLA + DSA indexer (GLM-5.2 shape)
        ("dsv4", "dsv4_sparse"),
        ("bsa", "m3_sparse"),  # MiniMax-M3 block-sparse GQA
        ("qsa", "qsa_sparse"),  # Qwen3.8-Flash-Next compressed-block sparse
    ],
)
def test_auto_resolves_per_type(monkeypatch, kind, expected):
    from freetoken.engine.engine import _adjust_config

    _patch_env(monkeypatch)
    config = _config(kind, attention_backend="auto")
    _adjust_config(config)
    assert config.attention_backend == expected


def test_auto_bsa_sets_block_page_size(monkeypatch):
    # m3_sparse declares page_sizes=(128,): one KV page == one sparse block, and
    # config-time resolution must coerce the page size to match.
    from freetoken.engine.engine import _adjust_config

    _patch_env(monkeypatch)
    config = _config("bsa", attention_backend="auto")
    _adjust_config(config)
    assert config.page_size == 128


def test_bsa_rejects_float32_dtype(monkeypatch):
    # --dtype float32 used to pass config validation and die on the pool's
    # itemsize==2 assert only after the model was resident.
    from freetoken.engine.engine import _adjust_config

    _patch_env(monkeypatch)
    config = _config("bsa", attention_backend="auto")
    object.__setattr__(config, "dtype", torch.float32)
    with pytest.raises(ValueError, match="16-bit"):
        _adjust_config(config)


def test_auto_qsa_sets_page_size_64(monkeypatch):
    # qsa_sparse registers page_sizes=(64,) (a 4-token compress group must never straddle
    # a page); the generic backend page-size coercion takes the default 1 to 64.
    from freetoken.engine.engine import _adjust_config

    _patch_env(monkeypatch)
    config = _config("qsa", attention_backend="auto")
    assert config.page_size == 1
    _adjust_config(config)
    assert config.page_size == 64


def test_qsa_coerces_explicit_page_size(monkeypatch):
    # Same policy as m3_sparse (page_sizes=(128,)): an unsupported explicit value is
    # coerced to the backend's page size with a warning, not rejected.
    from freetoken.engine.engine import _adjust_config

    _patch_env(monkeypatch)
    config = _config("qsa", attention_backend="auto", page_size=16)
    _adjust_config(config)
    assert config.page_size == 64


def test_qsa_rejects_float32_dtype(monkeypatch):
    from freetoken.engine.engine import _adjust_config

    _patch_env(monkeypatch)
    config = _config("qsa", attention_backend="auto")
    object.__setattr__(config, "dtype", torch.float32)
    with pytest.raises(ValueError, match="16-bit"):
        _adjust_config(config)


def test_auto_dsv4_sets_window_page_size(monkeypatch):
    from freetoken.engine.engine import _adjust_config

    _patch_env(monkeypatch)
    config = _config("dsv4", attention_backend="auto")
    _adjust_config(config)
    assert config.page_size == 128


@pytest.mark.parametrize(
    "kind, backend",
    [
        # reverse gates: type-specific backends on models without the type
        ("full", "dsa"),
        ("full", "dsv4_sparse"),
        ("full", "m3_sparse"),
        ("swa", "dsa"),
        ("full", "qsa_sparse"),
        # forward gates: generic backends on the BSA-locked model
        ("bsa", "fi"),
        ("bsa", "triton"),
        # forward gates: generic and neighbouring sparse backends on the QSA-locked model
        ("qsa", "fi"),
        ("qsa", "fa"),
        ("qsa", "triton"),
        ("qsa", "m3_sparse"),
        ("bsa", "qsa_sparse"),
        # forward gates: generic backends on type-locked models
        ("mla", "fi"),
        ("mla", "triton"),
        ("dsa", "fi"),
        ("dsa", "triton"),
        ("dsv4", "fi"),  # used to pass config and crash after weights load
        ("dsv4", "fa"),
        ("dsv4", "triton"),
        ("dsv4", "trtllm"),
        ("swa", "fa"),
        ("swa", "fi"),
        # comma pairs are validated per part
        ("swa", "fa,triton"),
        ("swa", "triton,fa"),
        ("dsv4", "dsv4_sparse,fi"),
        ("mla", "dsa,triton"),
    ],
)
def test_illegal_combinations_rejected_at_config_time(monkeypatch, kind, backend):
    from freetoken.engine.engine import _adjust_config

    _patch_env(monkeypatch, major=10)  # every package/arch gate satisfied
    config = _config(kind, attention_backend=backend)
    with pytest.raises(ValueError, match="does not support"):
        _adjust_config(config)


@pytest.mark.parametrize(
    "kind, backend",
    [
        ("mla", "dsa"),
        ("dsa", "dsa"),
        ("dsv4", "dsv4_sparse"),
        ("qsa", "qsa_sparse"),
        ("swa", "triton"),
        ("full", "triton"),
        ("full", "fa,fi"),
    ],
)
def test_legal_explicit_combinations_pass(monkeypatch, kind, backend):
    from freetoken.engine.engine import _adjust_config

    _patch_env(monkeypatch)
    config = _config(kind, attention_backend=backend)
    _adjust_config(config)
    assert config.attention_backend == backend


@pytest.mark.parametrize("backend", ["auto", "qsa_sparse"])
def test_host_placement_serves_qsa_through_the_host_backend(monkeypatch, backend):
    # qsa_sparse would serve a host-placed pool too, reading every selected page over PCIe on every step
    from freetoken.engine.engine import _adjust_config

    _patch_env(monkeypatch)
    config = _config("qsa", attention_backend=backend, kv_placement="host", num_token_override=262144)
    _adjust_config(config)
    assert (config.attention_backend, config.page_size) == ("qsa_sparse_host", 64)
    # --moe-cache-auto must keep room for every page's index keys, which stay on the device
    assert config.kv_reserve_tokens == 262144


@pytest.mark.parametrize(
    "kind, overrides, match",
    [
        ("full", dict(kv_placement="host", num_token_override=4096), "QSA sparse pool only"),
        ("bsa", dict(kv_placement="host", num_token_override=4096), "QSA sparse pool only"),
        # sized from free VRAM at index-key cost per page, the pool would pin ~30x that in host memory
        ("qsa", dict(kv_placement="host"), "--num-tokens or --num-pages"),
        ("qsa", dict(attention_backend="qsa_sparse_host"), "--kv-placement host only"),
    ],
)
def test_kv_placement_rejected_at_config_time(monkeypatch, kind, overrides, match):
    from freetoken.engine.engine import _adjust_config

    _patch_env(monkeypatch)
    config = _config(kind, **overrides)
    with pytest.raises(ValueError, match=match):
        _adjust_config(config)


@pytest.mark.parametrize("kind", ["mla", "dsa"])
def test_mla_auto_adjusts_page_size(monkeypatch, kind):
    """Any --page-size is auto-adjusted (with a warning) to the layout's
    required size: 1 for plain latent-KV, 64 for the kpool variant."""
    from freetoken.engine.engine import _adjust_config

    _patch_env(monkeypatch)
    config = _config(kind, attention_backend="auto", page_size=16)
    _adjust_config(config)
    assert config.page_size == 1


def test_trtllm_page_size_coercion_is_part_aware(monkeypatch):
    from freetoken.engine.engine import _adjust_config

    _patch_env(monkeypatch, major=10)
    config = _config("full", attention_backend="fi,trtllm", page_size=1)
    _adjust_config(config)
    assert config.page_size == 64


def test_validate_rejects_more_than_two_parts():
    from argparse import ArgumentTypeError

    from freetoken.attention import validate_attn_backend

    with pytest.raises(ArgumentTypeError, match="At most two"):
        validate_attn_backend("fa,fi,triton")


def test_duck_typed_config_without_spec_walk_defaults_to_full(monkeypatch):
    from freetoken.engine.engine import _required_attn_types

    assert _required_attn_types(SimpleNamespace()) == frozenset({AttnType.FULL})
    assert _required_attn_types(SimpleNamespace(dsv4_args=object())) == frozenset(
        {AttnType.DSV4}
    )


def _rotary():
    return RotaryConfig(head_dim=64, rotary_dim=64, max_position=1024, base=1e4, scaling=None)


def _real_hybrid_model_config():
    kwargs = dict(
        num_layers=4,
        num_qo_heads=8,
        num_kv_heads=2,
        head_dim=64,
        hidden_size=512,
        vocab_size=1000,
        intermediate_size=1024,
        rms_norm_eps=1e-6,
        rotary_config=_rotary(),
        hidden_act="silu",
        tie_word_embeddings=False,
        num_experts=0,
        num_experts_per_tok=0,
        moe_intermediate_size=0,
        norm_topk_prob=False,
        model_type="test",
        architectures=["Test"],
    )
    return ModelConfig(
        **kwargs,
        attention_groups=(
            FullAttentionGroupConfig(
                name="full", layer_ids=(0,), num_kv_heads=2, head_dim=64,
                rotary_config=_rotary(),
            ),
            SWAAttentionGroupConfig(
                name="swa", layer_ids=(1,), num_kv_heads=2, head_dim=64,
                rotary_config=_rotary(), sliding_window=128,
            ),
            LinearGatedDeltaGroupConfig(
                name="linear", layer_ids=(2,), num_key_heads=2, num_value_heads=2,
                key_head_dim=64, value_head_dim=64, conv_kernel_dim=4, output_gate=False,
            ),
            DSV4AttentionGroupConfig(
                name="dsv4", layer_ids=(3,), num_kv_heads=1, head_dim=512,
                sliding_window=128,
            ),
        ),
    )


def test_attn_type_for_layer_and_spec_derivation():
    mc = _real_hybrid_model_config()
    assert mc.attn_type_for_layer(0) is AttnType.FULL
    assert mc.attn_type_for_layer(1) is AttnType.SWA
    assert mc.attn_type_for_layer(2) is AttnType.LINEAR
    assert mc.attn_type_for_layer(3) is AttnType.DSV4

    by_name = {s.name: s for s in mc.kv_cache_group_specs()}
    # linear groups own no paged KV spec; the other three map onto their types
    assert set(by_name) == {"full", "swa", "dsv4"}
    assert by_name["full"].attn_type is AttnType.FULL
    assert by_name["swa"].attn_type is AttnType.SWA
    assert by_name["dsv4"].attn_type is AttnType.DSV4
    # a DSV4 spec must never read as SWA or MLA to generic spec walkers
    assert by_name["dsv4"].is_swa is False and by_name["dsv4"].mla is False


def test_mla_spec_derivation_from_full_group():
    mc = _real_hybrid_model_config()
    mla_group = FullAttentionGroupConfig(
        name="full", layer_ids=(0,), num_kv_heads=1, head_dim=576,
        rotary_config=_rotary(), mla=True,
    )
    mc2 = ModelConfig(
        **{
            **{f: getattr(mc, f) for f in (
                "num_layers", "num_qo_heads", "num_kv_heads", "head_dim", "hidden_size",
                "vocab_size", "intermediate_size", "rms_norm_eps", "rotary_config",
                "hidden_act", "tie_word_embeddings", "num_experts", "num_experts_per_tok",
                "moe_intermediate_size", "norm_topk_prob", "model_type", "architectures",
            )},
        },
        attention_groups=(mla_group,),
    )
    (spec,) = mc2.kv_cache_group_specs()
    assert spec.attn_type is AttnType.MLA and spec.mla is True
    assert mc2.attn_type_for_layer(0) is AttnType.MLA

    # mla + index slab (GLM-5.2 shape) derives DSA, mirroring the DSAKVCache split
    dsa_group = FullAttentionGroupConfig(
        name="full", layer_ids=(0,), num_kv_heads=1, head_dim=576,
        rotary_config=_rotary(), mla=True, index_head_dim=128, num_index_layers=1,
    )
    mc3 = dataclasses_replace_groups(mc2, (dsa_group,))
    (spec3,) = mc3.kv_cache_group_specs()
    assert spec3.attn_type is AttnType.DSA
    assert mc3.attn_type_for_layer(0) is AttnType.DSA


def dataclasses_replace_groups(mc, groups):
    import dataclasses

    return dataclasses.replace(mc, attention_groups=groups)


def test_linear_attention_defaults_to_hybrid_radix():
    from freetoken.engine.engine import _resolve_cache_type

    assert _resolve_cache_type(True, "radix") == "hybrid_radix"
    assert _resolve_cache_type(True, "naive") == "naive"


# Speculative decoding x windowed KV: engine.py refuses a windowed target unless the proposer
# passes target_may_be_windowed (shared-KV admits hybrid SWA; mtp/dflash never reach it).


class _Draft:
    @staticmethod
    def check_source(path, target_path):
        pass


def _spec_config(kind, backend, method, monkeypatch):
    from freetoken.spec.mtp.proposer import MTPProposer
    from freetoken.spec.mtp.shared_proposer import SharedKVMTPProposer

    monkeypatch.setattr(MTPProposer, "_draft_class", classmethod(lambda cls, config: _Draft))
    monkeypatch.setattr(SharedKVMTPProposer, "_draft_class", classmethod(lambda cls, config: _Draft))
    config = _config(kind, attention_backend=backend, speculative_algorithm="mtp")
    object.__setattr__(config, "hf_config", SimpleNamespace(architectures=["Gemma4ForCausalLM"]))
    object.__setattr__(config, "model_spec", SimpleNamespace(spec_drafts={method: "freetoken.test:draft"}))
    return config


@pytest.mark.parametrize(
    "kind, backend, method, allowed",
    [
        # the shared assistant keeps no KV: it reads the target's slabs through a read-only view
        ("swa", "triton", "shared_kv_mtp", True),
        # an mtp-draft family keeps the draft's own KV, so the window frees could release rows it reads
        ("swa", "triton", "mtp", False),
        # the DSV4 window tiers keep the refusal even for the shared assistant
        ("dsv4", "dsv4_sparse", "shared_kv_mtp", False),
    ],
)
def test_windowed_target_admits_only_read_only_drafts(monkeypatch, kind, backend, method, allowed):
    from freetoken.engine.engine import _adjust_config

    _patch_env(monkeypatch)
    config = _spec_config(kind, backend, method, monkeypatch)
    if allowed:
        _adjust_config(config)
        assert config.speculative_algorithm == "mtp" and config.speculative_num_steps == 3
    else:
        with pytest.raises(ValueError, match="sliding-window or DSV4 window-tier"):
            _adjust_config(config)


def test_mtp_cli_dispatches_by_the_declared_draft_method():
    from freetoken.models.register import _MODEL_REGISTRY
    from freetoken.spec.mtp.proposer import MTPProposer
    from freetoken.spec.mtp.shared_proposer import SharedKVMTPProposer
    from freetoken.spec.runner import proposer_class

    def spec_cfg(arch):
        return SimpleNamespace(
            speculative_algorithm="mtp", model_spec=_MODEL_REGISTRY[arch],
            hf_config=SimpleNamespace(architectures=[arch]), tp_info=SimpleNamespace(size=1),
        )

    assert proposer_class(spec_cfg("Gemma4ForCausalLM")) is SharedKVMTPProposer
    assert proposer_class(spec_cfg("Qwen3_5ForCausalLM")) is MTPProposer
    # gpt-oss resolves the hybrid pool but declares no draft: dispatch, not the gate, keeps it off the
    # shared proposer and its MTP refusal verbatim
    draft_less = spec_cfg("GptOssForCausalLM")
    assert proposer_class(draft_less) is MTPProposer
    with pytest.raises(ValueError, match="MTP is not supported for GptOssForCausalLM yet"):
        MTPProposer.adjust_config(draft_less, lambda name, value: None)


def test_dflash_keeps_the_windowed_refusal():
    from freetoken.spec.runner import SpecRunner

    # dflash's own adjust_config demands a draft checkpoint before the window gate, so its
    # refusal is pinned on the predicate engine.py:221 consults
    assert SpecRunner.target_may_be_windowed(_config("swa", speculative_algorithm="dflash")) is False
