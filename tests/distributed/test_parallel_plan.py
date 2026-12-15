"""Unit tests for ParallelGroup, ParallelState, ShardSpec/shard_weights, and model validators."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from types import SimpleNamespace

import pytest
import torch
from freetoken.distributed import (
    SINGLE_GROUP,
    DistributedImpl,
    ParallelGroup,
    ShardPart,
    ShardSpec,
    collect_shard_specs,
    get_parallel,
    parallel_state,
    shard_weights,
)
from freetoken.layers import (
    BaseOP,
    LinearColParallel,
    LinearColParallelMerged,
    LinearRowParallel,
    ParallelLMHead,
    VocabParallelEmbedding,
)
from freetoken.layers.quantization import QuantConfig, QuantScheme
from freetoken.layers.quantization.moe.shard import Interval
from freetoken.layers.quantization.scheme import (
    fp8_block_scheme,
    fp8_tensor_scheme,
    gguf_scheme,
    mxfp8_scheme,
    nvfp4_scheme,
)
from freetoken.models.register import validate_parallel


class _FixedSchemeConfig(QuantConfig):
    dialect = "test"
    STORAGE = {}

    def __init__(self, scheme: QuantScheme):
        super().__init__()
        self._scheme = scheme

    def scheme_for_name(self, name: str) -> QuantScheme | None:
        return self._scheme


@dataclass
class SpyImpl(DistributedImpl):
    size: int = 2
    scale: float = 1.0
    reduce_calls: list[torch.Tensor] = field(default_factory=list)
    gather_calls: list[torch.Tensor] = field(default_factory=list)

    def all_reduce(self, x: torch.Tensor) -> torch.Tensor:
        self.reduce_calls.append(x.clone())
        return x * self.scale

    def all_gather(self, x: torch.Tensor) -> torch.Tensor:
        self.gather_calls.append(x.clone())
        return x.repeat(self.size, *([1] * (x.dim() - 1)))


def test_parallel_group_single_and_bind_semantics():
    x = torch.randn(3, 4)
    assert SINGLE_GROUP.is_bound and SINGLE_GROUP.is_primary()
    assert SINGLE_GROUP.all_reduce(x) is x
    assert SINGLE_GROUP.all_gather(x) is x

    # Unbound size > 1 group exposes rank/size (for meta construction) and fails closed on collectives.
    g = ParallelGroup(rank=1, size=2)
    assert not g.is_bound and not g.is_primary()
    with pytest.raises(RuntimeError, match="no bound communicator"):
        g.all_reduce(x)
    with pytest.raises(RuntimeError, match="no bound communicator"):
        g.all_gather(x)

    spy = SpyImpl(size=2, scale=3.0)
    g.bind(spy)
    assert g.is_bound
    assert torch.equal(g.all_reduce(x), x * 3.0)
    assert len(spy.reduce_calls) == 1
    # Re-binding after capture/init is refused.
    with pytest.raises(RuntimeError, match="already bound"):
        g.bind(SpyImpl())

    g.close()
    assert not g.is_bound


def test_parallel_state_context_manager_restores_state():
    with parallel_state(tp=ParallelGroup(1, 2, impl=SpyImpl()), expert_shard=Interval(64, 128)) as outer:
        assert get_parallel() is outer
        assert (get_parallel().tp.rank, get_parallel().tp.size) == (1, 2)
        assert get_parallel().expert_shard == Interval(64, 128)
        with parallel_state(tp=SINGLE_GROUP):
            assert get_parallel().tp.size == 1 and get_parallel().expert_shard is None
        assert get_parallel() is outer


def test_axis_and_segmented_shard_specs():
    t = torch.arange(24, dtype=torch.float32).view(6, 4)
    s0 = ShardSpec(0).slice(t, 0, 2)
    s1 = ShardSpec(0).slice(t, 1, 2)
    assert torch.equal(torch.cat([s0, s1], dim=0), t)
    assert s0.untyped_storage().data_ptr() != t.untyped_storage().data_ptr()

    seg = ShardSpec(0, (ShardPart(2), ShardPart(2), ShardPart(2, max_ways=1)))
    r0 = seg.slice(t, 0, 2)
    r1 = seg.slice(t, 1, 2)
    assert torch.equal(r0, torch.cat([t[0:1], t[2:3], t[4:6]], dim=0))
    assert torch.equal(r1, torch.cat([t[1:2], t[3:4], t[4:6]], dim=0))

    with pytest.raises(ValueError, match="expected 6"):
        ShardSpec(0, (ShardPart(2), ShardPart(4))).slice(t[:5], 0, 2)

    # max_ways splits evenly when >= size, replicates when < size, and rejects non-dividing pairs
    big = torch.arange(24, dtype=torch.float32).view(12, 2)
    assert torch.equal(ShardSpec(0, (ShardPart(12, max_ways=4),)).slice(big, 1, 2), big[6:12])
    with pytest.raises(ValueError, match="6 units"):
        ShardSpec(0, (ShardPart(12, max_ways=6),)).slice(big, 0, 4)

    # __post_init__ rejects invalid part sizes, max_ways (including bools), and once + parts/axis
    for bad in (
        lambda: ShardPart(4, max_ways=0),
        lambda: ShardPart(4, max_ways=-2),
        lambda: ShardPart(4, max_ways=True),
        lambda: ShardPart(4, max_ways=False),
        lambda: ShardPart(0),
        lambda: ShardSpec(0, ()),
        lambda: ShardSpec(0, (ShardPart(4),), once=True),
        lambda: ShardSpec(1, once=True),
    ):
        with pytest.raises(ValueError):
            bad()
    with pytest.raises(TypeError):
        ShardSpec(0, ((4, None),))  # type: ignore[arg-type]


class _TwoLayerMLP(BaseOP):
    def __init__(self, hidden: int, inter: int):
        self.up = LinearColParallel(hidden, inter, has_bias=True)
        self.down = LinearRowParallel(inter, hidden, has_bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down.forward(torch.relu(self.up.forward(x)), reduce=False)


def test_col_and_row_parallel_numerical_parity_via_shard_weights():
    g = torch.Generator().manual_seed(7)
    hidden, inter = 32, 64
    full_weights = {
        "up.weight": torch.randn(inter, hidden, generator=g),
        "up.bias": torch.randn(inter, generator=g),
        "down.weight": torch.randn(hidden, inter, generator=g),
    }
    x = torch.randn(5, hidden, generator=g)

    with parallel_state(tp=SINGLE_GROUP):
        ref = _TwoLayerMLP(hidden, inter)
    ref.load_state_dict({k: v.clone() for k, v in full_weights.items()})
    assert collect_shard_specs(ref) == {}
    y_ref = ref.forward(x)

    partials = []
    for rank in range(2):
        tp = ParallelGroup(rank, 2)
        with parallel_state(tp=tp):
            mod = _TwoLayerMLP(hidden, inter)
        specs = collect_shard_specs(mod)
        assert set(specs) == {"up.weight", "up.bias", "down.weight"}
        sharded = dict(shard_weights(mod, full_weights.items(), tp))
        mod.load_state_dict(sharded)
        partials.append(mod.forward(x))
    torch.testing.assert_close(partials[0] + partials[1], y_ref, rtol=1e-5, atol=1e-5)


def test_col_parallel_merged_slices_each_segment_and_kda_private_subclass():
    from freetoken.models.glm5_next.kda import _KdaInProjLinear

    g = torch.Generator().manual_seed(11)
    hidden = 16
    w_a = torch.randn(8, hidden, generator=g)
    w_b = torch.randn(12, hidden, generator=g)
    w_c = torch.randn(4, hidden, generator=g)

    # Standard LinearColParallelMerged slices every segment evenly.
    for rank in range(2):
        tp = ParallelGroup(rank, 2)
        with parallel_state(tp=tp):
            layer = LinearColParallelMerged(hidden, [8, 12], has_bias=False)
        sharded = dict(shard_weights(layer, [("weight", torch.cat([w_a, w_b], dim=0))], tp))
        want = torch.cat([w_a.chunk(2)[rank], w_b.chunk(2)[rank]], dim=0)
        assert torch.equal(sharded["weight"], want)

    # GLM-private _KdaInProjLinear keeps replicated segments whole.
    full = torch.cat([w_a, w_b, w_c], dim=0)
    for rank in range(2):
        tp = ParallelGroup(rank, 2)
        with parallel_state(tp=tp):
            layer = _KdaInProjLinear(hidden, (ShardPart(8), ShardPart(12), ShardPart(4, max_ways=1)))
        sharded = dict(shard_weights(layer, [("weight", full)], tp))
        want = torch.cat([w_a.chunk(2)[rank], w_b.chunk(2)[rank], w_c], dim=0)
        assert torch.equal(sharded["weight"], want)


def test_gdn_registers_shard_parts_at_tp1_and_tp2():
    from freetoken.layers.linear_attn import GatedDeltaNet

    with parallel_state(tp=SINGLE_GROUP), torch.device("meta"):
        gdn_tp1 = GatedDeltaNet(
            hidden_size=32, num_k_heads=2, num_v_heads=4, head_k_dim=8, head_v_dim=8,
            conv_kernel_size=4, rms_norm_eps=1e-6, layer_id=0,
        )
    tp1_specs = collect_shard_specs(gdn_tp1)
    assert tp1_specs["conv1d.weight"] == ShardSpec(0, (ShardPart(16), ShardPart(16), ShardPart(32)))

    with parallel_state(tp=ParallelGroup(0, 2)), torch.device("meta"):
        gdn_tp2 = GatedDeltaNet(
            hidden_size=32, num_k_heads=2, num_v_heads=4, head_k_dim=8, head_v_dim=8,
            conv_kernel_size=4, rms_norm_eps=1e-6, layer_id=0,
        )
    tp2_specs = collect_shard_specs(gdn_tp2)
    assert tp2_specs["conv1d.weight"] == ShardSpec(0, (ShardPart(16), ShardPart(16), ShardPart(32)))
    assert tp2_specs["in_proj.weight"] == ShardSpec(
        0, (ShardPart(16), ShardPart(16), ShardPart(32), ShardPart(32), ShardPart(4), ShardPart(4))
    )


def test_shard_weights_respects_per_layer_group():
    """A layer built on a size-1 group stays whole when the rest of the model is cut across TP."""
    class _MixedGroups(BaseOP):
        def __init__(self, g_sharded: ParallelGroup, g_replicated: ParallelGroup):
            self.sharded = LinearColParallel(8, 16, has_bias=False, group=g_sharded)
            self.replicated = LinearColParallel(8, 16, has_bias=False, group=g_replicated)

    w = torch.arange(128, dtype=torch.float32).view(16, 8)
    g2 = ParallelGroup(1, 2)
    mod = _MixedGroups(g2, SINGLE_GROUP)
    assert set(collect_shard_specs(mod)) == {"sharded.weight"}
    cut = dict(shard_weights(mod, [("sharded.weight", w), ("replicated.weight", w)], g2))
    assert torch.equal(cut["sharded.weight"], w[8:])
    assert cut["replicated.weight"] is w


_SPLIT_SCHEMES = [
    pytest.param(None, id="bf16"),
    pytest.param(fp8_block_scheme("e8m0", block=128), id="fp8_block128"),
    pytest.param(fp8_block_scheme("e8m0", block=32), id="fp8_block32"),
    pytest.param(mxfp8_scheme(), id="mxfp8"),
    pytest.param(fp8_tensor_scheme("float32", input_scale=True), id="fp8_tensor"),
    pytest.param(nvfp4_scheme(input_scale=True), id="nvfp4"),
]
_KDA_PARTS = ((512, True), (256, True), (128, False))


def _kda_in_proj(q):
    from freetoken.models.glm5_next.kda import _KdaInProjLinear

    return _KdaInProjLinear(
        256, tuple(ShardPart(n, max_ways=None if s else 1) for n, s in _KDA_PARTS), quant_config=q, prefix="x"
    )


# builder, layer axis it splits, (size, split) parts of the layer along that axis
def _qkv_merged(q):
    from freetoken.layers import LinearQKVMerged

    return LinearQKVMerged(256, head_dim=128, num_qo_heads=4, num_kv_heads=2, has_bias=True, quant_config=q, prefix="x")


def _kv_replicated(q):
    return LinearColParallel(256, 256, has_bias=True, num_heads=1, quant_config=q, prefix="x")


_SPLIT_LAYERS = {
    "col": (lambda q: LinearColParallel(256, 512, has_bias=True, quant_config=q, prefix="x"), 0, ((512, True),)),
    "merged": (lambda q: LinearColParallelMerged(256, [512, 256], has_bias=True, quant_config=q, prefix="x"), 0, ((512, True), (256, True))),
    "kda": (_kda_in_proj, 0, _KDA_PARTS),
    "qkv": (_qkv_merged, 0, ((512, True), (256, True), (256, True))),
    "kv_rep": (_kv_replicated, 0, ((256, False),)),
    "lm_head": (lambda q: ParallelLMHead(512, 256, quant_config=q, prefix="x"), 0, ((512, True),)),
    "row": (lambda q: LinearRowParallel(512, 256, has_bias=True, quant_config=q, prefix="x"), 1, ((512, True),)),
}


def _rank_rows(parts: tuple[tuple[int, bool], ...], rank: int, size: int) -> torch.Tensor:
    """Layer rows (or columns) that ``rank`` holds: its even share of each split part, all of each whole part."""
    rows, start = [], 0
    for n, split in parts:
        step = n // size if split else n
        first = start + rank * step if split else start
        rows.append(torch.arange(first, first + step))
        start += n
    return torch.cat(rows)


@pytest.mark.parametrize("kind", list(_SPLIT_LAYERS))
@pytest.mark.parametrize("scheme", _SPLIT_SCHEMES)
def test_split_linear_gives_each_rank_its_rows(scheme, kind):
    """After the cut, every tensor (packed weights and block scales too) covers exactly this rank's layer rows."""
    build, axis, parts = _SPLIT_LAYERS[kind]
    quant_cfg = _FixedSchemeConfig(scheme) if scheme is not None else None
    with parallel_state(tp=SINGLE_GROUP), torch.device("meta"):
        full = build(quant_cfg).state_dict()
    span = sum(n for n, _ in parts)
    for rank in range(2):
        tp = ParallelGroup(rank, 2)
        with parallel_state(tp=tp), torch.device("meta"):
            layer = build(quant_cfg)
        local = layer.state_dict()
        assert local.keys() == full.keys()
        want = _rank_rows(parts, rank, 2)
        marked, cut_dims = {}, {}
        for key, t in full.items():
            cut = [d for d in range(t.dim()) if local[key].shape[d] != t.shape[d]]
            assert len(cut) <= 1, key
            if cut:
                # each entry holds the first layer row it covers along the cut dim
                d = cut_dims[key] = cut[0]
                idx = torch.arange(t.shape[d]) * span // t.shape[d]
                marked[key] = idx.view([-1 if i == d else 1 for i in range(t.dim())]).expand(t.shape).contiguous()
            else:
                marked[key] = torch.arange(t.numel()).view(t.shape)
        got = dict(shard_weights(layer, list(marked.items()), tp))
        for key, t in got.items():
            assert t.shape == local[key].shape, key
            if key not in cut_dims:
                expected = marked[key] if not (key == "bias" and axis == 1 and rank > 0) else torch.zeros_like(marked[key])
                assert torch.equal(t, expected), key
                continue
            d = cut_dims[key]
            first = t.movedim(d, 0).reshape(t.shape[d], -1)[:, 0]
            assert torch.equal(first, want[:: len(want) // t.shape[d]]), key


def test_gguf_linear_refuses_tp_sharding():
    quant_cfg = _FixedSchemeConfig(gguf_scheme([8]))
    with parallel_state(tp=SINGLE_GROUP), torch.device("meta"):
        LinearColParallel(256, 256, has_bias=False, quant_config=quant_cfg, prefix="col")
    with parallel_state(tp=ParallelGroup(0, 2)), torch.device("meta"):
        with pytest.raises(ValueError, match="cannot shard gguf"):
            LinearColParallel(256, 256, has_bias=False, quant_config=quant_cfg, prefix="col")


def test_vocab_embedding_and_tied_vs_untied_lm_head_shard_specs():
    tp = ParallelGroup(1, 2, impl=SpyImpl(size=2))
    with parallel_state(tp=tp), torch.device("meta"):
        embed = VocabParallelEmbedding(64, 16)
        head_untied = ParallelLMHead(64, 16, tie_word_embeddings=False)
        head_tied = ParallelLMHead(64, 16, tie_word_embeddings=True, tied_embedding=embed)
    assert set(collect_shard_specs(embed)) == {"weight"}
    assert set(collect_shard_specs(head_untied)) == {"weight"}
    assert collect_shard_specs(head_tied) == {}
    assert embed._group is tp and head_untied._group is tp and head_tied._group is tp


def test_deepseek_v4_full_multimodal_meta_model_specs():
    from freetoken.models.deepseek_v4 import DeepseekV4Args, DeepseekV4ForCausalLM, DSV4VisionConfig, model_config_from_args

    args = DeepseekV4Args(
        dim=256, n_layers=1, n_heads=8, head_dim=64, rope_head_dim=32, q_lora_rank=64, o_groups=4, o_lora_rank=128,
        moe_inter_dim=512, vocab_size=64, compress_ratios=(0,), n_routed_experts=4, n_activated_experts=2,
        vision_n_layers=1, vision_dim=64, vision_n_heads=4, vision_inter_dim=128, vision_patch_size=14,
        vision_rope_theta=10000.0, vision_downsample_ratio=2, vision_max_n_token=16, vision_min_pixels=196, vision_max_wh_ratio=2,
    )
    vc = DSV4VisionConfig(1, 64, 4, 128, 14, 10000.0, 2, 16, 196, 2, 256)
    cfg = model_config_from_args(args, max_position=1024, vision_config=vc)
    tp = ParallelGroup(0, 2, impl=SpyImpl(size=2))
    assert validate_parallel(cfg, tp) is True
    object.__setattr__(cfg, "moe_strategy", "offload")
    object.__setattr__(cfg, "decode_target", "gpu")

    with parallel_state(tp=tp, expert_shard=Interval(0, 256)), torch.device("meta"):
        model = DeepseekV4ForCausalLM(cfg)
    specs = collect_shard_specs(model)
    assert not any(k.startswith("visual.") for k in specs)
    assert set(specs) == {
        "model.embed.weight",
        "model.head.weight",
        "model.layers.0.attn.attn_sink",
        "model.layers.0.attn.wo_a",
        "model.layers.0.attn.wq_b.weight",
        "model.layers.0.attn.wo_b.weight",
        "model.layers.0.ffn.shared_experts.w1.weight",
        "model.layers.0.ffn.shared_experts.w2.weight",
        "model.layers.0.ffn.shared_experts.w3.weight",
    }
    assert model.model.layers.op_list[0].ffn.experts.expert_shard == (0, 256)


def test_glm5_next_multimodal_meta_model_specs_keep_vision_replicated():
    from freetoken.models.config import ModelConfig, RotaryConfig
    from freetoken.models.glm5_next import Glm5NextForConditionalGeneration, VisionConfig
    from freetoken.models.glm5_next.args import Glm5NextArgs

    g_args = Glm5NextArgs(
        hidden_size=128, num_heads=8, q_lora_rank=32, kv_lora_rank=32, qk_nope_head_dim=16, qk_rope_head_dim=0,
        v_head_dim=16, mla_nope=True, norm_eps=1e-5, max_position=1024,
        index_n_heads=4, index_head_dim=16, index_topk=16, indexer_types=("none", "kpool"), indexer_rope_interleave=False,
        index_kpool=4, index_kpool_compress=True, index_kpool_always_select_tail=True,
        linear_num_heads=8, linear_head_dim=16, linear_conv_kernel_dim=4, linear_lower_bound=-5.0,
        layer_types=("linear_attention", "indexed_attention"), mlp_layer_types=("dense", "sparse"),
        mhc=True, mhc_num_residual_streams=2, hc_eps=1e-5, mhc_sinkhorn_iterations=4, mhc_tau=1.0,
        mhc_post_mult_value=2.0, mhc_no_norm_weight=False, swiglu_limit=10.0, rope_theta=10000.0,
    )
    vc = VisionConfig(
        hidden_size=64, depth=1, num_heads=4, intermediate_size=128, projection_intermediate_size=128,
        out_hidden_size=128, in_channels=3, patch_size=14, temporal_patch_size=2, spatial_merge_size=2,
        rms_norm_eps=1e-5, swiglu_limit=10.0, attention_bias=True,
    )
    cfg = ModelConfig(
        num_layers=2, num_qo_heads=8, num_kv_heads=1, head_dim=32, hidden_size=128, vocab_size=64,
        intermediate_size=256, hidden_act="swiglu_clamp", rms_norm_eps=1e-5, tie_word_embeddings=False,
        rotary_config=RotaryConfig(head_dim=16, rotary_dim=0, max_position=1024, base=10000.0, scaling=None),
        num_experts=4, num_experts_per_tok=2, moe_intermediate_size=128, norm_topk_prob=True,
        model_type="glm5_next", architectures=["Glm5NextForConditionalGeneration"], moe_enabled=True,
        first_k_dense_replace=1, n_shared_experts=1, routed_scaling_factor=1.0, n_group=1, topk_group=1,
        swiglu_limit=10.0, vision_config=vc, glm5_args=g_args,
    )
    tp = ParallelGroup(1, 2, impl=SpyImpl(size=2))
    assert validate_parallel(cfg, tp) is True
    object.__setattr__(cfg, "moe_strategy", "offload")
    object.__setattr__(cfg, "decode_target", "gpu")

    with parallel_state(tp=tp, expert_shard=Interval(64, 128)), torch.device("meta"):
        model = Glm5NextForConditionalGeneration(cfg)
    specs = collect_shard_specs(model)
    # Vision tower (including Glm5NextVisionBlock and PatchMerger with has_bias=True) must stay replicated.
    assert not any(k.startswith("visual.") for k in specs)
    assert set(specs) == {
        "model.embed_tokens.weight",
        "lm_head.weight",
        "model.layers.0.self_attn.in_proj.weight",
        "model.layers.0.self_attn.f_b_proj.weight",
        "model.layers.0.self_attn.g_b_proj.weight",
        "model.layers.0.self_attn.conv1d.weight",
        "model.layers.0.self_attn.A_log",
        "model.layers.0.self_attn.dt_bias",
        "model.layers.0.self_attn.o_proj.weight",
        "model.layers.0.mlp.gate_proj.weight",
        "model.layers.0.mlp.up_proj.weight",
        "model.layers.0.mlp.down_proj.weight",
        "model.layers.1.self_attn.q_b_proj.weight",
        "model.layers.1.self_attn.kv_b_proj.weight",
        "model.layers.1.self_attn.o_proj.weight",
        "model.layers.1.mlp.shared_experts.gate_proj.weight",
        "model.layers.1.mlp.shared_experts.up_proj.weight",
        "model.layers.1.mlp.shared_experts.down_proj.weight",
    }
    assert specs["model.layers.0.self_attn.in_proj.weight"].parts is not None
    assert specs["model.layers.0.self_attn.conv1d.weight"].parts is not None
    assert model.model.layers.op_list[1].mlp.experts.expert_shard == (64, 128)


def test_register_validate_parallel_legacy_and_validators(tmp_path):
    tp2 = ParallelGroup(0, 2)
    # Legacy families without validate_parallel return False so their own weight.py TP path runs unchanged.
    legacy_cfg = SimpleNamespace(architectures=["MiniMaxM2ForCausalLM"])
    assert validate_parallel(legacy_cfg, tp2) is False

    # GGUF GLM-5.3 refuses tp > 1 early via its family validator (not shadowed by the generic fallback).
    gguf_cfg = SimpleNamespace(architectures=["Glm5NextGGUFForCausalLM"], moe_enabled=True, moe_intermediate_size=128)
    with pytest.raises(ValueError, match="GLM-5.3 GGUF"):
        validate_parallel(gguf_cfg, tp2)

    # zai-org FP8 dense GLM-5.3 checkpoint is refused early before GPU allocation.
    ckpt = tmp_path / "glm5_fp8_dense"
    ckpt.mkdir()
    (ckpt / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": {"model.language_model.layers.0.self_attn.q_b_proj.weight_scale_inv": "s0.safetensors"}})
    )
    glm_cfg = SimpleNamespace(
        architectures=["Glm5NextForConditionalGeneration"],
        moe_enabled=True,
        moe_intermediate_size=128,
        n_shared_experts=1,
        intermediate_size=256,
        vocab_size=64,
        glm5_args=SimpleNamespace(num_heads=8, linear_num_heads=8),
    )
    with pytest.raises(ValueError, match="bf16 dense weights"):
        validate_parallel(glm_cfg, tp2, model_path=str(ckpt))


def _rccl_engine_rank(rank, rendezvous):
    from freetoken.engine.engine import Engine

    torch.cuda.set_device(rank)
    tp = ParallelGroup(rank, 2)
    config = SimpleNamespace(tp_info=tp, use_pynccl=True, distributed_timeout=30,
                             distributed_addr=rendezvous, max_forward_len=1, model_config=SimpleNamespace(hidden_size=8))
    try:
        with parallel_state(tp=tp):
            cpu_group = Engine._init_communication(SimpleNamespace(dtype=torch.bfloat16, device=torch.device("cuda", rank)), config)
            value = torch.tensor([rank + 1.0], device=f"cuda:{rank}")
            assert tp.all_reduce(value).item() == 3
            assert tp.all_gather(value).tolist() == [3, 3]
            count = torch.tensor([1])
            torch.distributed.all_reduce(count, group=cpu_group)
            assert count.item() == 2
    finally:
        if torch.distributed.is_initialized():
            torch.distributed.destroy_process_group()


@pytest.mark.slow
@pytest.mark.skipif(torch.version.hip is None or torch.cuda.device_count() < 2, reason="needs two ROCm GPUs")
def test_engine_routes_gpu_and_cpu_collectives_on_rocm(tmp_path):
    torch.multiprocessing.spawn(_rccl_engine_rank, args=(f"file://{tmp_path}/rdzv",), nprocs=2)


def test_is_full_nvlink(monkeypatch):
    from freetoken import gpu_select

    assert gpu_select.is_full_nvlink(["GPU-0"]) is True
    assert gpu_select.is_full_nvlink(["GPU-0", None]) is False
    assert gpu_select.is_full_nvlink(["GPU-0", "GPU-0"]) is False

    monkeypatch.setattr(gpu_select, "_load_nvml", lambda: None)
    assert gpu_select.is_full_nvlink(["GPU-0", "GPU-1"]) is False

    class _FakeNVML:
        def __init__(self, p2p_map, *, init_rc=0, uuid_rc=0, p2p_rc=0, use_v2=True):
            self.p2p_map = p2p_map
            self.init_rc = init_rc
            self.uuid_rc = uuid_rc
            self.p2p_rc = p2p_rc
            self.shutdown_calls = 0
            self.init_v2_calls = 0
            self.init_v1_calls = 0
            if use_v2:
                self.nvmlInit_v2 = self._init_v2

        def _init_v2(self):
            self.init_v2_calls += 1
            return self.init_rc

        def nvmlInit(self):
            self.init_v1_calls += 1
            return self.init_rc

        def nvmlShutdown(self):
            self.shutdown_calls += 1
            return 0

        def nvmlDeviceGetHandleByUUID(self, uuid_ptr, out_ptr):
            if self.uuid_rc != 0:
                return self.uuid_rc
            idx = int(uuid_ptr.value.decode().split("-")[-1]) + 1
            out_ptr._obj.value = idx
            return 0

        def nvmlDeviceGetP2PStatus(self, h1, h2, cap, status_ptr):
            assert cap.value == 2
            if self.p2p_rc != 0:
                return self.p2p_rc
            status_ptr._obj.value = self.p2p_map[(h1.value, h2.value)]
            return 0

    full = _FakeNVML({(1, 2): 0, (1, 3): 0, (2, 3): 0})
    monkeypatch.setattr(gpu_select, "_load_nvml", lambda: full)
    assert gpu_select.is_full_nvlink(["GPU-0", "GPU-1", "GPU-2"]) is True
    assert full.init_v2_calls == 1 and full.init_v1_calls == 0
    assert full.shutdown_calls == 1

    v1_only = _FakeNVML({(1, 2): 0}, use_v2=False)
    monkeypatch.setattr(gpu_select, "_load_nvml", lambda: v1_only)
    assert gpu_select.is_full_nvlink(["GPU-0", "GPU-1"]) is True
    assert v1_only.init_v1_calls == 1 and v1_only.shutdown_calls == 1

    partial = _FakeNVML({(1, 2): 0, (1, 3): 5, (2, 3): 0})
    monkeypatch.setattr(gpu_select, "_load_nvml", lambda: partial)
    assert gpu_select.is_full_nvlink(["GPU-0", "GPU-1", "GPU-2"]) is False
    assert partial.shutdown_calls == 1

    init_fail = _FakeNVML({(1, 2): 0}, init_rc=1)
    monkeypatch.setattr(gpu_select, "_load_nvml", lambda: init_fail)
    assert gpu_select.is_full_nvlink(["GPU-0", "GPU-1"]) is False
    assert init_fail.shutdown_calls == 0

    bad_uuid = _FakeNVML({(1, 2): 0}, uuid_rc=6)
    monkeypatch.setattr(gpu_select, "_load_nvml", lambda: bad_uuid)
    assert gpu_select.is_full_nvlink(["GPU-0", "GPU-1"]) is False
    assert bad_uuid.shutdown_calls == 1

    p2p_err = _FakeNVML({(1, 2): 0}, p2p_rc=3)
    monkeypatch.setattr(gpu_select, "_load_nvml", lambda: p2p_err)
    assert gpu_select.is_full_nvlink(["GPU-0", "GPU-1"]) is False
    assert p2p_err.shutdown_calls == 1


@pytest.mark.parametrize(
    "nvlink,override,max_buf,expected_bytes",
    [
        (False, None, 1024**3, 0),
        (True, None, 1024**3, 4096),
        (False, True, 1024**3, 4096),
        (True, False, 1024**3, 0),
        (True, None, 0, 0),
    ],
)
def test_init_pynccl_symmetric_window_gating(monkeypatch, nvlink, override, max_buf, expected_bytes):
    from freetoken import gpu_select
    from freetoken.env import ENV
    from freetoken.kernel import pynccl

    captured = []

    class _FakeWrapper:
        def __init__(self, rank, size, max_bytes, uid):
            captured.append((rank, size, max_bytes, uid))

    fake_host = SimpleNamespace(load_nccl=lambda: None, create_nccl_uid=lambda: b"uid")
    monkeypatch.setattr(pynccl, "_get_pynccl_wrapper_cls", lambda: _FakeWrapper)
    monkeypatch.setattr(pynccl, "host", lambda: fake_host)
    monkeypatch.setattr(ENV.PYNCCL_SYMMETRIC, "value", override)
    monkeypatch.setattr(ENV.PYNCCL_MAX_BUFFER_SIZE, "value", max_buf)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(gpu_select, "gpu_identity", lambda idx: {"uuid": f"GPU-{idx}"})
    monkeypatch.setattr(gpu_select, "is_full_nvlink", lambda uuids: nvlink)

    gather_calls = 0

    def _fake_all_gather(out, obj, group=None):
        nonlocal gather_calls
        gather_calls += 1
        out[:] = ["GPU-0", "GPU-1"]

    bcast_state = {}

    def _fake_bcast(payload, src=0, group=None):
        if payload[0] is not None:
            bcast_state["payload"] = list(payload)
        else:
            payload[:] = bcast_state["payload"]

    monkeypatch.setattr(torch.distributed, "all_gather_object", _fake_all_gather)
    monkeypatch.setattr(torch.distributed, "broadcast_object_list", _fake_bcast)

    pynccl.init_pynccl(tp_rank=0, tp_size=2, tp_cpu_group=None, max_size_bytes=4096)
    pynccl.init_pynccl(tp_rank=1, tp_size=2, tp_cpu_group=None, max_size_bytes=4096)
    assert gather_calls == 2
    assert captured == [(0, 2, expected_bytes, b"uid"), (1, 2, expected_bytes, b"uid")]


def test_init_pynccl_broadcasts_rank0_effective_size_even_with_per_rank_mismatch(monkeypatch):
    from freetoken import gpu_select
    from freetoken.env import ENV
    from freetoken.kernel import pynccl

    captured = []

    class _FakeWrapper:
        def __init__(self, rank, size, max_bytes, uid):
            captured.append((rank, size, max_bytes, uid))

    fake_host = SimpleNamespace(load_nccl=lambda: None, create_nccl_uid=lambda: b"uid")
    monkeypatch.setattr(pynccl, "_get_pynccl_wrapper_cls", lambda: _FakeWrapper)
    monkeypatch.setattr(pynccl, "host", lambda: fake_host)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(gpu_select, "gpu_identity", lambda idx: {"uuid": f"GPU-{idx}"})
    monkeypatch.setattr(gpu_select, "is_full_nvlink", lambda uuids: False)

    gather_calls = 0

    def _fake_all_gather(out, obj, group=None):
        nonlocal gather_calls
        gather_calls += 1
        out[:] = ["GPU-0", "GPU-1"]

    bcast_state = {}

    def _fake_bcast(payload, src=0, group=None):
        if payload[0] is not None:
            bcast_state["payload"] = list(payload)
        else:
            payload[:] = bcast_state["payload"]

    monkeypatch.setattr(torch.distributed, "all_gather_object", _fake_all_gather)
    monkeypatch.setattr(torch.distributed, "broadcast_object_list", _fake_bcast)

    # Rank 0 forces symmetric on with 4096 bytes; rank 1 has MAX_BUFFER_SIZE=0 and no override.
    # Both ranks must still enter all_gather_object and receive rank 0's final effective size.
    monkeypatch.setattr(ENV.PYNCCL_SYMMETRIC, "value", True)
    monkeypatch.setattr(ENV.PYNCCL_MAX_BUFFER_SIZE, "value", 1024**3)
    pynccl.init_pynccl(tp_rank=0, tp_size=2, tp_cpu_group=None, max_size_bytes=4096)

    monkeypatch.setattr(ENV.PYNCCL_SYMMETRIC, "value", None)
    monkeypatch.setattr(ENV.PYNCCL_MAX_BUFFER_SIZE, "value", 0)
    pynccl.init_pynccl(tp_rank=1, tp_size=2, tp_cpu_group=None, max_size_bytes=4096)

    assert gather_calls == 2
    assert captured == [(0, 2, 4096, b"uid"), (1, 2, 4096, b"uid")]


def test_gqa_head_replication_and_row_parallel_bias_parity():
    from freetoken.layers import LinearOProj, LinearQKVMerged

    # Head-replicated parts: 2 KV heads across 4 ranks -> [0, 0, 1, 1]
    kv = torch.arange(24, dtype=torch.float32).view(4, 6)
    for rank in range(4):
        assert torch.equal(ShardSpec(0, (ShardPart(4, max_ways=2),)).slice(kv, rank, 4), kv[:2] if rank < 2 else kv[2:])

    # LinearQKVMerged (with bias) shards Q 4 ways and replicates 2 KV heads across 4 ranks
    g = torch.Generator().manual_seed(19)
    H, D, NQ, NKV = 8, 4, 4, 2
    wq, wk, wv = torch.randn(NQ * D, H, generator=g), torch.randn(NKV * D, H, generator=g), torch.randn(NKV * D, H, generator=g)
    bq, bk, bv = torch.randn(NQ * D, generator=g), torch.randn(NKV * D, generator=g), torch.randn(NKV * D, generator=g)
    full_w, full_b = torch.cat([wq, wk, wv], 0), torch.cat([bq, bk, bv], 0)
    for tp_size in (2, 4):
        for rank in range(tp_size):
            tp = ParallelGroup(rank, tp_size)
            with parallel_state(tp=tp):
                qkv = LinearQKVMerged(H, D, NQ, NKV, has_bias=True)
                k_sep = LinearColParallel(H, NKV * D, has_bias=True, num_heads=NKV)
            # ShardSpecs express layer geometry only and do not bake in tp_size
            assert collect_shard_specs(qkv)["weight"] == ShardSpec(
                0, (ShardPart(NQ * D), ShardPart(NKV * D, max_ways=NKV), ShardPart(NKV * D, max_ways=NKV))
            )
            assert collect_shard_specs(k_sep)["weight"] == ShardSpec(0, (ShardPart(NKV * D, max_ways=NKV),))
            sh = dict(shard_weights(qkv, [("weight", full_w), ("bias", full_b)], tp))
            k_idx = rank * min(NKV, tp_size) // tp_size
            k_step = (NKV * D) // min(NKV, tp_size)
            want_k_w = wk[k_idx * k_step : (k_idx + 1) * k_step]
            want_v_w = wv[k_idx * k_step : (k_idx + 1) * k_step]
            want_k_b = bk[k_idx * k_step : (k_idx + 1) * k_step]
            want_v_b = bv[k_idx * k_step : (k_idx + 1) * k_step]
            assert torch.equal(sh["weight"], torch.cat([wq.chunk(tp_size)[rank], want_k_w, want_v_w], 0))
            assert torch.equal(sh["bias"], torch.cat([bq.chunk(tp_size)[rank], want_k_b, want_v_b], 0))
            sh_sep = dict(shard_weights(k_sep, [("weight", wk), ("bias", bk)], tp))
            assert torch.equal(sh_sep["weight"], want_k_w)
            assert torch.equal(sh_sep["bias"], want_k_b)

    # LinearOProj with bias adds bias once (rank 0 keeps bias, other ranks zero it)
    x = torch.randn(3, 16, generator=g)
    wo, bo = torch.randn(8, 16, generator=g), torch.randn(8, generator=g)
    ref_y = torch.nn.functional.linear(x, wo, bo)
    partials = []
    for rank in range(2):
        tp = ParallelGroup(rank, 2)
        with parallel_state(tp=tp):
            op = LinearOProj(16, 8, has_bias=True)
        sh = dict(shard_weights(op, [("weight", wo), ("bias", bo)], tp))
        assert (rank == 0 and torch.equal(sh["bias"], bo)) or (rank > 0 and torch.equal(sh["bias"], torch.zeros_like(bo)))
        op.load_state_dict(sh)
        partials.append(op.quant_method.apply(op, x.chunk(2, dim=-1)[rank]))
    torch.testing.assert_close(partials[0] + partials[1], ref_y, rtol=1e-5, atol=1e-5)


def test_gqa_families_validate_and_meta_shard_specs(tmp_path):
    from freetoken.checkpoint.ftw import INDEX_NAME
    from freetoken.layers import rotary
    from freetoken.models.config import FullAttentionGroupConfig, ModelConfig, RotaryConfig, SWAAttentionGroupConfig
    from freetoken.models.flint.attention import FlintAttention
    from freetoken.models.gemma4.attention import Gemma4Attention
    from freetoken.models.gemma4.config import Gemma4EArgs
    from freetoken.models.glm4_moe import Glm4MoeForCausalLM
    from freetoken.models.gpt_oss.attention import GptOssAttention
    from freetoken.models.muse_glimmer.attention import MuseGlimmerAttention
    from freetoken.models.qwen3_vl import Qwen3VLForConditionalGeneration, VisionConfig as QwenVLVisionConfig

    rc = RotaryConfig(head_dim=64, rotary_dim=64, max_position=256, base=10000.0, scaling=None)
    tp2, tp4 = ParallelGroup(0, 2), ParallelGroup(0, 4)

    # Shared GQA validator accepts valid geometries (including KV head replication at tp=4) and rejects bad splits/FTW/GGUF
    glm_cfg = ModelConfig(
        num_layers=2, num_qo_heads=8, num_kv_heads=2, head_dim=64, hidden_size=64, vocab_size=128,
        intermediate_size=128, hidden_act="silu", rms_norm_eps=1e-5, tie_word_embeddings=False,
        rotary_config=rc, num_experts=4, num_experts_per_tok=2, moe_intermediate_size=64,
        norm_topk_prob=True, model_type="glm4_moe", architectures=["Glm4MoeForCausalLM"],
        moe_enabled=True, first_k_dense_replace=1, n_shared_experts=1, has_attn_bias=True, use_qk_norm=True,
    )
    assert validate_parallel(glm_cfg, tp2) is True
    assert validate_parallel(glm_cfg, tp4) is True
    with pytest.raises(ValueError, match="query heads"):
        validate_parallel(glm_cfg, ParallelGroup(0, 3))
    # GLM-4 MoE always constructs max(1, n_shared_experts) shared expert width even when n_shared_experts=0
    glm_default_shared = ModelConfig(
        num_layers=2, num_qo_heads=8, num_kv_heads=2, head_dim=64, hidden_size=64, vocab_size=128,
        intermediate_size=128, hidden_act="silu", rms_norm_eps=1e-5, tie_word_embeddings=False,
        rotary_config=rc, num_experts=4, num_experts_per_tok=2, moe_intermediate_size=66,
        norm_topk_prob=True, model_type="glm4_moe", architectures=["Glm4MoeForCausalLM"],
        moe_enabled=True, first_k_dense_replace=0, n_shared_experts=0,
    )
    with pytest.raises(ValueError, match="66-wide shared expert"):
        validate_parallel(glm_default_shared, tp4)
    # Flint checks its own shared_expert_intermediate_size
    flint_bad_shared = ModelConfig(
        num_layers=2, num_qo_heads=8, num_kv_heads=2, head_dim=64, hidden_size=64, vocab_size=128,
        intermediate_size=128, hidden_act="silu", rms_norm_eps=1e-5, tie_word_embeddings=False,
        rotary_config=rc, num_experts=4, num_experts_per_tok=2, moe_intermediate_size=64,
        norm_topk_prob=True, model_type="flint", architectures=["FlintForCausalLM"],
        moe_enabled=True, first_k_dense_replace=1, shared_expert_intermediate_size=66,
    )
    with pytest.raises(ValueError, match="66-wide shared expert"):
        validate_parallel(flint_bad_shared, tp4)
    # Gemma-4 MoE checkpoints set model_type="gemma4_text" from text_config and still build shared_mlp(intermediate_size)
    gemma_moe_bad = ModelConfig(
        num_layers=2, num_qo_heads=8, num_kv_heads=2, head_dim=64, hidden_size=64, vocab_size=128,
        intermediate_size=66, hidden_act="gelu_tanh", rms_norm_eps=1e-5, tie_word_embeddings=True,
        rotary_config=rc, num_experts=4, num_experts_per_tok=2, moe_intermediate_size=64,
        norm_topk_prob=True, model_type="gemma4_text", architectures=["Gemma4ForConditionalGeneration"],
        moe_enabled=True,
    )
    with pytest.raises(ValueError, match="66-wide MLP"):
        validate_parallel(gemma_moe_bad, tp4)
    gemma_e_bad = ModelConfig(
        num_layers=2, num_qo_heads=8, num_kv_heads=2, head_dim=64, hidden_size=64, vocab_size=128,
        intermediate_size=128, hidden_act="gelu_tanh", rms_norm_eps=1e-5, tie_word_embeddings=True,
        rotary_config=rc, num_experts=0, num_experts_per_tok=0, moe_intermediate_size=0,
        norm_topk_prob=False, model_type="gemma4_text", architectures=["Gemma4ForCausalLM"],
        gemma4_e_args=Gemma4EArgs(per_layer_hidden_size=32, per_layer_vocab_size=66, first_kv_shared_layer=1, kv_shared_intermediate_size=128),
    )
    with pytest.raises(ValueError, match="66-token per-layer vocab"):
        validate_parallel(gemma_e_bad, tp4)
    ftw = tmp_path / "bad.ftw"
    ftw.mkdir()
    (ftw / INDEX_NAME).write_text("{}")
    with pytest.raises(ValueError, match="FTW checkpoint"):
        validate_parallel(glm_cfg, tp2, model_path=str(ftw))
    with pytest.raises(ValueError, match="GGUF"):
        validate_parallel(SimpleNamespace(architectures=["LlamaGGUFForCausalLM"]), tp2)

    saved = rotary._ROPE_DEVICE
    rotary.set_rope_device(torch.device("cpu"))
    rotary.get_rope.cache_clear()
    try:
        # GLM-4 MoE: separate q/k/v_proj (with KV replication at tp=4) + dense/shared MLP + expert_shard
        with parallel_state(tp=tp4, expert_shard=Interval(0, 16)), torch.device("meta"):
            glm = Glm4MoeForCausalLM(glm_cfg)
        specs = collect_shard_specs(glm)
        assert specs["model.layers.0.self_attn.k_proj.weight"] == ShardSpec(0, (ShardPart(128, max_ways=2),))
        assert specs["model.layers.0.self_attn.k_proj.bias"] == ShardSpec(0, (ShardPart(128, max_ways=2),))
        assert "model.layers.0.self_attn.q_norm.weight" not in specs
        assert "model.layers.1.mlp.gate.weight" not in specs
        assert glm.model.layers.op_list[1].mlp.experts.expert_shard == (0, 16)

        # Qwen3-VL: vision tower stays completely replicated while text tower shards
        vc = QwenVLVisionConfig(
            depth=1, hidden_size=64, num_heads=4, intermediate_size=128, out_hidden_size=64,
            in_channels=3, patch_size=14, temporal_patch_size=2, spatial_merge_size=2,
            num_position_embeddings=16, deepstack_visual_indexes=(),
        )
        vl_cfg = ModelConfig(
            num_layers=1, num_qo_heads=8, num_kv_heads=2, head_dim=64, hidden_size=64, vocab_size=128,
            intermediate_size=128, hidden_act="silu", rms_norm_eps=1e-5, tie_word_embeddings=False,
            rotary_config=rc, num_experts=0, num_experts_per_tok=0, moe_intermediate_size=0,
            norm_topk_prob=False, model_type="qwen3_vl", architectures=["Qwen3VLForConditionalGeneration"],
            vision_config=vc,
        )
        assert validate_parallel(vl_cfg, tp4) is True
        with parallel_state(tp=tp4), torch.device("meta"):
            vl = Qwen3VLForConditionalGeneration(vl_cfg)
        vl_specs = collect_shard_specs(vl)
        assert not any(k.startswith("visual.") for k in vl_specs)
        assert vl_specs["model.layers.0.self_attn.qkv_proj.weight"] == ShardSpec(
            0, (ShardPart(512), ShardPart(128, max_ways=2), ShardPart(128, max_ways=2))
        )

        # Flint, gpt-oss, Muse-Glimmer, and Gemma-4 attention ShardSpecs
        swa_full = (
            SWAAttentionGroupConfig(name="swa", layer_ids=(0,), num_kv_heads=2, head_dim=64, rotary_config=rc, sliding_window=64),
            FullAttentionGroupConfig(name="full", layer_ids=(1,), num_kv_heads=2, head_dim=64, rotary_config=rc),
        )
        common = dict(
            num_layers=2, num_qo_heads=8, num_kv_heads=2, head_dim=64, hidden_size=64, vocab_size=128,
            intermediate_size=128, hidden_act="silu", rms_norm_eps=1e-5, tie_word_embeddings=False,
            rotary_config=rc, num_experts=0, num_experts_per_tok=0, moe_intermediate_size=0,
            norm_topk_prob=False, attention_groups=swa_full, has_attn_bias=True,
        )
        with parallel_state(tp=tp4), torch.device("meta"):
            flint = FlintAttention(ModelConfig(**common, model_type="flint", architectures=["FlintForCausalLM"]), 0)
            gptoss = GptOssAttention(ModelConfig(**common, model_type="gpt_oss", architectures=["GptOssForCausalLM"]), 0)
            muse = MuseGlimmerAttention(ModelConfig(**common, model_type="muse_glimmer", architectures=["MuseGlimmerForConditionalGeneration"]), 0)
            gemma = Gemma4Attention(ModelConfig(**common, model_type="gemma4", architectures=["Gemma4ForCausalLM"]), 0)
        assert collect_shard_specs(flint)["softmax_offset"] == ShardSpec(0)
        gpt_specs = collect_shard_specs(gptoss)
        assert gpt_specs["sinks"] == ShardSpec(0) and gpt_specs["o_proj.bias"] == ShardSpec(once=True)
        assert "gate_proj.weight" in collect_shard_specs(muse)
        assert collect_shard_specs(gemma)["qkv_proj.weight"] == ShardSpec(
            0, (ShardPart(512), ShardPart(128, max_ways=2), ShardPart(128, max_ways=2))
        )
    finally:
        rotary.set_rope_device(saved)
        rotary.get_rope.cache_clear()


def _run_gqa_nccl_rank(rank: int, world_size: int, rendezvous: str, weights_path: str, out_path: str):
    from datetime import timedelta

    import torch.distributed as dist
    from freetoken.attention import create_attention_backend
    from freetoken.core import Batch, Context, Req, SamplingParams, set_global_ctx
    from freetoken.distributed import ParallelState, TorchDistributedImpl, destroy_parallel_state, set_parallel_state, set_tp_info
    from freetoken.kvcache import create_kvcache_pool
    from freetoken.layers import set_rope_device
    from freetoken.models.config import ModelConfig, RotaryConfig
    from freetoken.models.qwen2 import Qwen2ForCausalLM
    from freetoken.utils import torch_dtype

    torch.cuda.set_device(rank)
    device = torch.device(f"cuda:{rank}")
    dist.init_process_group("nccl", init_method=rendezvous, rank=rank, world_size=world_size, timeout=timedelta(seconds=120))
    set_tp_info(rank=rank, size=world_size)
    tp = ParallelGroup(rank, world_size, impl=TorchDistributedImpl(group=None))
    set_parallel_state(ParallelState(tp=tp))
    set_rope_device(device)
    try:
        rc = RotaryConfig(head_dim=64, rotary_dim=64, max_position=128, base=10000.0, scaling=None)
        cfg = ModelConfig(
            num_layers=2, num_qo_heads=8, num_kv_heads=2, head_dim=64, hidden_size=256, vocab_size=256,
            intermediate_size=256, hidden_act="silu", rms_norm_eps=1e-6, tie_word_embeddings=False,
            rotary_config=rc, num_experts=0, num_experts_per_tok=0, moe_intermediate_size=0,
            norm_topk_prob=False, model_type="qwen2", architectures=["Qwen2ForCausalLM"],
        )
        assert validate_parallel(cfg, tp) is True
        with torch.device("meta"), torch_dtype(torch.bfloat16):
            model = Qwen2ForCausalLM(cfg)
        raw = {k: v.to(device) for k, v in torch.load(weights_path).items()}
        model.load_state_dict(dict(shard_weights(model, raw.items(), tp)))

        ctx = Context(page_size=1)
        ctx.kv_cache = create_kvcache_pool(cfg, num_pages=64, page_size=1, dtype=torch.bfloat16, device=device)
        ctx.page_table = torch.full((4, 64), -1, dtype=torch.int32, device=device)
        ctx.page_table[0] = torch.arange(64, dtype=torch.int32, device=device)
        set_global_ctx(ctx)
        ctx.attn_backend = create_attention_backend("triton", cfg)

        torch.manual_seed(3)
        prompt = torch.randint(0, cfg.vocab_size, (12,)).tolist()
        req = Req(input_ids=torch.tensor(prompt, dtype=torch.int32), table_idx=0, cached_len=0, output_len=3, uid=1, sampling_params=SamplingParams(temperature=0.0), cache_handle=None)
        batch = Batch(reqs=[req], phase="prefill")
        batch.padded_reqs = batch.reqs
        batch.input_ids = torch.tensor(prompt, dtype=torch.int32, device=device)
        batch.positions = torch.arange(len(prompt), dtype=torch.int32, device=device)
        batch.out_loc = torch.arange(len(prompt), dtype=torch.int32, device=device)
        ctx.attn_backend.prepare_metadata(batch)
        with torch.inference_mode(), ctx.forward_batch(batch):
            prefill = model.forward().float().cpu()
        req.complete_one()

        decode, tok = [], int(prefill[-1].argmax().item())
        for step in range(3):
            req.append_host(torch.tensor([tok], dtype=torch.int32))
            b = Batch(reqs=[req], phase="decode")
            b.padded_reqs = b.reqs
            b.input_ids = torch.tensor([tok], dtype=torch.int32, device=device)
            b.positions = torch.tensor([len(prompt) + step], dtype=torch.int32, device=device)
            b.out_loc = torch.tensor([len(prompt) + step], dtype=torch.int32, device=device)
            ctx.attn_backend.prepare_metadata(b)
            with torch.inference_mode(), ctx.forward_batch(b):
                logits = model.forward().float().cpu()
            decode.append(logits)
            tok = int(logits[-1].argmax().item())
            req.complete_one()
        if rank == 0:
            torch.save({"prefill": prefill, "decode": torch.cat(decode, 0)}, out_path)
    finally:
        destroy_parallel_state()
        dist.destroy_process_group()


@pytest.mark.parametrize("world_size", [
    pytest.param(n, marks=pytest.mark.skipif(torch.cuda.device_count() < n, reason=f"needs {n} GPUs"))
    for n in (2, 4)
])
def test_gqa_nccl_split_and_replicated_kv_matches_one_gpu(tmp_path, world_size):
    """2-layer Qwen2 (QKV bias, 2 KV heads): world_size=2 splits KV heads, world_size=4 replicates them."""
    import torch.multiprocessing as mp
    from freetoken.layers import set_rope_device
    from freetoken.models.config import ModelConfig, RotaryConfig
    from freetoken.models.qwen2 import Qwen2ForCausalLM
    from freetoken.utils import torch_dtype

    rc = RotaryConfig(head_dim=64, rotary_dim=64, max_position=128, base=10000.0, scaling=None)
    cfg = ModelConfig(
        num_layers=2, num_qo_heads=8, num_kv_heads=2, head_dim=64, hidden_size=256, vocab_size=256,
        intermediate_size=256, hidden_act="silu", rms_norm_eps=1e-6, tie_word_embeddings=False,
        rotary_config=rc, num_experts=0, num_experts_per_tok=0, moe_intermediate_size=0,
        norm_topk_prob=False, model_type="qwen2", architectures=["Qwen2ForCausalLM"],
    )
    set_rope_device(torch.device("cpu"))
    with parallel_state(tp=SINGLE_GROUP), torch.device("meta"), torch_dtype(torch.bfloat16):
        meta = Qwen2ForCausalLM(cfg)
    gen = torch.Generator().manual_seed(5)
    full = {
        k: (torch.ones(v.shape, dtype=v.dtype) if "norm" in k else (torch.randn(v.shape, generator=gen) * 0.05).to(v.dtype))
        for k, v in meta.state_dict().items()
    }
    w_path = str(tmp_path / "weights.pt")
    torch.save(full, w_path)
    one_out, multi_out = str(tmp_path / "tp1.pt"), str(tmp_path / f"tp{world_size}.pt")
    mp.spawn(_run_gqa_nccl_rank, args=(1, f"file://{tmp_path}/r1", w_path, one_out), nprocs=1, join=True)
    mp.spawn(_run_gqa_nccl_rank, args=(world_size, f"file://{tmp_path}/r{world_size}", w_path, multi_out), nprocs=world_size, join=True)
    ref, got = torch.load(one_out), torch.load(multi_out)
    for phase in ("prefill", "decode"):
        diff = (got[phase] - ref[phase]).abs().max().item()
        scale = ref[phase].abs().max().item() + 1e-8
        assert diff / scale < 3e-2, f"{phase}: diff {diff} vs scale {scale}"
        assert torch.equal(got[phase].argmax(-1), ref[phase].argmax(-1)), f"{phase}: argmax mismatch"
