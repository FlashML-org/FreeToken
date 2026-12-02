"""Unit tests for concrete ParallelPlan, group-scoped Comm handles, and Option B meta-model ShardSpecs."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from types import SimpleNamespace

import pytest
import torch
from freetoken.distributed import DistributedInfo, NoOpComm
from freetoken.distributed.plan import (
    AxisShard,
    ExpertGroup,
    ParallelArgs,
    ParallelPlan,
    SegmentedShard,
    collect_shard_specs,
)
from freetoken.layers import (
    BaseOP,
    LinearColParallel,
    LinearColParallelMerged,
    LinearOProj,
    LinearReplicated,
    LinearRowParallel,
    ParallelLMHead,
    VocabParallelEmbedding,
)
from freetoken.layers.quantization import (
    QuantConfig,
    QuantScheme,
)
from freetoken.layers.quantization.scheme import (
    fp8_block_scheme,
    fp8_tensor_scheme,
    gguf_scheme,
    mxfp8_scheme,
    nvfp4_scheme,
)
from freetoken.models.register import build_parallel_plan


class _FixedSchemeConfig(QuantConfig):
    dialect = "test"
    STORAGE = {}

    def __init__(self, scheme: QuantScheme):
        super().__init__()
        self._scheme = scheme

    def scheme_for_name(self, name: str) -> QuantScheme | None:
        return self._scheme


@dataclass
class SpyComm:
    rank: int
    size: int
    scale: float = 1.0
    reduce_calls: list[torch.Tensor] = field(default_factory=list)
    gather_calls: list[torch.Tensor] = field(default_factory=list)

    def all_reduce(self, x: torch.Tensor) -> torch.Tensor:
        self.reduce_calls.append(x.clone())
        return x * self.scale

    def all_gather(self, x: torch.Tensor) -> torch.Tensor:
        self.gather_calls.append(x.clone())
        return x.repeat(self.size, *([1] * (x.dim() - 1)))


def test_noop_comm_is_identity():
    comm = NoOpComm()
    assert (comm.rank, comm.size) == (0, 1)
    x = torch.randn(3, 4)
    assert comm.all_reduce(x) is x
    assert comm.all_gather(x) is x


def test_parallel_plan_attach_comms_validates_geometry():
    plan = ParallelPlan(ParallelArgs(1, 2), DistributedInfo(1, 2), experts=ExpertGroup(2, 512))
    comm = SpyComm(rank=1, size=2)
    plan.attach_comms(dense=comm, experts=comm)
    assert plan.dense_comm is comm and plan.expert_comm is comm

    with pytest.raises(ValueError, match="dense comm"):
        plan.attach_comms(dense=SpyComm(rank=0, size=2))
    with pytest.raises(ValueError, match="expert comm"):
        plan.attach_comms(experts=SpyComm(rank=1, size=4))


def test_finish_moe_fuses_only_when_groups_match():
    routed = torch.tensor([1.0, 2.0])
    shared = torch.tensor([10.0, 20.0])

    # Same comm (standard TP + ETP): one fused all_reduce on routed + shared.
    shared_comm = SpyComm(rank=0, size=2, scale=2.0)
    plan_same = ParallelPlan(ParallelArgs(0, 2), DistributedInfo(0, 2), experts=ExpertGroup(2, 64))
    plan_same.attach_comms(dense=shared_comm, experts=shared_comm)
    out_same = plan_same.finish_moe(routed, shared)
    assert len(shared_comm.reduce_calls) == 1
    assert torch.equal(shared_comm.reduce_calls[0], routed + shared)
    assert torch.equal(out_same, 2.0 * (routed + shared))

    # DP-Attention + TP/EP-MoE: dense_comm is NoOpComm, expert_comm reduces routed ONLY.
    exp_comm = SpyComm(rank=0, size=2, scale=2.0)
    plan_dp = ParallelPlan(ParallelArgs(0, 2), DistributedInfo(0, 1), experts=ExpertGroup(2, 64))
    plan_dp.attach_comms(experts=exp_comm)
    out_dp = plan_dp.finish_moe(routed, shared)
    assert len(exp_comm.reduce_calls) == 1
    assert torch.equal(exp_comm.reduce_calls[0], routed)
    # shared is added once (NOT multiplied by 2).
    assert torch.equal(out_dp, 2.0 * routed + shared)

    # Distinct non-noop groups: each reduces on its own comm.
    dense_c = SpyComm(rank=0, size=2, scale=3.0)
    exp_c = SpyComm(rank=0, size=4, scale=5.0)
    plan_split = ParallelPlan(ParallelArgs(0, 2), DistributedInfo(0, 2), experts=ExpertGroup(4, 64))
    plan_split.attach_comms(dense=dense_c, experts=exp_c)
    out_split = plan_split.finish_moe(routed, shared)
    assert len(dense_c.reduce_calls) == 1 and len(exp_c.reduce_calls) == 1
    assert torch.equal(out_split, 5.0 * routed + 3.0 * shared)

    # shared=None reduces routed alone.
    out_routed = plan_split.finish_moe(routed, None)
    assert len(exp_c.reduce_calls) == 2 and len(dense_c.reduce_calls) == 1
    assert torch.equal(out_routed, 5.0 * routed)


def test_axis_and_segmented_shard_specs():
    t = torch.arange(24, dtype=torch.float32).view(6, 4)
    assert AxisShard(0).slice(t, DistributedInfo(0, 1)) is t
    s0 = AxisShard(0).slice(t, DistributedInfo(0, 2))
    s1 = AxisShard(0).slice(t, DistributedInfo(1, 2))
    assert torch.equal(torch.cat([s0, s1], dim=0), t)
    assert s0.untyped_storage().data_ptr() != t.untyped_storage().data_ptr()

    seg = SegmentedShard(0, ((2, True), (2, True), (2, False)))
    r0 = seg.slice(t, DistributedInfo(0, 2))
    r1 = seg.slice(t, DistributedInfo(1, 2))
    assert torch.equal(r0, torch.cat([t[0:1], t[2:3], t[4:6]], dim=0))
    assert torch.equal(r1, torch.cat([t[1:2], t[3:4], t[4:6]], dim=0))

    with pytest.raises(ValueError, match="expected 6"):
        SegmentedShard(0, ((2, True), (4, True))).slice(t[:5], DistributedInfo(0, 2))


class _TwoLayerMLP(BaseOP):
    def __init__(self, hidden: int, inter: int, plan: ParallelPlan):
        self.up = LinearColParallel(hidden, inter, has_bias=True, tp_info=plan.dense)
        self.down = LinearRowParallel(inter, hidden, has_bias=False, tp_info=plan.dense, comm=plan.dense_comm)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down.forward(torch.relu(self.up.forward(x)))


def test_col_and_row_parallel_numerical_parity_via_shard_specs():
    g = torch.Generator().manual_seed(7)
    hidden, inter = 32, 64
    full_weights = {
        "up.weight": torch.randn(inter, hidden, generator=g),
        "up.bias": torch.randn(inter, generator=g),
        "down.weight": torch.randn(hidden, inter, generator=g),
    }
    x = torch.randn(5, hidden, generator=g)

    ref_plan = ParallelPlan.single()
    ref = _TwoLayerMLP(hidden, inter, ref_plan)
    ref.load_state_dict({k: v.clone() for k, v in full_weights.items()})
    assert collect_shard_specs(ref) == {}
    y_ref = ref.forward(x)

    partials = []
    for rank in range(2):
        plan = ParallelPlan(ParallelArgs(rank, 2), DistributedInfo(rank, 2))
        mod = _TwoLayerMLP(hidden, inter, plan)
        specs = collect_shard_specs(mod)
        assert set(specs) == {"up.weight", "up.bias", "down.weight"}
        sharded = dict(plan.shard_weights(mod, full_weights.items()))
        mod.load_state_dict(sharded)
        # dense_comm is NoOpComm on CPU, so forward returns each rank's partial sum
        partials.append(mod.forward(x))
    torch.testing.assert_close(partials[0] + partials[1], y_ref, rtol=1e-5, atol=1e-5)


def test_col_parallel_merged_all_split_and_mixed_segments():
    g = torch.Generator().manual_seed(11)
    hidden = 16
    w_a = torch.randn(8, hidden, generator=g)
    w_b = torch.randn(12, hidden, generator=g)
    w_c = torch.randn(4, hidden, generator=g)
    full = torch.cat([w_a, w_b, w_c], dim=0)

    # Default (all split): each segment cut independently per rank.
    for rank in range(2):
        plan = ParallelPlan(ParallelArgs(rank, 2), DistributedInfo(rank, 2))
        layer = LinearColParallelMerged(hidden, [8, 12], has_bias=False, tp_info=plan.dense)
        sharded = dict(plan.shard_weights(layer, [("weight", torch.cat([w_a, w_b], dim=0))]))
        want = torch.cat([w_a.chunk(2)[rank], w_b.chunk(2)[rank]], dim=0)
        assert torch.equal(sharded["weight"], want)

    # Mixed split_segments: [True, True, False] keeps w_c whole on every rank.
    for rank in range(2):
        plan = ParallelPlan(ParallelArgs(rank, 2), DistributedInfo(rank, 2))
        layer = LinearColParallelMerged(
            hidden, [8, 12, 4], has_bias=False, split_segments=[True, True, False], tp_info=plan.dense,
        )
        sharded = dict(plan.shard_weights(layer, [("weight", full)]))
        want = torch.cat([w_a.chunk(2)[rank], w_b.chunk(2)[rank], w_c], dim=0)
        assert torch.equal(sharded["weight"], want)


@pytest.mark.parametrize(
    "scheme,col_keys,row_keys",
    [
        (
            fp8_block_scheme("e8m0", block=128),
            {"weight", "weight_scale_inv"},
            {"weight", "weight_scale_inv"},
        ),
        (
            mxfp8_scheme(),
            {"weight", "weight_scale_inv"},
            {"weight", "weight_scale_inv"},
        ),
        (
            fp8_tensor_scheme("float32", input_scale=True),
            {"weight", "weight_scale"},
            {"weight"},
        ),
        (
            nvfp4_scheme(input_scale=True),
            {"weight", "weight_scale", "weight_global"},
            {"weight", "weight_scale"},
        ),
    ],
)
def test_quantized_linear_shard_specs_cover_scales_and_keep_input_scale_replicated(scheme, col_keys, row_keys):
    quant_cfg = _FixedSchemeConfig(scheme)
    tp = DistributedInfo(0, 2)
    with torch.device("meta"):
        col = LinearColParallel(256, 512, has_bias=False, quant_config=quant_cfg, prefix="col", tp_info=tp)
        row = LinearRowParallel(512, 256, has_bias=False, quant_config=quant_cfg, prefix="row", tp_info=tp)
    assert set(collect_shard_specs(col)) == col_keys
    assert set(collect_shard_specs(row)) == row_keys
    # Every declared shard spec must correspond to a real state_dict tensor.
    assert set(collect_shard_specs(col)).issubset(col.state_dict())
    assert set(collect_shard_specs(row)).issubset(row.state_dict())
    assert "input_scale" not in collect_shard_specs(col)
    assert "input_scale" not in collect_shard_specs(row)


def test_gguf_linear_refuses_tp_sharding():
    quant_cfg = _FixedSchemeConfig(gguf_scheme([8]))
    with torch.device("meta"):
        # tp=1 succeeds (replicated, no sharding needed).
        LinearColParallel(256, 256, has_bias=False, quant_config=quant_cfg, prefix="col", tp_info=DistributedInfo(0, 1))
        with pytest.raises(ValueError, match="cannot shard gguf"):
            LinearColParallel(256, 256, has_bias=False, quant_config=quant_cfg, prefix="col", tp_info=DistributedInfo(0, 2))


def test_vocab_embedding_and_tied_vs_untied_lm_head_shard_specs():
    tp = DistributedInfo(1, 2)
    comm = SpyComm(rank=1, size=2)
    with torch.device("meta"):
        embed = VocabParallelEmbedding(64, 16, tp_info=tp, comm=comm)
        head_untied = ParallelLMHead(64, 16, tie_word_embeddings=False, tp_info=tp, comm=comm)
        head_tied = ParallelLMHead(64, 16, tie_word_embeddings=True, tied_embedding=embed, tp_info=tp, comm=comm)
    assert set(collect_shard_specs(embed)) == {"weight"}
    assert set(collect_shard_specs(head_untied)) == {"weight"}
    assert collect_shard_specs(head_tied) == {}
    assert embed._comm is comm and head_untied._comm is comm and head_tied._comm is comm


def test_deepseek_v4_full_meta_model_specs_and_strict_bind():
    from freetoken.models.deepseek_v4 import DeepseekV4Args, DeepseekV4ForCausalLM, DSV4VisionConfig, model_config_from_args

    args = DeepseekV4Args(
        dim=256, n_layers=1, n_heads=8, head_dim=64, rope_head_dim=32, q_lora_rank=64, o_groups=4, o_lora_rank=128,
        moe_inter_dim=512, vocab_size=64, compress_ratios=(0,), n_routed_experts=4, n_activated_experts=2,
        vision_n_layers=1, vision_dim=64, vision_n_heads=4, vision_inter_dim=128, vision_patch_size=14,
        vision_rope_theta=10000.0, vision_downsample_ratio=2, vision_max_n_token=16, vision_min_pixels=196, vision_max_wh_ratio=2,
    )
    vc = DSV4VisionConfig(1, 64, 4, 128, 14, 10000.0, 2, 16, 196, 2, 256)
    cfg = model_config_from_args(args, max_position=1024, vision_config=vc)
    plan = build_parallel_plan(cfg, ParallelArgs(0, 2))
    assert plan is not None and plan.experts == ExpertGroup(2, 512)
    plan.place_experts(0, 256)
    comm = SpyComm(rank=0, size=2)
    plan.attach_comms(dense=comm, experts=comm)
    object.__setattr__(cfg, "parallel_plan", plan)
    object.__setattr__(cfg, "moe_strategy", "offload")
    object.__setattr__(cfg, "decode_target", "gpu")

    with torch.device("meta"):
        model = DeepseekV4ForCausalLM(cfg)
    specs = collect_shard_specs(model)
    # Vision tower stays replicated; zero visual.* keys should be sharded.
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
    plan.bind(model, None)

    # Mutating a single layer's communicator must be caught by bind().
    model.model.layers.op_list[0].attn.wo_b._comm = SpyComm(rank=0, size=2)
    with pytest.raises(ValueError, match="dense_comm"):
        plan.bind(model, None)


def test_glm5_next_multimodal_meta_model_specs_and_strict_bind():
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
    plan = build_parallel_plan(cfg, ParallelArgs(1, 2))
    assert plan is not None and plan.experts == ExpertGroup(2, 128)
    plan.place_experts(64, 128)
    comm = SpyComm(rank=1, size=2)
    plan.attach_comms(dense=comm, experts=comm)
    object.__setattr__(cfg, "parallel_plan", plan)
    object.__setattr__(cfg, "moe_strategy", "offload")
    object.__setattr__(cfg, "decode_target", "gpu")

    with torch.device("meta"):
        model = Glm5NextForConditionalGeneration(cfg)
    specs = collect_shard_specs(model)
    # Vision tower (including Glm5NextVisionBlock and PatchMerger with has_bias=True) must remain replicated.
    assert not any(k.startswith("visual.") for k in specs)
    assert set(specs) == {
        "model.embed_tokens.weight",
        "lm_head.weight",
        # layer 0: KDA + dense MLP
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
        # layer 1: MLA + sparse MoE shared_experts
        "model.layers.1.self_attn.q_b_proj.weight",
        "model.layers.1.self_attn.kv_b_proj.weight",
        "model.layers.1.self_attn.o_proj.weight",
        "model.layers.1.mlp.shared_experts.gate_proj.weight",
        "model.layers.1.mlp.shared_experts.up_proj.weight",
        "model.layers.1.mlp.shared_experts.down_proj.weight",
    }
    assert isinstance(specs["model.layers.0.self_attn.in_proj.weight"], SegmentedShard)
    assert isinstance(specs["model.layers.0.self_attn.conv1d.weight"], SegmentedShard)
    plan.bind(model, None)

    # Wrong MoE comm must be caught by bind().
    model.model.layers.op_list[1].mlp.experts._comm = SpyComm(rank=1, size=2)
    with pytest.raises(ValueError, match="expert_comm"):
        plan.bind(model, None)


def test_bind_rejects_unattached_comms_and_unsharded_model():
    plan = ParallelPlan(ParallelArgs(0, 2), DistributedInfo(0, 2))
    # dense_comm is still NoOpComm (size=1) -> rejected.
    with pytest.raises(ValueError, match="dense communicator size"):
        plan.bind(LinearReplicated(8, 8, False), None)

    plan.attach_comms(dense=SpyComm(rank=0, size=2))
    # Model with zero sharded ops -> rejected.
    with pytest.raises(ValueError, match="no layers declared ShardSpecs"):
        plan.bind(LinearReplicated(8, 8, False), None)


def test_register_build_parallel_plan_legacy_and_validators(tmp_path):
    # Legacy families without validate_parallel return None so their own weight.py TP path runs unchanged.
    legacy_cfg = SimpleNamespace(architectures=["Qwen3ForCausalLM"])
    assert build_parallel_plan(legacy_cfg, ParallelArgs(0, 2)) is None

    # GGUF GLM-5.3 refuses tp > 1 early.
    gguf_cfg = SimpleNamespace(architectures=["Glm5NextGGUFForCausalLM"], moe_enabled=True, moe_intermediate_size=128)
    with pytest.raises(ValueError, match="GGUF"):
        build_parallel_plan(gguf_cfg, ParallelArgs(0, 2))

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
        build_parallel_plan(glm_cfg, ParallelArgs(0, 2), model_path=str(ckpt))
