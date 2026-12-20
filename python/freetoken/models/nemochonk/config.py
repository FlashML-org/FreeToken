from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from freetoken.models.config import FullAttentionGroupConfig, ModelConfig, RotaryConfig


def bind_numa_worker(rank: int, gpu: int) -> None:
    """Bind the rank before it starts communication and loader threads. Honor restricted cpusets."""
    from freetoken.moe.placement import _parse_cpulist, gpu_numa_node
    from freetoken.utils import init_logger

    node = gpu_numa_node(gpu)
    if node is None:
        raise RuntimeError(f"NUMA node unknown for CUDA device {gpu} on rank {rank}")
    local = _parse_cpulist(Path(f"/sys/devices/system/node/node{node}/cpulist").read_text())
    allowed = local & os.sched_getaffinity(0)
    if not allowed:
        raise RuntimeError(f"rank {rank} cannot run on any CPU local to GPU {gpu} (node {node})")
    os.sched_setaffinity(0, allowed)
    actual = os.sched_getaffinity(0)
    if not actual or not actual <= allowed:
        raise RuntimeError(f"rank {rank} CPU affinity outside NUMA node {node}")
    init_logger(__name__).info(f"NUMA rank {rank} CUDA device {gpu} node {node} CPUs {sorted(actual)}")


@dataclass(frozen=True)
class Block:
    mixer: int
    sparse: bool
    dense: int | None
    bank: int | None


def blocks(pattern: str) -> tuple[Block, ...]:
    # The consolidated names put a routed FFN on the mixer, but a dense FFN on its own sublayer.
    result = []
    i = bank = 0
    while i < len(pattern):
        if pattern[i] not in "M*":
            raise ValueError(f"expected a mixer at sublayer {i}")
        next_kind = pattern[i + 1:i + 2]
        result.append(Block(i, pattern[i] == "*", i + 1 if next_kind == "-" else None,
                            bank if next_kind == "E" else None))
        bank += int(next_kind == "E")
        i += 2 if next_kind in ("-", "E") else 1
    return tuple(result)


@dataclass(frozen=True)
class NanoConfig(ModelConfig):
    blocks: tuple[Block, ...] = ()
    max_forget: float = 0.1
    clamp: float = 16.0
    index_topk: int = 2048
    index_eps: float = 1e-6
    context_slots: int = 8192

    @property
    def num_moe_layers(self):
        return sum(b.bank is not None for b in self.blocks)


def parse_config(hf):
    m, g, d = hf.moe, hf.gdp, hf.dsa
    wide = hf.residual["wide_residual"]
    geometry = (hf.dim, hf.vocab_size, hf.n_heads, hf.n_kv_heads, hf.head_dim, hf.hidden_dim,
                m["num_experts"], m["num_experts_per_tok"], m["expert_latent_dim"],
                m["expert_hidden_dim"], m["num_shared_experts"], g["n_qk_heads"], g["n_v_heads"],
                g["qk_head_dim"], g["v_head_dim"], g["num_householder"], g["conv_kernel_size"],
                d["n_heads"], d["head_dim"], wide["num_residuals"])
    if geometry != (3072, 262144, 16, 1, 256, 12288, 512, 10, 768, 4096, 1, 24, 24, 128, 64, 3, 4, 4, 128, 3):
        raise ValueError(f"unsupported NemoChonk Nano geometry {geometry}")
    if not (hf.converted.get("PackMxfp4RoutedExperts") and hf.nope == "nope"
            and hf.ffn_type == "squared_relu" and m["renorm_strategy"] == "NORMALIZED_SIGMOID"
            and m["router_bias_space"] == "score" and m["shortcut_moe_pos1"]
            and m["expert_latent_rms_norm"] and g["decay"]["lower_bound"] is None
            and g["output_gate"] == "mamba2" and not hf.tied_embeddings):
        raise ValueError("expected the original packed NemoChonk Nano Preview text architecture")
    spec = blocks(hf.hybrid_layer_pattern)
    sparse = tuple(i for i, b in enumerate(spec) if b.sparse)
    if (len(spec), len(sparse), sum(b.bank is not None for b in spec)) != (40, 8, 28):
        raise ValueError("unexpected Nano hybrid_layer_pattern")
    # NoPE uses no rotary channels. Bound the eager indexer and state allocation.
    rope = RotaryConfig(hf.head_dim, 0, min(500003, hf.max_position_embeddings), hf.rope_theta, None)
    return NanoConfig(
        num_layers=len(spec), num_qo_heads=hf.n_heads, num_kv_heads=1, head_dim=hf.head_dim,
        hidden_size=hf.dim, vocab_size=hf.vocab_size, intermediate_size=hf.hidden_dim,
        rms_norm_eps=hf.norm_eps, rotary_config=rope, hidden_act=hf.ffn_type,
        tie_word_embeddings=False, num_experts=m["num_experts"], num_experts_per_tok=m["num_experts_per_tok"],
        moe_intermediate_size=m["expert_hidden_dim"], norm_topk_prob=True, moe_enabled=True,
        expert_quant="mxfp4", routed_scaling_factor=m["routed_scale"], n_shared_experts=1,
        model_type="nemochonk", architectures=hf.architectures, single_stream_only=True,
        attention_groups=(FullAttentionGroupConfig("full", sparse, 1, hf.head_dim, rope),),
        num_kv_layers=len(sparse), blocks=spec, max_forget=wide["retention"]["max_forget"],
        clamp=hf.squared_relu_tanh_clamp_scale, index_topk=d["topk"], index_eps=d["norm_eps"],
    )


def validate_parallel(tp, config, model_path=None):
    if tp.size not in (1, 2, 4, 8):
        raise ValueError("NemoChonk requires TP 1, 2, 4 or 8 to evenly partition GDP and MQA heads")
    if model_path:
        from freetoken.distributed.plan import validate_split_expert_checkpoint

        validate_split_expert_checkpoint(model_path)
