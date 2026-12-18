"""Unit tests for PEFT LoRA loading, TP sharding, lm_head, and CUDA graph parity."""

from __future__ import annotations

import json
import math

import pytest
import safetensors.torch
import torch
import torch.nn.functional as F

from freetoken.distributed import ParallelGroup, ParallelState, set_parallel_state
from freetoken.engine.config import EngineConfig
from freetoken.distributed import DistributedInfo
from freetoken.layers.base import BaseOP
from freetoken.layers.embedding import ParallelLMHead
from freetoken.layers.linear import (
    LinearColParallelMerged,
    LinearQKVMerged,
    LinearReplicated,
    LinearRowParallel,
)
from freetoken.layers.lora import load_peft_lora, validate_peft_lora_config
from freetoken.models.register import ModelSpec
from freetoken.utils import torch_dtype


def _set_tp(rank: int = 0, size: int = 1) -> None:
    set_parallel_state(ParallelState(tp=ParallelGroup(rank=rank, size=size)))


class _DummyBlock(BaseOP):
    def __init__(self, hidden: int = 16):
        self.in_proj = LinearColParallelMerged(
            hidden, [12, 8, 4], has_bias=False, prefix="model.layers.0.linear_attn.in_proj"
        )
        self.qkv = LinearQKVMerged(
            hidden, head_dim=4, num_qo_heads=4, num_kv_heads=2, has_bias=False,
            prefix="model.layers.0.self_attn.qkv_proj",
        )
        self.out_proj = LinearRowParallel(
            8, hidden, has_bias=False, prefix="model.layers.0.linear_attn.out_proj"
        )
        self.plain = LinearReplicated(
            hidden, hidden, has_bias=False, prefix="model.layers.0.plain"
        )
        self.lm_head = ParallelLMHead(
            num_embeddings=30, embedding_dim=hidden, prefix="lm_head"
        )


def _dummy_spec() -> ModelSpec:
    return ModelSpec(
        module="dummy",
        model_cls="Dummy",
        checkpoint_roots=(("model", "model.language_model"),),
        packed_modules_mapping=(
            ("in_proj", ("in_proj_qkv", "in_proj_z", "in_proj_b")),
            ("qkv_proj", ("q_proj", "k_proj", "v_proj")),
        ),
    )


def _write_peft_adapter(
    tmp_path,
    tensors: dict[str, torch.Tensor],
    *,
    r: int = 4,
    alpha: float = 8.0,
    use_rslora: bool = False,
    rank_pattern: dict | None = None,
    alpha_pattern: dict | None = None,
    extra_cfg: dict | None = None,
    subdir: str | None = None,
):
    out_dir = tmp_path / subdir if subdir else tmp_path
    out_dir.mkdir(parents=True, exist_ok=True)
    cfg = {
        "peft_type": "LORA",
        "r": r,
        "lora_alpha": alpha,
        "use_rslora": use_rslora,
        "bias": "none",
        "fan_in_fan_out": False,
        "use_dora": False,
        "modules_to_save": None,
        "rank_pattern": rank_pattern or {},
        "alpha_pattern": alpha_pattern or {},
    }
    if extra_cfg:
        cfg.update(extra_cfg)
    (out_dir / "adapter_config.json").write_text(json.dumps(cfg))
    safetensors.torch.save_file(tensors, str(out_dir / "adapter_model.safetensors"))


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("lora_scale,use_rslora", [(1.0, False), (0.75, True), (0.0, False)])
def test_peft_lora_matches_explicit_merged_reference(tmp_path, dtype, lora_scale, use_rslora):
    _set_tp(0, 1)
    torch.manual_seed(0)
    hidden = 16
    with torch_dtype(dtype):
        model = _DummyBlock(hidden)

    w_in = torch.randn(24, hidden, dtype=dtype)
    w_qkv = torch.randn(32, hidden, dtype=dtype)
    w_out = torch.randn(hidden, 8, dtype=dtype)
    w_plain = torch.randn(hidden, hidden, dtype=dtype)
    w_head = torch.randn(30, hidden, dtype=dtype)
    model.load_state_dict({
        "in_proj.weight": w_in.clone(),
        "qkv.weight": w_qkv.clone(),
        "out_proj.weight": w_out.clone(),
        "plain.weight": w_plain.clone(),
        "lm_head.weight": w_head.clone(),
    })

    a_qkv = torch.randn(4, hidden, dtype=torch.float32) * 0.25
    b_qkv = torch.randn(12, 4, dtype=torch.float32) * 0.25
    a_b = torch.randn(2, hidden, dtype=torch.float32) * 0.25
    b_b = torch.randn(4, 2, dtype=torch.float32) * 0.25
    a_out = torch.randn(4, 8, dtype=torch.float32) * 0.25
    b_out = torch.randn(hidden, 4, dtype=torch.float32) * 0.25
    a_head = torch.randn(4, hidden, dtype=torch.float32) * 0.25
    b_head = torch.randn(30, 4, dtype=torch.float32) * 0.25

    _write_peft_adapter(
        tmp_path,
        {
            "base_model.model.model.layers.0.linear_attn.in_proj_qkv.lora_A.weight": a_qkv,
            "base_model.model.model.layers.0.linear_attn.in_proj_qkv.lora_B.weight": b_qkv,
            "base_model.model.model.layers.0.linear_attn.in_proj_b.lora_A.weight": a_b,
            "base_model.model.model.layers.0.linear_attn.in_proj_b.lora_B.weight": b_b,
            "base_model.model.model.language_model.layers.0.linear_attn.out_proj.lora_A.weight": a_out,
            "base_model.model.model.language_model.layers.0.linear_attn.out_proj.lora_B.weight": b_out,
            "base_model.model.lm_head.lora_A.weight": a_head,
            "base_model.model.lm_head.lora_B.weight": b_head,
        },
        r=4,
        alpha=8.0,
        use_rslora=use_rslora,
        rank_pattern={"in_proj_b": 2},
        alpha_pattern={"in_proj_b": 6.0},
        subdir="peft",
    )

    info = load_peft_lora(
        model,
        str(tmp_path),
        _dummy_spec(),
        lora_scale=lora_scale,
        dtype=dtype,
        device=torch.device("cpu"),
    )
    assert info.num_modules == 3
    assert info.num_slices == 4
    assert info.ranks == (2, 4)
    assert set(model.state_dict().keys()) == {
        "in_proj.weight", "qkv.weight", "out_proj.weight", "plain.weight", "lm_head.weight"
    }

    s_4 = (8.0 / (math.sqrt(4) if use_rslora else 4)) * lora_scale
    s_2 = (6.0 / (math.sqrt(2) if use_rslora else 2)) * lora_scale

    x_in = torch.randn(5, hidden, dtype=dtype)
    y_in = model.in_proj.forward(x_in)
    w_in_ref = w_in.float().clone()
    w_in_ref[0:12] += s_4 * (b_qkv @ a_qkv)
    w_in_ref[20:24] += s_2 * (b_b @ a_b)
    ref_in = F.linear(x_in.float(), w_in_ref).to(dtype)

    x_out = torch.randn(5, 8, dtype=dtype)
    y_out = model.out_proj.forward(x_out, reduce=False)
    w_out_ref = w_out.float() + s_4 * (b_out @ a_out)
    ref_out = F.linear(x_out.float(), w_out_ref).to(dtype)

    y_head = model.lm_head.logits(x_in)
    w_head_ref = w_head.float() + s_4 * (b_head @ a_head)
    ref_head = F.linear(x_in.float(), w_head_ref).to(dtype)

    tol = (1e-4, 1e-4) if dtype == torch.float32 else (2e-2, 2e-2)
    torch.testing.assert_close(y_in, ref_in, atol=tol[0], rtol=tol[1])
    torch.testing.assert_close(y_out, ref_out, atol=tol[0], rtol=tol[1])
    torch.testing.assert_close(y_head, ref_head, atol=tol[0], rtol=tol[1])

    if lora_scale == 0.0:
        torch.testing.assert_close(y_in, F.linear(x_in, w_in), atol=0, rtol=0)
        torch.testing.assert_close(y_out, F.linear(x_out, w_out), atol=0, rtol=0)
        torch.testing.assert_close(y_head, F.linear(x_in, w_head), atol=0, rtol=0)


def test_tp_sharding_matches_tp1_reference(tmp_path):
    torch.manual_seed(1)
    hidden = 16
    dtype = torch.float32

    w_in = torch.randn(24, hidden, dtype=dtype)
    w_qkv = torch.randn(32, hidden, dtype=dtype)  # 4 q heads (16) + 2 k (8) + 2 v (8)
    w_out = torch.randn(hidden, 8, dtype=dtype)
    w_head = torch.randn(30, hidden, dtype=dtype)

    a_qkv = torch.randn(4, hidden, dtype=dtype) * 0.25
    b_qkv = torch.randn(12, 4, dtype=dtype) * 0.25
    a_q = torch.randn(4, hidden, dtype=dtype) * 0.25
    b_q = torch.randn(16, 4, dtype=dtype) * 0.25
    a_k = torch.randn(4, hidden, dtype=dtype) * 0.25
    b_k = torch.randn(8, 4, dtype=dtype) * 0.25
    a_out = torch.randn(4, 8, dtype=dtype) * 0.25
    b_out = torch.randn(hidden, 4, dtype=dtype) * 0.25
    a_head = torch.randn(4, hidden, dtype=dtype) * 0.25
    b_head = torch.randn(30, 4, dtype=dtype) * 0.25

    _write_peft_adapter(
        tmp_path,
        {
            "base_model.model.model.layers.0.linear_attn.in_proj_qkv.lora_A.weight": a_qkv,
            "base_model.model.model.layers.0.linear_attn.in_proj_qkv.lora_B.weight": b_qkv,
            "base_model.model.model.layers.0.self_attn.q_proj.lora_A.weight": a_q,
            "base_model.model.model.layers.0.self_attn.q_proj.lora_B.weight": b_q,
            "base_model.model.model.layers.0.self_attn.k_proj.lora_A.weight": a_k,
            "base_model.model.model.layers.0.self_attn.k_proj.lora_B.weight": b_k,
            "base_model.model.model.layers.0.linear_attn.out_proj.lora_A.weight": a_out,
            "base_model.model.model.layers.0.linear_attn.out_proj.lora_B.weight": b_out,
            "base_model.model.lm_head.lora_A.weight": a_head,
            "base_model.model.lm_head.lora_B.weight": b_head,
        },
        r=4,
        alpha=8.0,
    )

    _set_tp(0, 1)
    with torch_dtype(dtype):
        m1 = _DummyBlock(hidden)
    m1.load_state_dict({
        "in_proj.weight": w_in.clone(),
        "qkv.weight": w_qkv.clone(),
        "out_proj.weight": w_out.clone(),
        "plain.weight": torch.zeros(hidden, hidden, dtype=dtype),
        "lm_head.weight": w_head.clone(),
    })
    load_peft_lora(m1, str(tmp_path), _dummy_spec(), dtype=dtype, device=torch.device("cpu"))

    x = torch.randn(3, hidden, dtype=dtype)
    x_out = torch.randn(3, 8, dtype=dtype)
    ref_in = m1.in_proj.forward(x)
    ref_qkv = m1.qkv.forward(x)
    ref_out = m1.out_proj.forward(x_out, reduce=False)
    ref_head = m1.lm_head.logits(x)

    # TP=4 tests replicated KV heads in LinearQKVMerged (num_kv_heads=2 < tp_size=4)
    tp_size = 4
    in_parts, q_parts, k_parts, out_parts, head_parts = [], [], [], [], []
    for rank in range(tp_size):
        _set_tp(rank, tp_size)
        with torch_dtype(dtype):
            mr = _DummyBlock(hidden)
        w_in_r = torch.cat([w_in[0:12].chunk(tp_size, 0)[rank], w_in[12:20].chunk(tp_size, 0)[rank], w_in[20:24].chunk(tp_size, 0)[rank]], dim=0)
        kv_idx = rank * 2 // tp_size
        w_qkv_r = torch.cat([w_qkv[0:16].chunk(tp_size, 0)[rank], w_qkv[16:24].chunk(2, 0)[kv_idx], w_qkv[24:32].chunk(2, 0)[kv_idx]], dim=0)
        vs, vl = mr.lm_head.vocab_range
        w_head_r = torch.zeros(mr.lm_head.num_embeddings_tp, hidden, dtype=dtype)
        w_head_r[:vl] = w_head[vs : vs + vl]
        mr.load_state_dict({
            "in_proj.weight": w_in_r.clone(),
            "qkv.weight": w_qkv_r.clone(),
            "out_proj.weight": w_out.chunk(tp_size, 1)[rank].clone(),
            "plain.weight": torch.zeros(hidden, hidden, dtype=dtype),
            "lm_head.weight": w_head_r,
        })
        load_peft_lora(mr, str(tmp_path), _dummy_spec(), dtype=dtype, device=torch.device("cpu"), tp_rank=rank, tp_size=tp_size)

        yr_in = mr.in_proj.forward(x)
        in_parts.append(yr_in[:, :3])
        yr_qkv = mr.qkv.forward(x)
        q_parts.append(yr_qkv[:, :4])
        k_parts.append(yr_qkv[:, 4:8])
        out_parts.append(mr.out_proj.forward(x_out.chunk(tp_size, -1)[rank], reduce=False))
        # Direct logits check on rank's un-gathered slice
        yr_head = mr.lm_head.quant_method.apply(mr.lm_head, x)
        yr_head = mr.lm_head._lora.apply(x, yr_head)
        head_parts.append(yr_head[:, :vl])

    torch.testing.assert_close(torch.cat(in_parts, dim=-1), ref_in[:, :12], atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(torch.cat(q_parts, dim=-1), ref_qkv[:, :16], atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(k_parts[0], ref_qkv[:, 16:20], atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(k_parts[2], ref_qkv[:, 20:24], atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(sum(out_parts), ref_out, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(torch.cat(head_parts, dim=-1), ref_head, atol=1e-5, rtol=1e-5)


def test_lora_validation_errors(tmp_path):
    _set_tp(0, 1)
    model = _DummyBlock(16)

    with pytest.raises(FileNotFoundError):
        load_peft_lora(model, str(tmp_path / "missing"), _dummy_spec(), dtype=torch.bfloat16, device=torch.device("cpu"))

    _write_peft_adapter(tmp_path, {})
    with pytest.raises(ValueError, match="No LoRA weights"):
        load_peft_lora(model, str(tmp_path), _dummy_spec(), dtype=torch.bfloat16, device=torch.device("cpu"))

    _write_peft_adapter(
        tmp_path,
        {
            "base_model.model.model.layers.0.nonexistent_proj.lora_A.weight": torch.zeros(4, 16),
            "base_model.model.model.layers.0.nonexistent_proj.lora_B.weight": torch.zeros(16, 4),
        },
    )
    with pytest.raises(ValueError, match="Unmapped LoRA modules"):
        load_peft_lora(model, str(tmp_path), _dummy_spec(), dtype=torch.bfloat16, device=torch.device("cpu"))

    for extra, exc in [
        ({"use_dora": True}, NotImplementedError),
        ({"fan_in_fan_out": True}, NotImplementedError),
        ({"bias": "all"}, NotImplementedError),
        ({"modules_to_save": ["lm_head"]}, NotImplementedError),
        ({"lora_bias": True}, NotImplementedError),
        ({"target_parameters": ["model.layers.0.mlp.experts.down_proj"]}, NotImplementedError),
        ({"alora_invocation_tokens": [1]}, NotImplementedError),
        ({"use_qalora": True}, NotImplementedError),
        ({"trainable_token_indices": [0]}, NotImplementedError),
    ]:
        _write_peft_adapter(
            tmp_path,
            {
                "base_model.model.model.layers.0.plain.lora_A.weight": torch.zeros(4, 16),
                "base_model.model.model.layers.0.plain.lora_B.weight": torch.zeros(16, 4),
            },
            extra_cfg=extra,
        )
        with pytest.raises(exc):
            load_peft_lora(model, str(tmp_path), _dummy_spec(), dtype=torch.bfloat16, device=torch.device("cpu"))

    with pytest.raises(NotImplementedError, match="target_parameters"):
        validate_peft_lora_config(str(tmp_path))

    _write_peft_adapter(
        tmp_path,
        {
            "base_model.model.model.embed_tokens.lora_embedding_A.weight": torch.zeros(4, 16),
            "base_model.model.model.embed_tokens.lora_embedding_B.weight": torch.zeros(16, 4),
        },
    )
    with pytest.raises(NotImplementedError, match="Embedding LoRA"):
        load_peft_lora(model, str(tmp_path), _dummy_spec(), dtype=torch.bfloat16, device=torch.device("cpu"))

    _write_peft_adapter(
        tmp_path,
        {
            "base_model.model.model.layers.0.mlp.experts.lora_A.weight": torch.zeros(4, 16),
            "base_model.model.model.layers.0.mlp.experts.lora_B.weight": torch.zeros(16, 4),
        },
    )
    with pytest.raises(NotImplementedError, match="Routed MoE expert LoRAs"):
        load_peft_lora(model, str(tmp_path), _dummy_spec(), dtype=torch.bfloat16, device=torch.device("cpu"))

    with pytest.raises(ValueError, match="lora_path must not be empty"):
        EngineConfig(model_path="dummy", tp_info=DistributedInfo(0, 1), dtype=torch.bfloat16, lora_path="")
    with pytest.raises(ValueError, match="lora_scale must be finite"):
        EngineConfig(model_path="dummy", tp_info=DistributedInfo(0, 1), dtype=torch.bfloat16, lora_scale=float("nan"))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_lora_cuda_graph_capture_and_replay(tmp_path):
    _set_tp(0, 1)
    torch.manual_seed(0)
    dev = torch.device("cuda")
    dtype = torch.bfloat16
    hidden = 16
    with torch_dtype(dtype):
        model = _DummyBlock(hidden)

    model.load_state_dict({
        "in_proj.weight": torch.randn(24, hidden, dtype=dtype, device=dev),
        "qkv.weight": torch.randn(32, hidden, dtype=dtype, device=dev),
        "out_proj.weight": torch.randn(hidden, 8, dtype=dtype, device=dev),
        "plain.weight": torch.randn(hidden, hidden, dtype=dtype, device=dev),
        "lm_head.weight": torch.randn(30, hidden, dtype=dtype, device=dev),
    })
    _write_peft_adapter(
        tmp_path,
        {
            "base_model.model.model.layers.0.linear_attn.in_proj_qkv.lora_A.weight": torch.randn(4, hidden) * 0.25,
            "base_model.model.model.layers.0.linear_attn.in_proj_qkv.lora_B.weight": torch.randn(12, 4) * 0.25,
            "base_model.model.lm_head.lora_A.weight": torch.randn(4, hidden) * 0.25,
            "base_model.model.lm_head.lora_B.weight": torch.randn(30, 4) * 0.25,
        },
        r=4,
        alpha=8.0,
    )
    load_peft_lora(model, str(tmp_path), _dummy_spec(), dtype=dtype, device=dev)

    x_buf = torch.randn(2, hidden, dtype=dtype, device=dev)
    eager = model.lm_head.logits(model.in_proj.forward(x_buf)[:, :hidden])

    out_buf = torch.empty_like(eager)
    g = torch.cuda.CUDAGraph()
    torch.cuda.synchronize()
    with torch.cuda.graph(g):
        out_buf.copy_(model.lm_head.logits(model.in_proj.forward(x_buf)[:, :hidden]))
    x_buf.copy_(x_buf)
    g.replay()
    torch.cuda.synchronize()
    torch.testing.assert_close(out_buf, eager, atol=0, rtol=0)
