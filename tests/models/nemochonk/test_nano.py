"""Numerical and placement checks for the Nano text path."""
import os
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F

from freetoken.layers.quantization.moe import ExpertView, MoEConfig
from freetoken.layers.quantization.moe.mxfp4 import Mxfp4MoEMethod
from freetoken.models.nemochonk.model import delta_steps, route, sparse_indices
from freetoken.moe.placement import plan_expert_placement


def test_rank_affinity_follows_gpu_and_respects_cpuset(monkeypatch):
    from freetoken.models.nemochonk.config import bind_numa_worker
    from freetoken.moe import placement

    # A reordered GPU assignment puts rank zero on the second socket.
    current = {0, 1, 22, 23, 64}
    monkeypatch.setattr(placement, "gpu_numa_node", lambda gpu: {2: 1, 3: None}[gpu])
    monkeypatch.setattr(Path, "read_text", lambda path: "20-39,60-79" if path.parent.name == "node1" else "0-19,40-59")
    monkeypatch.setattr(os, "sched_getaffinity", lambda pid: current.copy(), raising=False)

    def bind(pid, cpus):
        current.clear()
        current.update(cpus)

    monkeypatch.setattr(os, "sched_setaffinity", bind, raising=False)
    bind_numa_worker(0, 2)
    assert current == {22, 23, 64}
    with pytest.raises(RuntimeError, match="unknown"):
        bind_numa_worker(0, 3)


@pytest.mark.skipif(not hasattr(os, "memfd_create"), reason="Linux shared banks")
def test_refused_mbind_stops_before_loading(tmp_path, monkeypatch):
    import torch.distributed as dist

    from freetoken.moe import shared_banks

    cfg = MoEConfig(num_experts=1, hidden=768, intermediate=4096, top_k=1,
                    activation="squared_relu", limit=16.0)
    plan = plan_expert_placement(4096, [0], mode="numa", alignment=32)
    monkeypatch.setattr(shared_banks, "bind_to_node", lambda *args: False)
    dist.init_process_group("gloo", init_method=(tmp_path / "store").as_uri(), rank=0, world_size=1)
    try:
        with pytest.raises(RuntimeError, match="Cannot bind expert bank"):
            shared_banks.load_placed_expert_banks(
                plan, 0, Mxfp4MoEMethod(cfg), lambda _: pytest.fail("read an unbound bank"),
                num_experts=1, num_layers=1, device=torch.device("cpu"), require_numa=True,
            )
    finally:
        dist.destroy_process_group()


@pytest.mark.parametrize("nodes", [[0, 0, 1, 1], [0, 1, 0, 1]])
def test_nano_socket_bank_fetch_matches_original_checkpoint(nodes):
    """Catch a misplaced rank or an incorrect packed axis, including shifted E8M0 scales."""
    cfg = MoEConfig(num_experts=512, hidden=768, intermediate=4096, top_k=10,
                    activation="squared_relu", limit=16.0)
    slicing = Mxfp4MoEMethod(cfg).expert_slicing()
    plan = plan_expert_placement(4096, nodes, mode="numa", alignment=slicing.alignment)
    generator = torch.Generator().manual_seed(42)
    pieces = {}
    for role, rows, cols in (("up", 4096, 768), ("down", 768, 4096)):
        for suffix, divisor in (("", 2), ("_scale", 32)):
            pieces[role + suffix] = torch.randint(256, (1, rows, cols // divisor),
                                                  dtype=torch.uint8, generator=generator)
    assert len(plan.banks) == 2
    for bank in plan.banks:
        assert bank.interval.width == 2048
        layout = slicing.layout_at(bank.interval.width)
        packed = {k: torch.empty(1, *v.shape, dtype=v.dtype) for k, v in layout.items()}
        slicing.kernel.pack(slicing.slice_pieces(pieces, bank.interval), slicing.config_at(2048), packed)
        for rank in bank.ranks:
            assert bank.node == nodes[rank]
            shard = plan.gpu[rank]
            assert shard.width == 1024
            for role, runs in slicing.bank_runs(bank.interval, shard).items():
                divisor = 1 if role.startswith("up") else (32 if role.endswith("_scale") else 2)
                axis = 0 if role.startswith("up") else 1
                raw = pieces[role][0].narrow(axis, shard.start // divisor, 1024 // divisor)
                assert torch.equal(runs.gather(packed[role].flatten()), raw.T.flatten())


def test_bias_changes_selection_only():
    logits = torch.tensor([[0.0, 1.0, -2.0, 2.0]])
    weights, ids = route(logits, torch.tensor([0.0, 0.0, 1.0, 0.0]), 2, 3.16)
    assert ids.tolist() == [[2, 3]]
    expected = torch.tensor([[-2.0, 2.0]]).sigmoid()
    torch.testing.assert_close(weights, expected * (3.16 / expected.sum()))


@pytest.mark.skipif(not torch.cuda.is_available() and os.getenv("TRITON_INTERPRET") != "1",
                    reason="requires CUDA or Triton's CPU interpreter")
@pytest.mark.parametrize("tokens", [1, 3])
def test_packed_experts_against_unpacked_fp32(tokens):
    cfg = MoEConfig(num_experts=3, hidden=768, intermediate=1024, top_k=2,
                    activation="squared_relu", limit=16.0)
    kernel = Mxfp4MoEMethod(cfg).kernel
    pieces, matrices = {}, {}
    generator = torch.Generator().manual_seed(17)
    lut = torch.tensor([0, .5, 1, 1.5, 2, 3, 4, 6, 0, -.5, -1, -1.5, -2, -3, -4, -6])
    for role, rows, cols in (("up", 1024, 768), ("down", 768, 1024)):
        data = torch.randint(256, (3, rows, cols // 2), dtype=torch.uint8, generator=generator)
        scales = torch.randint(120, 125, (3, rows, cols // 32), dtype=torch.uint8, generator=generator)
        pieces[role], pieces[role + "_scale"] = data, scales
        codes = torch.stack((data & 15, data >> 4), -1).flatten(-2)
        matrices[role] = lut[codes.long()] * (scales.float() - 127).exp2().repeat_interleave(32, -1)
    device = "cpu" if os.getenv("TRITON_INTERPRET") == "1" else "cuda"
    banks = {k: torch.empty(3, *v.shape, dtype=v.dtype, device=device) for k, v in kernel.layout(cfg).items()}
    kernel.pack(pieces, cfg, banks)
    x = torch.randn(tokens, 768, generator=generator).bfloat16()
    ids = torch.tensor([[2, 1], [0, 2], [1, 0]], dtype=torch.int32)[:tokens]
    weights = torch.rand(tokens, 2, generator=generator)
    layer = SimpleNamespace(limit=16., top_k=2)
    result = kernel.apply(layer, x.to(device), weights.to(device), ids.to(device),
                          ExpertView(banks, n=3), is_prefill=tokens > 1)
    expected = torch.zeros_like(x, dtype=torch.float32)
    for t in range(tokens):
        for j, expert in enumerate(ids[t]):
            up = matrices["up"][expert] @ x[t].float()
            hidden = (16 * torch.tanh(up / 16)).relu().square()
            expected[t] += weights[t, j] * (matrices["down"][expert] @ hidden)
    assert (result.float().cpu() - expected).norm() / expected.norm() < .02


@pytest.mark.parametrize("start,end", [(0, 5), (3, 10), (9, 10)])
def test_sparse_selection_across_prefill_boundary(start, end):
    g = torch.Generator().manual_seed(13)
    q = torch.randn(end - start, 4, 128, generator=g)
    keys = torch.randn(end, 128, generator=g)
    weights = torch.randn(end - start, 4, generator=g)
    selected = sparse_indices(q, keys, weights, start, 5)
    for row, ids in enumerate(selected):
        prefix = keys[:start + row + 1]
        scores = sum(weights[row, h] * (prefix @ q[row, h]).relu() for h in range(4))
        expected = scores.topk(min(5, len(prefix))).indices
        assert sorted(ids[ids >= 0].tolist()) == sorted(expected.tolist())


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Triton BF16 dot requires CUDA")
@pytest.mark.parametrize("start", [0, 2047])
def test_sparse_attention_matches_gathered_fp32(start):
    from freetoken.kernel.triton.qsa import qsa_sparse_paged_attention

    g = torch.Generator().manual_seed(23)
    end = start + 3
    q = torch.randn(3, 4, 256, generator=g).bfloat16().cuda()
    k, v = torch.randn(2, end, 1, 1, 256, generator=g).bfloat16().cuda()
    table = torch.randperm(end, generator=g).int().cuda().view(1, -1)
    rows = torch.zeros(3, dtype=torch.int32, device="cuda")
    selected = sparse_indices(torch.randn(3, 4, 128, generator=g).cuda(),
                              torch.randn(end, 128, generator=g).cuda(),
                              torch.rand(3, 4, generator=g).cuda(), start, 2048)
    y = qsa_sparse_paged_attention(q, k, v, selected, table, rows)
    for i, ids in enumerate(selected):
        slots = table[0, ids[ids >= 0].long()].long()
        probs = (q[i].float() @ k[slots, 0, 0].float().T / 16).softmax(-1)
        expected = probs @ v[slots, 0, 0].float()
        assert (y[i].float() - expected).norm() / expected.norm() < .01


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Triton recurrence requires CUDA")
def test_chunked_delta_product_matches_three_ordered_updates():
    from freetoken.kernel.fla.fused_recurrent import fused_recurrent_gated_delta_rule

    g = torch.Generator().manual_seed(5)
    q, k, v = [torch.randn(*shape, generator=g).bfloat16().cuda()
               for shape in ((8, 6, 128), (8, 6, 3, 128), (8, 6, 3, 64))]
    decay = -torch.rand(8, 6, generator=g).cuda()
    beta = torch.rand(8, 6, 3, generator=g).cuda()
    ref = torch.zeros(6, 64, 128, device="cuda", dtype=torch.float32)
    state = ref.clone().unsqueeze(0)
    outputs = []
    for t in range(len(q)):
        ref *= decay[t].exp()[:, None, None]
        for j in range(3):
            key = F.normalize(k[t, :, j].float(), dim=-1).unsqueeze(-1)
            diff = v[t, :, j].float().unsqueeze(-1) - ref @ key
            ref += beta[t, :, j, None, None] * diff @ key.transpose(1, 2)
        outputs.append((ref @ F.normalize(q[t].float(), dim=-1).unsqueeze(-1)).squeeze(-1) / 128**0.5)
    for chunk in (slice(0, 4), slice(4, 7), slice(7, 8)):
        steps = delta_steps(*(a[chunk] for a in (q, k, v, decay, beta)))
        slots = torch.zeros(1, steps[0].size(1), device="cuda", dtype=torch.int32)
        y, state = fused_recurrent_gated_delta_rule(
            *steps, initial_state=state, inplace_final_state=True, ssm_state_indices=slots,
            use_qk_l2norm_in_kernel=True,
        )
        torch.testing.assert_close(y[0, 2::3].float(), torch.stack(outputs[chunk]), atol=1e-3, rtol=0.01)
    torch.testing.assert_close(state[0], ref, atol=1e-5, rtol=1e-4)


@torch.inference_mode()
def _checkpoint_worker(rank, path):
    from freetoken.core import Batch, Req
    from freetoken.distributed import DistributedInfo
    from freetoken.engine.config import EngineConfig
    from freetoken.engine.engine import Engine
    from freetoken.tokenizer.renderers import select_renderer
    from freetoken.utils.hf import load_tokenizer

    config = EngineConfig(
        path, DistributedInfo(rank, 4), torch.bfloat16, moe_strategy="offload",
        moe_host_pool="numa", expert_load="serial", moe_cache_size=10000,
        max_running_req=1, max_seq_len_override=8192, num_token_override=8192,
        attention_backend="triton", distributed_timeout=600,
    )
    tokenizer = load_tokenizer(path)
    ids = select_renderer(tokenizer).render_ids(
        [{"role": "user", "content": "What is two plus two?"}], [], {"reasoning_effort": "low"},
    )
    engine = Engine(config)
    try:
        page = engine.page_table[0]
        budget = 96
        page[:len(ids) + budget] = torch.arange(len(ids) + budget, dtype=torch.int32, device=engine.device)

        def run(uid, start, end, phase):
            req = Req(torch.tensor(ids[:end], dtype=torch.int32), 0, start, 1, uid, None, None)
            batch = Batch(reqs=[req], phase=phase)
            batch.padded_reqs = batch.reqs
            batch.input_ids = req.input_ids[start:].to(engine.device)
            batch.positions = torch.arange(start, end, dtype=torch.int32, device=engine.device)
            batch.out_loc = page[start:end]
            engine.attn_backend.prepare_metadata(batch)
            return engine.forward_logits(batch).clone()

        # Replaying the final prompt token through decode exercises cached routes and state
        # resumption. A new uid must also discard the previous convolution and index history.
        whole = run(0, 0, len(ids), "prefill")
        run(1, 0, 8, "prefill")
        run(1, 8, len(ids) - 1, "prefill")
        replay = run(1, len(ids) - 1, len(ids), "decode")
        assert whole.shape == replay.shape == (1, 262144)
        similarity = F.cosine_similarity(whole, replay).item()
        print(f"rank {rank} chunked vs whole logits cosine {similarity}, "
              f"top tokens {whole.argmax().item()} / {replay.argmax().item()}")
        prompt_len = len(ids)
        for _ in range(budget):
            token = replay.argmax().item()
            if token == tokenizer.eos_token_id:
                break
            ids.append(token)
            replay = run(1, len(ids) - 1, len(ids), "decode")
        if rank == 0:
            from freetoken.server.reasoning_parser import NanoReasoningParser

            response = tokenizer.decode(ids[prompt_len:])
            answer = NanoReasoningParser().detect_and_parse(response).normal_text
            print(f"greedy decode {len(ids) - prompt_len} tokens, EOS={token == tokenizer.eos_token_id}, "
                  f"answer={answer!r}")
        assert len(ids) > prompt_len and torch.isfinite(replay).all()
        assert similarity > 0.99
    finally:
        engine.shutdown()


@pytest.mark.skipif(not os.getenv("NEMOCHONK_CHECKPOINT"), reason="requires Nano checkpoint and four GPUs")
def test_tp4_checkpoint_chunked_decode(monkeypatch):
    monkeypatch.setenv("FREETOKEN_CHECK_SPLIT_EXPERTS", "1")
    torch.multiprocessing.spawn(_checkpoint_worker, args=(os.environ["NEMOCHONK_CHECKPOINT"],), nprocs=4)
