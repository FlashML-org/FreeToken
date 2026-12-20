"""Rollback at every rejection boundary and TP4 greedy verification with real weights."""
import os
import time

import pytest
import torch

from freetoken.models.nemochonk.model import NemoChonkForCausalLM


def test_verification_sections_preserve_layer_order():
    from freetoken.models.nemochonk.config import Block
    from freetoken.models.nemochonk.verify import sections

    blocks = tuple(Block(i, sparse, None, None) for i, sparse in
                   enumerate((False, False, True, False, True, True, False)))
    groups = sections(blocks)
    assert groups == (blocks[:2], blocks[2:4], blocks[4:5], blocks[5:])
    assert sections(blocks[2:]) == groups[1:]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs Triton")
@pytest.mark.parametrize("n,expanded", [(1, True), (4, False), (128, False)])
def test_residual_write_exact(n, expanded):
    from freetoken.kernel.triton.nano import nano_residual_write

    x = torch.randn(n, 1 if expanded else 3, 3072, device="cuda").expand(-1, 3, -1)
    y = torch.randn(n, 3072, device="cuda")
    r = torch.rand(3, device="cuda")
    w = torch.rand(3, device="cuda")
    ref = x * r[:, None] + y[:, None, :] * w[:, None]
    torch.testing.assert_close(nano_residual_write(x, y, r, w), ref, rtol=0, atol=0)


@pytest.mark.parametrize("n", [1, 2, 3, 4])
def test_commit_prefix(n):
    model = object.__new__(NemoChonkForCausalLM)
    model._offset = 13
    rows = torch.arange(7 * 3).reshape(7, 3)
    states = torch.arange(4 * 8).reshape(4, 2, 2, 2).float()
    model._history = {"a": ({"k": rows, "v": -rows}, states)}
    model.commit_prefix(9, n)
    conv, state = model._history["a"]
    assert model._offset == 9 + n
    torch.testing.assert_close(conv["k"], rows[n:n + 3])
    torch.testing.assert_close(conv["v"], -rows[n:n + 3])
    torch.testing.assert_close(state, states[n - 1:n])


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs GPU BF16 matmul")
def test_tiled_selector_retains_old_keys_and_masks_future():
    from freetoken.models.nemochonk.model import sparse_indices

    keys = torch.zeros((9001, 128), dtype=torch.bfloat16, device="cuda")
    keys[0, 0] = 80
    keys[-17:, 0] = torch.arange(1, 18, device="cuda")
    q = torch.ones(17, 4, 128, dtype=keys.dtype, device="cuda")
    weights = torch.ones(17, 4, dtype=keys.dtype, device="cuda")
    positions = sparse_indices(q, keys, weights, 8984, 2)
    assert positions.sort(dim=1).values.tolist() == [[0, 8984 + i] for i in range(17)]


@torch.inference_mode()
def _run(rank, path):
    from freetoken.core import Batch, Req, SamplingParams
    from freetoken.distributed import DistributedInfo
    from freetoken.engine.config import EngineConfig
    from freetoken.engine.engine import Engine
    from freetoken.engine.sample import BatchSamplingArgs
    from freetoken.tokenizer.renderers import select_renderer
    from freetoken.utils.hf import load_tokenizer

    long = bool(os.getenv("NEMOCHONK_LONG"))
    usable = int(os.getenv("NEMOCHONK_USABLE", "262144"))
    slots = usable + 3 if long else 8192
    pages = ((slots + 31) // 32) * 32
    config = EngineConfig(
        path, DistributedInfo(rank, 4), torch.bfloat16, moe_strategy="offload",
        moe_host_pool="numa", expert_load="serial",
        moe_cache_size=int(os.getenv("NEMOCHONK_EXPERT_SLOTS", "13500")) if long else 10000,
        max_running_req=1, max_seq_len_override=slots, num_token_override=pages,
        attention_backend="triton", distributed_timeout=600,
        speculative_algorithm="mtp", speculative_num_steps=3,
    )
    tokenizer = load_tokenizer(path)
    renderer = select_renderer(tokenizer)
    engine = Engine(config)
    page = engine.page_table[0]
    page[:slots] = torch.arange(slots, dtype=torch.int32, device=engine.device)
    pool = torch.zeros((1, slots), dtype=torch.int32, device=engine.device)
    spec = engine.spec
    if os.getenv("NEMOCHONK_CHECK_REPLAY"):
        from freetoken.models.nemochonk.verify import VerifySection

        model = engine.model
        replay = VerifySection.replay
        checked = {}

        def check(section, streams, attention, history):
            i = next(i for i, g in model._graphs.items() if g is section)
            if checked.get(i, 0) >= 3:
                return replay(section, streams, attention, history)
            checked[i] = checked.get(i, 0) + 1
            if i == 0:
                check.saved = {p: ({k: t.clone() for k, t in conv.items()}, state.clone())
                               for p, (conv, state) in history.items()}
            saved = {p: check.saved[p] for p in section.keys}
            out = replay(section, streams, attention, history)
            model._history = saved
            try:
                expected = model._section(model._sections[i], streams, attention, True)
            finally:
                model._history = history
            actual = {p: history[p] for p in section.keys}
            if rank == 0:
                print(f"NANO_CHECK section={i} step={checked[i]} finite={out.isfinite().all().item()} "
                      f"err={(out - expected).abs().max().item()}", flush=True)
            torch.testing.assert_close(actual, saved, rtol=0, atol=0)
            torch.testing.assert_close(out, expected, rtol=0, atol=0)
            return out

        VerifySection.replay = check
    traces = {}
    if os.getenv("NEMOCHONK_TRACE_ROWS"):
        engine.model.graph_verify = False
        write = engine.model.write

        def trace(streams, update, prefix, role):
            x = write(streams, update, prefix, role)
            if trace.active:
                traces.setdefault((trace.uid, prefix, role), []).append((trace.pos, x.clone()))
            return x

        trace.active = False
        engine.model.write = trace

    def batch_for(req, phase):
        start, end = req.cached_len, req.device_len
        if os.getenv("NEMOCHONK_TRACE_ROWS"):
            trace.uid, trace.pos, trace.active = req.uid, start - req.prompt_len, phase != "prefill"
        batch = Batch(reqs=[req], phase=phase, rows_per_req=4 if phase == "verify" else None)
        batch.padded_reqs = batch.reqs
        batch.input_ids = pool[0, start:end].clone()
        batch.positions = torch.arange(start, end, dtype=torch.int32, device=engine.device)
        batch.out_loc = page[start:end]
        engine.attn_backend.prepare_metadata(batch)
        return batch

    def generate(prompt, uid, use_mtp, budget, *, prefill_logits=None):
        ids = renderer.render_ids([{"role": "user", "content": prompt}], [], {"reasoning_effort": "low"})
        tensor = torch.tensor(ids, dtype=torch.int32)
        pool[0, :len(ids)] = tensor.to(engine.device)
        for start, end in ((0, 8), (8, len(ids))):
            req = Req(tensor[:end], 0, start, budget, uid, SamplingParams(), None)
            batch = batch_for(req, "prefill")
            if use_mtp:
                batch.features = spec.feature_sink(batch)
            scores = engine.forward_logits(batch)
            if prefill_logits is not None:
                prefill_logits.append(scores.cpu())
            first = scores.argmax(-1)
            del scores
            req.complete_one()
            if use_mtp:
                spec.on_prefill(batch, first)
        result = [first.item()]
        pool[0, req.cached_len] = first[0]
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        counts = [0] * 4
        while len(result) < budget and result[-1] != tokenizer.eos_token_id:
            if use_mtp:
                req.widen_pending(3)
                spec.propose_into([req], pool)
                batch = batch_for(req, "verify")
                step = spec.verify_step(batch, BatchSamplingArgs(None))
                step.copy_done_event.synchronize()
                accepted = int(step.emitted_cpu[0])
                counts[accepted] += 1
                tokens = step.next_tokens_cpu[0, :accepted + 1].tolist()
            else:
                tokens = [engine.forward_logits(batch_for(req, "decode")).argmax().item()]
            for token in tokens:
                result.append(token)
                if token == tokenizer.eos_token_id or len(result) == budget:
                    break
            req.commit_pending(len(tokens))
            pool[0, req.cached_len] = result[-1]
        elapsed = time.perf_counter() - t0
        if rank == 0:
            print(f"NANO_MTP uid={uid} mtp={use_mtp} tokens={len(result)} "
                  f"tps={(len(result)-1)/elapsed:.3f} histogram={counts}", flush=True)
        if use_mtp:
            spec.release(req)
        return result

    def compare_draft_graphs():
        from unittest.mock import patch

        proposer = spec.proposer
        draft = proposer.draft
        propose = proposer.propose
        saved = draft.graph_draft
        prompts = (
            "List the integers from 1 through 200 separated by commas.",
            "Write a Python function for binary search with tests. Return only code.",
            "Give a 150 word explanation of drip irrigation for a community garden.",
        )
        for i, prompt in enumerate(prompts):
            reference = None
            for j, enabled in enumerate((False, True, True, False)):
                draft.graph_draft = enabled
                pieces = []

                def record(*args):
                    proposal = propose(*args)
                    pieces.append(proposal.draft_token_ids.clone())
                    return proposal

                uid = 200 + i * 4 + j
                with patch.object(proposer, "propose", record):
                    tokens = generate(prompt, uid, True, 192)
                proposals = torch.cat(pieces, dim=1).cpu()
                if reference is None:
                    reference = tokens, proposals
                assert tokens == reference[0]
                torch.testing.assert_close(proposals, reference[1], rtol=0, atol=0)
                if enabled:
                    assert draft._draft_graphs
                if rank == 0:
                    print(f"NANO_DRAFT uid={uid} graphs={enabled} captured={len(draft._draft_graphs)} "
                          f"matched={len(tokens)} proposals={proposals.numel()}", flush=True)
        draft.graph_draft = saved

    def compare_ops():
        graphs = engine.model.graph_verify
        engine.model.graph_verify = False
        prompt = "List the integers from 1 through 200 separated by commas."
        ref = None
        for uid, fast in enumerate((False, True, True, False), 50):
            engine.model.reuse_ops = spec.proposer.draft.reuse_ops = fast
            logits = []
            if rank == 0:
                print(f"NANO_OPS uid={uid} optimized={fast}", flush=True)
            tokens = generate(prompt, uid, True, 128, prefill_logits=logits)
            if ref is None:
                ref = logits, tokens
            else:
                torch.testing.assert_close(logits, ref[0], rtol=0, atol=0)
                assert tokens == ref[1]
        engine.model.reuse_ops = spec.proposer.draft.reuse_ops = True
        engine.model.graph_verify = graphs

    def compare_verify():
        from unittest.mock import patch

        model = engine.model
        prompt = "List the integers from 1 through 200 separated by commas."
        assert model.graph_verify and len(model._graphs) == len(model._sections)
        modes = [False, True]
        # Collect all four target rows at each step separately from timings.
        # The generated sequence crosses different MTP rejection boundaries.
        ref = None
        forward = engine.forward_logits
        for i, enabled in enumerate(modes):
            model.graph_verify = enabled
            rows = []

            def record(batch):
                logits = forward(batch)
                rows.append(logits.cpu())
                return logits

            with patch.object(engine, "forward_logits", record):
                tokens = generate(prompt, 60 + i, True, 32)
            if ref is None:
                ref = rows, tokens
            else:
                assert tokens == ref[1]
                torch.testing.assert_close(rows, ref[0], rtol=0, atol=0)
            if rank == 0:
                print(f"NANO_VERIFY exact graphs={model.graph_verify} "
                      f"forwards={len(rows)} sections={len(model._graphs)}", flush=True)
        del rows, ref
        reference = None
        for uid, enabled in enumerate(modes + modes[::-1], 70):
            model.graph_verify = enabled
            if rank == 0:
                print(f"NANO_VERIFY uid={uid} graphs={model.graph_verify}", flush=True)
            result = generate(prompt, uid, True, 128)
            if reference is None:
                reference = result
            assert result == reference
        model.graph_verify = True

    def exercise_high_slots():
        from freetoken.kernel import mxfp4_splitk_gemv_triton

        # Use the unpopulated slot pool itself to avoid a second 5 GiB allocation.
        cache = engine.moe_offload_cache
        banks = dict(zip(cache.bank_schema, cache.pool_bank_views(0)))
        cache.reset()
        for role in ("up", "down"):
            w, s = banks[role], banks[role + "_scale"]
            first_large = (2**31 - 1) // w.view(torch.int16).stride(0) + 1
            if len(w) <= first_large:
                continue
            last = len(w) - 1
            slots = sorted({first_large - 1, first_large, last})
            for i, slot in enumerate(slots):
                w[slot].fill_((i + 1) * 0x11)
                s[slot].fill_(127)
            ids = torch.tensor(slots, device=engine.device, dtype=torch.int32)
            k = 2 * w.shape[1]
            x = torch.ones((len(ids), k), device=engine.device, dtype=torch.bfloat16)
            out = mxfp4_splitk_gemv_triton(x, w, s, None, ids, w.shape[2], k, k, 8)
            for i, row in enumerate(out):
                assert (row == (i + 1) * 0.5 * k).all()
            if rank == 0:
                print(f"NANO_IO {role} checked slots {slots}", flush=True)

    def compare_io():
        from pathlib import Path
        from unittest.mock import patch

        cache = engine.moe_offload_cache
        assert cache.source_runs is not None and cache.prefill_overlap
        assert not cache.collect_stats and not cache.collect_decode_freq
        experts = engine.model.experts
        full_rows = len(experts) * cache.num_experts
        row_bytes = sum(t[0].nbytes for t in cache.pool_bank_views(0))
        copied = torch.zeros_like(cache.num_indices)
        copy = cache.copy_missing

        def counted_copy():
            copied.add_(cache.num_indices)
            copy()

        def run(ids, reuse):
            for layer in experts:
                layer.reuse_prefill = reuse
            cache.reset()
            copied.zero_()
            pool[0, :len(ids)] = ids.to(engine.device)
            logits = []
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            for start in range(0, len(ids), 128):
                req = Req(ids[:start + 128], 0, start, 128, 42, SamplingParams(), None)
                batch = batch_for(req, "prefill")
                batch.features = spec.feature_sink(batch)
                logits.append(engine.forward_logits(batch).clone())
                first = logits[-1].argmax(-1)
                req.complete_one()
                spec.on_prefill(batch, first)
            torch.cuda.synchronize()
            duration = time.perf_counter() - t0
            rows = copied.item() if reuse else full_rows * len(logits)
            assert 0 < rows <= full_rows * len(logits)
            copied.zero_()
            pool[0, req.cached_len] = first[0]
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            for _ in range(16):
                req.widen_pending(3)
                spec.propose_into([req], pool)
                step = spec.verify_step(batch_for(req, "verify"), BatchSamplingArgs(None))
                step.copy_done_event.synchronize()
                n = int(step.emitted_cpu[0]) + 1
                req.commit_pending(n)
                pool[0, req.cached_len] = step.next_tokens_gpu[0, n - 1]
            torch.cuda.synchronize()
            elapsed = time.perf_counter() - t0
            spec.release(req)
            tokens = pool[0, len(ids):req.cached_len + 1].cpu()
            if rank == 0:
                print(f"NANO_IO reuse={reuse} prompt={len(ids)} rows={rows} "
                      f"GiB={rows * row_bytes / 2**30:.3f} seconds={duration:.3f} "
                      f"decode_rows={copied.item()} tokens={len(tokens)-1} "
                      f"tps={(len(tokens)-1)/elapsed:.3f}", flush=True)
            return torch.cat(logits).cpu(), tokens

        with patch.object(cache, "copy_missing", counted_copy):
            prompts = [
                "The archive contains routine notes about local weather and gardening.\n" * 120,
                Path(__file__).read_text(),
            ]
            for i, prompt in enumerate(prompts):
                ids = renderer.render_ids([{"role": "user", "content": prompt}], [], {"reasoning_effort": "low"})
                ids = torch.tensor(ids[:1024], dtype=torch.int32)
                assert len(ids) == 1024
                if i == 0:
                    for reuse in (False, True):
                        run(ids[:128], reuse)
                a, b = [run(ids, reuse) for reuse in ((False, True) if i == 0 else (True, False))]
                torch.testing.assert_close(a, b, rtol=0, atol=0)
                if rank == 0:
                    print(f"NANO_IO {i} exact prefill logits and verified tokens", flush=True)
        for layer in experts:
            layer.reuse_prefill = True

    def exercise_long():
        # Allocate and touch the entire history. This checks addressing and memory at
        # the limit with synthetic KV, without claiming a full-length quality test.
        assert engine.max_seq_len == config.advertised_context == usable
        draft = spec.proposer.draft
        cache = engine.kv_cache
        for i, (keys, values, index) in enumerate(cache.layers):
            assert len(keys) == (pages + 1 if i % 4 == rank else 8195)
            keys.zero_()
            values.zero_()
            index.normal_()
        for t in draft._draft_kv[:2]:
            t.zero_()
        draft._indices[0].normal_()
        for end in (8191, 8192, usable - 129, usable - 1):
            start = end - 128
            req = Req(torch.zeros(end, dtype=torch.int32), 0, start, 129, 99, SamplingParams(), None)
            engine.model._uid = req.uid
            engine.model._history.clear()
            engine.model._offset = start
            spec.proposer.uid = req.uid
            spec.proposer.start = start - 1
            spec.proposer.tail = torch.zeros(1, 3072, dtype=torch.bfloat16, device=engine.device)
            batch = batch_for(req, "prefill")
            batch.features = spec.feature_sink(batch)
            logits = engine.forward_logits(batch)
            assert torch.isfinite(logits).all()
            first = logits.argmax(-1)
            req.complete_one()
            spec.on_prefill(batch, first)
            pool[0, end] = first[0]
            if end == usable - 129:
                # Measure the cost of scanning the full index without interpreting
                # the acceptance rate on synthetic history as model quality.
                torch.cuda.synchronize()
                t0 = time.perf_counter()
                for _ in range(16):
                    req.widen_pending(3)
                    spec.propose_into([req], pool)
                    step = spec.verify_step(batch_for(req, "verify"), BatchSamplingArgs(None))
                    step.copy_done_event.synchronize()
                    n = int(step.emitted_cpu[0]) + 1
                    req.commit_pending(n)
                    pool[0, req.cached_len] = step.next_tokens_gpu[0, n - 1]
                torch.cuda.synchronize()
                elapsed = time.perf_counter() - t0
                if rank == 0:
                    print(f"NANO_LIMIT synthetic steps=16 start={end} ms_per_step={elapsed * 1000 / 16:.2f}")
                spec.release(req)
                continue
            req.widen_pending(3)
            spec.propose_into([req], pool)
            batch = batch_for(req, "verify")
            batch.features = spec.feature_sink(batch)
            logits = engine.forward_logits(batch)
            assert logits.shape == (4, 262144) and torch.isfinite(logits).all()
            assert engine.model._offset == end + 4
            spec.release(req)
            torch.cuda.synchronize()
            print(f"NANO_LIMIT rank={rank} end={end+4} free_MiB={torch.cuda.mem_get_info()[0]//2**20} "
                  f"peak_reserved_MiB={torch.cuda.max_memory_reserved()//2**20}", flush=True)

    try:
        exercise_high_slots()
        if os.getenv("NEMOCHONK_IO_AB"):
            compare_io()
        for i, (prompt, budget) in enumerate((
            ("What is two plus two?", 96),
            ("List the integers from 1 through 200 separated by commas.", 128),
        )):
            base = generate(prompt, i * 2, False, budget)
            mtp = generate(prompt, i * 2 + 1, True, budget)
            matched = next((j for j, (x, y) in enumerate(zip(base, mtp)) if x != y), min(len(base), len(mtp)))
            if rank == 0:
                print(f"NANO_MTP matched greedy prefix {matched}/{len(base)}", flush=True)
                if traces:
                    first = []
                    for (uid, prefix, role), history in traces.items():
                        if uid != i * 2:
                            continue
                        ref = torch.cat([x for _, x in history])
                        other = torch.empty_like(ref)
                        for pos, x in traces[uid + 1, prefix, role]:
                            if pos >= len(ref):
                                break
                            dest = other[pos:pos + len(x)]
                            dest.copy_(x[:len(dest)])
                        diff = (ref[:matched] - other[:matched]).abs().flatten(1).amax(-1)
                        nz = (diff > 0).nonzero()
                        if len(nz):
                            first.append((int(nz[0, 0]), prefix, role, diff[nz[0, 0]].item(), diff.max().item()))
                    print(f"NANO_MTP first changed residuals {sorted(first, key=lambda row: row[0])[:6]}")
            traces.clear()
            assert base == mtp
        if os.getenv("NEMOCHONK_OPS_AB"):
            compare_ops()
        if os.getenv("NEMOCHONK_VERIFY_AB"):
            compare_verify()
        if os.getenv("NEMOCHONK_DRAFT_AB"):
            compare_draft_graphs()
        if long:
            exercise_long()
    finally:
        engine.shutdown()


@pytest.mark.skipif(not os.getenv("NEMOCHONK_MTP_CHECKPOINT"), reason="requires Nano checkpoint and four GPUs")
def test_mtp_tp4():
    torch.multiprocessing.spawn(_run, args=(os.environ["NEMOCHONK_MTP_CHECKPOINT"],), nprocs=4)
