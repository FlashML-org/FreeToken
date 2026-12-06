"""DSpark draft on the real checkpoint (``FREETOKEN_INKLING2_MODEL``).

The draft's context K/V live on extra layers of the target's KV pool and its block attention reads them through the
page table, so three things can silently go wrong, each of which only lowers the acceptance: the slots a local layer
reads (a window that starts at the wrong position), the paged read itself (layout, kernel), and the reuse across
requests (a prefix hit whose draft context was freed or never kept). The first is checked on the index alone, the
second against a dense fp32 attention over the same context, the third against a cold prefill chunked at the hit,
which the draft must match bit for bit.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys

import pytest
import torch

from freetoken.spec.dspark.proposer import window_context

CHECKPOINT = os.environ.get("FREETOKEN_INKLING2_MODEL", "")


def needs_checkpoint(test):
    for mark in (pytest.mark.needs_weights, pytest.mark.slow,
                 pytest.mark.skipif(not os.path.exists(os.path.join(CHECKPOINT, "config.json")), reason="FREETOKEN_INKLING2_MODEL not set")):
        test = mark(test)
    return test


@pytest.mark.parametrize("start", [0, 1, 7, 8, 9, 30])
def test_a_local_layer_reads_the_window_before_its_block(start):
    window, width = 8, 32
    table = (torch.arange(3 * width, dtype=torch.int32) + 1000).view(3, width)
    rows, starts = torch.tensor([2, 0]), torch.tensor([start, 3])
    indptr, slots, lengths = window_context(table, rows, starts, window, lambda s: s + 5)
    for i, (row, p) in enumerate(zip(rows.tolist(), starts.tolist())):
        got = slots[int(indptr[i]) : int(indptr[i]) + int(lengths[i])].tolist()
        assert got == [int(table[row, q]) + 5 for q in range(max(0, p - window), p)], (row, p)


SCRIPT = r'''
import json, sys
import torch
from freetoken.core import SamplingParams
from freetoken.llm import LLM

llm = LLM(sys.argv[1], moe_strategy="fused", max_running_req=4, memory_ratio=0.85, cuda_graph_max_bs=0, speculative_algorithm="dspark")
assert llm.config.cache_type == "swa_radix", llm.config.cache_type
proposer = llm.engine.spec.proposer
draft, c = proposer.draft, proposer.draft_config
features, first = [], []
on_prefill, propose = proposer.on_prefill, proposer.propose


def capture_prefill(batch, next_tokens_gpu):
    sink = proposer.pending_prefill[0]
    features.append((sink.buffer.clone(), batch.positions[: sink.buffer.shape[0]].long().clone()))
    return on_prefill(batch, next_tokens_gpu)


def dense(p):
    """attend() over the context of positions [0, p) recomputed from the captured prefill features, without the pool."""
    F = torch.cat([f for f, _ in features])
    pos = torch.cat([q for _, q in features])
    keep = pos < p
    F, pos = F[keep], pos[keep]

    def attend(layer, q, k, v):
        lo = max(0, p - c.window) if layer in c.local_layers else 0
        kc, vc = draft.context_kv(layer, draft.mix(F[pos >= lo])[layer], pos[pos >= lo])
        group = c.num_heads // c.num_kv_heads
        K = torch.cat([kc, k]).float().repeat_interleave(group, dim=1)
        V = torch.cat([vc, v]).float().repeat_interleave(group, dim=1)
        s = torch.einsum("qhd,khd->hqk", q.float(), K) * c.head_dim**-0.5
        return torch.einsum("hqk,khd->qhd", torch.softmax(s, -1), V).to(q.dtype)

    return attend


def capture_propose(reqs, rows, pending):
    out = propose(reqs, rows, pending)
    if not first:
        p = reqs[0].cached_len
        starts = torch.tensor([p], device=proposer.device)
        positions = p + torch.arange(proposer.block, device=proposer.device)
        anchor = pending.to(torch.int64)
        paged = draft.forward_block(anchor, positions, proposer.block_attention(rows, starts))
        # a prefix hit's context came from an earlier request, whose features are not captured here
        cold = int(torch.cat([q for _, q in features]).min()) == 0
        ref = draft.forward_block(anchor, positions, dense(p)) if cold else None
        first.append((paged.float().cpu(), None if ref is None else ref.float().cpu(), out.draft_token_ids.tolist()))
    return out


proposer.on_prefill, proposer.propose = capture_prefill, capture_propose
tok = llm.tokenizer
ids = lambda text: tok.encode(text, add_special_tokens=False)
user = lambda text: ids("<|message_user|><|content_text|>" + text + "<|end_message|>")
budget = llm.prefill_budget


def run(prompt, chunk=None):
    """(first proposal: paged hidden, dense hidden, drafts) and the prefix hit"""
    features.clear()
    first.clear()
    admissions = []
    report = llm._report_prompt_admissions
    llm._report_prompt_admissions = lambda batch: (admissions.extend(cached for _, _, cached in batch.prompt_admissions or []), report(batch))[1]
    llm.prefill_budget = chunk or budget
    try:
        llm.generate([prompt], SamplingParams(temperature=0.0, max_tokens=4))
    finally:
        llm.prefill_budget = budget
        llm._report_prompt_admissions = report
    return first[0], admissions[0]


def price_list(question):
    # longer than the 1024-token window, so the local draft layers read a window that starts past position 0
    items = " ".join(f"Item {i} costs {i * 7 % 101} coins." for i in range(260))
    return user("You are a careful shopkeeper. Here is the price list: " + items + " " + question)


llm.cache_manager.flush()
(paged, ref, drafts), _ = run(price_list("What does item 5 cost?"))
print("RESULT " + json.dumps({"name": "window", "rel": float((paged - ref).norm() / ref.norm())}), flush=True)

llm.cache_manager.flush()
a = price_list("What does item 3 cost?")
run(a)
b = a + user("Also, which item is the cheapest?")
(warm, _, warm_drafts), hit = run(b)
llm.cache_manager.flush()
(cold, _, cold_drafts), _ = run(b, chunk=hit)
print("RESULT " + json.dumps({"name": "cross_request", "hit": hit, "expect": len(a), "bitwise": bool(torch.equal(warm, cold)),
                              "drafts_equal": warm_drafts == cold_drafts}), flush=True)
'''


@pytest.fixture(scope="module")
def results() -> dict:
    run = subprocess.run(
        [sys.executable, "-c", SCRIPT, CHECKPOINT],
        capture_output=True, text=True, timeout=1800, env={**os.environ, "PYTHONPATH": os.environ.get("PYTHONPATH", "")},
    )
    assert run.returncode == 0, run.stderr[-3000:]
    rows = [json.loads(line[len("RESULT "):]) for line in run.stdout.splitlines() if line.startswith("RESULT ")]
    return {row["name"]: row for row in rows}


@needs_checkpoint
def test_the_paged_draft_attention_matches_a_dense_one(results):
    # the bf16 extend kernel against fp32 dense attention
    assert results["window"]["rel"] < 2e-2, results["window"]


@needs_checkpoint
def test_a_prefix_hit_keeps_the_draft_context_of_the_cached_tokens(results):
    row = results["cross_request"]
    assert row["hit"] == row["expect"], row
    assert row["bitwise"] and row["drafts_equal"], row
