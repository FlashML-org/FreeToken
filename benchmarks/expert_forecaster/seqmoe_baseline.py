#!/usr/bin/env python3
"""Route-only sequence baseline in the style of SeqMoE (arXiv 2609.12978), for comparison with
the hybrid window forecaster on the same held-out sequences and the same lrfu mirror.

A causal sequence model reads the routing of the last --ctx tokens and predicts the next token's
experts at every layer. At eval it is rolled out recursively for --steps tokens (each step feeds
its own top-k back in), and the eviction score of an expert is the discounted sum of its rolled-out
use probabilities (probabilistic Belady). A GRU stands in for Mamba2 so the baseline needs no
mamba-ssm install; the default width matches a single-window hybrid forecaster (about 24M
parameters on Qwen3.6-35B-A3B).

Two eviction rules are scored for every forecast: the score alone (victim = lowest score, ties by
recency) and the score as a bonus inside FreeToken's lrfu key, the way the engine uses a forecast.
--compare scores a train_forecaster.py checkpoint trained with the same --seed and --test-frac
under the same rules.

    python seqmoe_baseline.py --trace $TRACE --out seqmoe.pt --compare forecaster.pt
"""
from __future__ import annotations

import argparse, math, time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import evaluate_eviction as ee
import train_forecaster as tf
import traces


class SeqRoute(nn.Module):
    def __init__(self, L, E, width):
        super().__init__()
        self.L, self.E = L, E
        self.emb = nn.Embedding(L * E, width)
        self.rnn = nn.GRU(width, width, batch_first=True)
        self.head = nn.Linear(width, L * E)
        self.register_buffer("off", torch.arange(L) * E)

    def embed(self, ids):                                           # [B, T, L, k] -> [B, T, W]
        # embedding_bag averages without materialising [B, T, L*k, W] (tens of GB at eval batch)
        B, T, L, k = ids.shape
        flat = (ids.long() + self.off[None, None, :, None]).reshape(B * T, L * k)
        return F.embedding_bag(flat, self.emb.weight, mode="mean").view(B, T, -1)

    def forward(self, ids, h=None):
        z, h = self.rnn(self.embed(ids), h)
        return self.head(z), h                                      # [B, T, L*E]


def windows(t, seqs, ctx):
    """Start tokens of (ctx + 1)-token windows inside the decode part of each sequence."""
    out = []
    for s in seqs:
        r = t.manifest[s]; a = int(t.starts[s])
        lo, hi = a + r["n_prompt"], a + r["n_total"] - ctx - 1
        if hi > lo:
            out.append(np.arange(lo, hi))
    return np.concatenate(out) if out else np.zeros(0, np.int64)


def batch(ids, starts, ctx, E, dev):
    idx = starts[:, None] + np.arange(ctx + 1)[None]                 # [B, ctx+1]
    r = torch.from_numpy(ids[:, idx, :].transpose(1, 2, 0, 3).astype(np.int64)).to(dev)  # [B, ctx+1, L, k]
    B, T1, L, k = r.shape
    tgt = torch.zeros(B, T1 - 1, L, E, device=dev)
    tgt.scatter_(-1, r[:, 1:], 1.0)
    return r[:, :-1], tgt.flatten(2)


@torch.no_grad()
def val_loss(model, ids, starts, ctx, E, dev):
    model.eval(); tot = n = 0.0
    for a in range(0, len(starts), 64):
        x, y = batch(ids, starts[a:a + 64], ctx, E, dev)
        logits, _ = model(x)
        tot += F.binary_cross_entropy_with_logits(logits, y, reduction="sum").item(); n += y.numel()
    model.train()
    return tot / n


@torch.no_grad()
def rollout_scores(model, t, ids, token_idx, ctx, steps, gamma, k, dev):
    """Score for token t: sum_{tau<steps} gamma^tau P(use at t+tau), from routing up to t-1.
    History before the sequence start repeats the first token (short-context positions)."""
    L, E = model.L, model.E
    seq = t.seq_of_token()[token_idx]
    first = t.starts[seq]
    out = np.zeros((len(token_idx), L * E), np.float32)
    norm = sum(gamma ** i for i in range(steps))
    model.eval()
    for a in range(0, len(token_idx), 512):
        ti = token_idx[a:a + 512]; fs = first[a:a + 512]
        hist = np.maximum(ti[:, None] - ctx + np.arange(ctx)[None], fs[:, None])   # t-ctx .. t-1
        x = torch.from_numpy(ids[:, hist, :].transpose(1, 2, 0, 3).astype(np.int64)).to(dev)
        z, h = model.rnn(model.embed(x))
        cur = model.head(z[:, -1])                                    # prediction for token t (head on the last step only)
        acc = torch.zeros(len(ti), L * E, device=dev)
        for tau in range(steps):
            acc += (gamma ** tau) * torch.sigmoid(cur)
            if tau + 1 < steps:
                nxt = cur.view(-1, L, E).topk(k, -1).indices          # feed its own top-k back
                logits, h = model(nxt[:, None], h)
                cur = logits[:, -1]
        out[a:a + 512] = (acc / norm).cpu().numpy()
    return out


def score(calls, first, L, E, C, cf, F_, label, betas, W, age):
    none = np.zeros((1, 1), np.int32)
    h, act = ee.replay(calls, first, L, E, C, W, age, cf, none, False)
    print(f"C={C} {label:28s} lrfu                 miss {1 - h / act:.4f}", flush=True)
    for b in betas:
        h, act = ee.replay(calls, first, L, E, C, W, age, cf, ee.bonus_table(F_, b * L), True)
        print(f"C={C} {label:28s} lrfu + bonus {b:<7g} miss {1 - h / act:.4f}", flush=True)
    # the score decides and recency breaks near-ties: no frequency term, a bonus near the int32 limit
    h, act = ee.replay(calls, first, L, E, C, 0, age, cf, ee.bonus_table(F_, 2.0e9), True)
    print(f"C={C} {label:28s} score only           miss {1 - h / act:.4f}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--trace", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--width", type=int, default=896); ap.add_argument("--ctx", type=int, default=64)
    ap.add_argument("--train-steps", type=int, default=6000); ap.add_argument("--bs", type=int, default=64)
    ap.add_argument("--lr", type=float, default=2e-3); ap.add_argument("--pos-weight", type=float, default=4.0)
    ap.add_argument("--steps", type=int, default=8, help="recursive rollout length at eval")
    ap.add_argument("--gammas", type=float, nargs="+", default=[0.8, 0.9])
    ap.add_argument("--slots", type=int, nargs="+", default=[2048])
    ap.add_argument("--betas", type=float, nargs="+", default=[32, 128, 512])
    ap.add_argument("--freq-weight", type=int, default=32, help="as ft serve --moe-cache-freq-weight")
    ap.add_argument("--age-period", type=int, default=128, help="as ft serve --moe-cache-age-period")
    ap.add_argument("--experts", type=int, default=None, help="routed experts per layer; default the router logits' width"); ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--test-frac", type=float, default=0.2); ap.add_argument("--val-frac", type=float, default=0.1)
    ap.add_argument("--compare", default=None, help="a window forecaster checkpoint to score under the same rules")
    ap.add_argument("--eval-only", action="store_true")
    a = ap.parse_args()
    torch.manual_seed(a.seed)
    dev = "cuda"
    t = traces.load(a.trace)
    a.experts = a.experts or traces.num_experts(t.root)
    if not a.experts:
        ap.error("--experts is needed for a trace without router logits")
    ids = np.asarray(t.ids)
    L, k, E = t.num_layers, t.top_k, a.experts
    # the same test sequences as train_forecaster.py with the same seed, and its validation split
    train_s, test_s = tf.build_index(t, [], a.test_frac, a.seed)
    val_s, rest = tf.split_val(train_s, a.val_frac, a.seed)
    train_s = sorted(rest)
    model = SeqRoute(L, E, a.width).to(dev)
    print(f"seq route model: {sum(p.numel() for p in model.parameters()) / 1e6:.1f}M params, ctx {a.ctx}", flush=True)
    if not a.eval_only:
        wtr, wva = windows(t, train_s, a.ctx), windows(t, val_s, a.ctx)
        wva = wva[:: max(1, len(wva) // 1500)]
        opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.01)
        sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=a.lr, total_steps=a.train_steps, pct_start=0.05)
        rng = np.random.default_rng(a.seed); pw = torch.tensor(a.pos_weight, device=dev)
        best = (math.inf, 0, None); t0 = time.time()
        for step in range(1, a.train_steps + 1):
            x, y = batch(ids, rng.choice(wtr, a.bs), a.ctx, E, dev)
            logits, _ = model(x)
            loss = F.binary_cross_entropy_with_logits(logits, y, pos_weight=pw)
            opt.zero_grad(set_to_none=True); loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step(); sched.step()
            if step % 500 == 0 or step == a.train_steps:
                vl = val_loss(model, ids, wva, a.ctx, E, dev)
                if vl < best[0]:
                    best = (vl, step, {n: v.detach().cpu().clone() for n, v in model.state_dict().items()})
                print(f"step {step} train {loss.item():.4f} val-bce {vl:.5f} ({time.time() - t0:.0f}s)", flush=True)
        model.load_state_dict(best[2])
        print(f"best step {best[1]} val-bce {best[0]:.5f}", flush=True)
        torch.save({"state": model.state_dict(), "args": vars(a), "test_seqs": test_s}, a.out)
    else:
        model.load_state_dict(torch.load(a.out, map_location="cpu", weights_only=True)["state"])

    mask = np.zeros(int(t.lens.sum()), bool)
    for s in test_s:
        r = t.manifest[s]; st = int(t.starts[s])
        mask[st + r["n_prompt"]: st + r["n_total"]] = True
    token_idx = np.flatnonzero(mask)
    sel = ids[:, mask, :].astype(np.int64)
    calls = np.ascontiguousarray((sel + (np.arange(L) * E)[:, None, None]).transpose(1, 0, 2).reshape(-1, k))
    cf = min(2000, len(token_idx) // 5) * L
    seq = t.seq_of_token()[token_idx]
    first = np.concatenate([[True], seq[1:] != seq[:-1]])  # each request's first decode token
    no_hist = token_idx - t.starts[seq] < 4                # the engine gives no bonus before R=4 tokens
    print(f"{len(test_s)} held-out sequences, {len(token_idx)} decode tokens", flush=True)
    for g in a.gammas:
        S = rollout_scores(model, t, ids, token_idx, a.ctx, a.steps, g, k, dev)
        S[no_hist] = 0
        for C in a.slots:
            score(calls, first, L, E, C, cf, S, f"seq-route {a.steps}-step g={g}", a.betas, a.freq_weight, a.age_period)
        del S
    if a.compare:
        ck = torch.load(a.compare, map_location="cpu", weights_only=True)
        assert sorted(ck["test_seqs"]) == sorted(test_s), "compare checkpoint was trained on a different split"
        Fh = ee.forecasts(ck, t, token_idx, dev)
        for C in a.slots:
            score(calls, first, L, E, C, cf, Fh, f"window{ck['args'].get('window')} {ck['args']['inputs']}", a.betas,
                  a.freq_weight, a.age_period)


if __name__ == "__main__":
    main()
