#!/usr/bin/env python3
"""Train a routing forecaster for --moe-forecaster from captured routing traces.

The forecaster (the "expert draft") predicts which experts every MoE layer will route within
the next W tokens (one head per --windows entry, 8 and 16 by default), from the previous token's
routing history (route), its router inputs and router logits (hidden), or both (hybrid, the
default), plus the next token's embedding from the target's own table. It has no vocabulary
head; its output is one logit per (layer, expert).
On Qwen3.6-35B-A3B traces a 29M-parameter hybrid forecaster with 8- and 16-token heads cut lrfu's
miss rate 19 percent on held-out sequences at 2048 slots.

With --window 0 it trains the per-token variant instead (--horizon tokens ahead), for comparing
the route, hidden and hybrid inputs per horizon; the engine loads window checkpoints only.

    python train_forecaster.py --trace $TRACE --embed embed.npy --windows 8 16 --out forecaster.pt
"""
from __future__ import annotations

import argparse, json, math, os, time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import traces


class Draft(nn.Module):
    """Per-(horizon, layer) logits = prior + low-rank learned residual.

    prior (skip connections, per horizon and layer):
      route family : a[h,l,r] * multihot of token t-r at layer l, r < R   (copy recent routing)
      hidden family: b[h,l] * log-softmax(router logits of token t at layer l)
      both         : c[h,l,e] bias (a learned frequency prior)
    residual: trunk(features) -> rank-W head onto [H, L, E]."""

    def __init__(self, L, E, k, H, inputs, hid_layers, hidden, route_len, width, embed_dim, dropout=0.0):
        super().__init__()
        self.L, self.E, self.k, self.H, self.inputs = L, E, k, H, inputs
        self.dropout = dropout  # functional, so the state-dict keys the engine reads stay the same
        self.hid_layers = hid_layers
        self.R = route_len
        self.bias = nn.Parameter(torch.zeros(H, L, E))
        feats = 0
        if inputs in ("route", "hybrid"):
            self.copy_w = nn.Parameter(torch.full((H, L, route_len), 1.0))
            self.route_emb = nn.Embedding(L * E, width)
            self.route_rnn = nn.GRU(width, width, batch_first=True)
            feats += width
        if inputs in ("hidden", "hybrid"):
            self.logit_w = nn.Parameter(torch.full((H, L), 1.0))
            self.hid_proj = nn.Linear(len(hid_layers) * hidden, width)
            self.lg_proj = nn.Linear(L * E, width)
            feats += 2 * width
        self.tok_proj = nn.Linear(embed_dim, width)
        feats += width
        self.trunk = nn.Sequential(nn.Linear(feats, width), nn.GELU(), nn.Linear(width, width), nn.GELU())
        self.head = nn.Linear(width, H * L * E)
        nn.init.zeros_(self.head.weight); nn.init.zeros_(self.head.bias)

    def forward(self, route=None, hid=None, next_tok=None, logits=None):
        B = next_tok.shape[0]
        out = self.bias.expand(B, -1, -1, -1)
        parts = []
        if self.inputs in ("route", "hybrid"):
            # route: [B, R, L, k] expert ids per layer, oldest first
            mh = torch.zeros(B, self.R, self.L, self.E, device=next_tok.device)
            mh.scatter_(-1, route.long(), 1.0)
            out = out + torch.einsum("hlr,brle->bhle", self.copy_w, mh.flip(1))
            flat = route.long() + (torch.arange(self.L, device=route.device) * self.E)[None, None, :, None]
            # embedding_bag averages without materialising [B, R, L*k, W], which a long history makes huge
            e = F.embedding_bag(flat.reshape(B * self.R, -1), self.route_emb.weight, mode="mean").view(B, self.R, -1)
            _, hN = self.route_rnn(e)
            parts.append(hN[-1])
        if self.inputs in ("hidden", "hybrid"):
            lsm = torch.log_softmax(logits.float(), -1)                 # [B, L, E]
            out = out + self.logit_w[None, :, :, None] * lsm[:, None]
            parts.append(self.hid_proj(hid))
            parts.append(self.lg_proj(torch.softmax(logits.float(), -1).flatten(1)))
        parts.append(self.tok_proj(next_tok))
        z = F.dropout(torch.cat(parts, -1), self.dropout, self.training)
        z = F.dropout(self.trunk(z), self.dropout, self.training)
        return out + self.head(z).view(B, self.H, self.L, self.E)


def build_index(t, holdout_domains, test_frac, seed):
    """Split sequence indices into (train, test): the --holdout-domains sequences, else a seeded
    --test-frac share."""
    rng = np.random.default_rng(seed)
    seqs = list(range(len(t.manifest)))
    if holdout_domains:
        test = [s for s in seqs if t.manifest[s]["domain"] in holdout_domains]
    else:
        order = rng.permutation(seqs)
        test = sorted(order[: max(1, int(len(seqs) * test_frac))].tolist())
    return sorted(set(seqs) - set(test)), sorted(test)


def split_val(train_s, val_frac, seed):
    """Split training sequences into (validation, rest) with their own rng; rest stays shuffled."""
    order = np.random.default_rng(seed + 1).permutation(train_s).tolist()
    n_val = max(1, int(len(order) * val_frac))
    return sorted(order[:n_val]), order[n_val:]


def positions(t, seqs, H, R):
    out = []
    for s in seqs:
        r = t.manifest[s]; a = int(t.starts[s])
        lo = a + max(r["n_prompt"], R)           # decode tokens with a full history window
        hi = a + r["n_total"] - H                 # t+H stays inside the sequence
        if hi > lo:
            out.append(np.arange(lo, hi))
    return np.concatenate(out) if out else np.zeros(0, np.int64)


class Batcher:
    def __init__(self, t, ids_all, hid_layers, H, R, E, dev, embed, need_logits, windows=None, targets=True):
        self.t, self.ids, self.H, self.R, self.E, self.dev = t, ids_all, H, R, E, dev
        self.embed = embed
        self.windows, self.targets = windows, targets
        self.hmaps = [np.asarray(t.hidden_states(l)) for l in hid_layers] if hid_layers else []
        self.lmaps = []
        if need_logits:
            for l in range(ids_all.shape[0]):
                # either logits file carries the warm-up rows, so self.off applies to both
                path = traces.logits_path(t.root, l)
                if path is None:
                    raise FileNotFoundError(f"no router logits for layer {l} in {t.root}; run precompute_logits.py "
                                            "or capture with FREETOKEN_TRACE_LOGITS=1")
                self.lmaps.append(np.memmap(path, dtype=np.float16, mode="r").reshape(-1, E))
        self.off = t.skip_tokens  # the hidden/logit files include warm-up rows before the manifest

    def get(self, pos, need_route, need_hid):
        pos = np.asarray(pos)
        B = len(pos); L, _, k = self.ids.shape
        out = {"next_tok": torch.from_numpy(self.embed[self.t.tok[pos + 1]].astype(np.float32)).to(self.dev)}
        if need_route:
            idx = pos[:, None] - np.arange(self.R)[None, ::-1]          # [B, R] tokens t-R+1..t
            r = self.ids[:, idx, :]                                      # [L, B, R, k]
            out["route"] = torch.from_numpy(r.transpose(1, 2, 0, 3).astype(np.int64)).to(self.dev)
        if need_hid:
            out["hid"] = torch.from_numpy(np.concatenate([m[pos].astype(np.float32) for m in self.hmaps], -1)).to(self.dev)
            out["logits"] = torch.from_numpy(np.stack([m[pos + self.off] for m in self.lmaps], 1)).to(self.dev)
        if not self.targets:
            return out
        tgt = np.zeros((B, self.H, L, self.E), np.float32)
        if self.windows:
            # head h: used anywhere in tokens t+1..t+windows[h] (the eviction forecast)
            for o in range(max(self.windows)):
                ids = self.ids[:, np.minimum(pos + 1 + o, self.ids.shape[1] - 1), :]
                bi = np.broadcast_to(np.arange(B)[None, :, None], ids.shape)
                li = np.broadcast_to(np.arange(L)[:, None, None], ids.shape)
                for h, w in enumerate(self.windows):
                    if o < w:
                        tgt[bi, h, li, ids] = 1.0
        else:
            for h in range(self.H):
                ids = self.ids[:, np.minimum(pos + 1 + h, self.ids.shape[1] - 1), :]  # [L, B, k]; clamped at the trace end
                bi = np.broadcast_to(np.arange(B)[None, :, None], ids.shape)
                li = np.broadcast_to(np.arange(L)[:, None, None], ids.shape)
                tgt[bi, h, li, ids] = 1.0
        out["target"] = torch.from_numpy(tgt).to(self.dev)
        return out


@torch.no_grad()
def evaluate(model, bat, pos, k, ks, need_route, need_hid, bs=512):
    model.eval()
    H, L = model.H, model.L
    hits = {kk: torch.zeros(H, L, device=bat.dev) for kk in ks}
    n = 0
    for a in range(0, len(pos), bs):
        b = bat.get(pos[a:a + bs], need_route, need_hid)
        logits = model(b.get("route"), b.get("hid"), b["next_tok"], b.get("logits"))
        for kk in ks:
            top = logits.topk(kk, -1).indices                            # [B, H, L, kk]
            got = b["target"].gather(-1, top).sum(-1) / k                 # recall per (B, H, L)
            hits[kk] += got.sum(0)
        n += logits.shape[0]
    model.train()
    return {kk: (hits[kk] / n).cpu().numpy() for kk in ks}


@torch.no_grad()
def val_loss(model, bat, pos, need_route, need_hid, bs=512):
    """Unweighted BCE on held-out positions: the checkpoint-selection signal. The forecast is
    used as a probability (the eviction bonus), so calibration matters, not only ranking."""
    model.eval()
    tot, n = 0.0, 0
    for a in range(0, len(pos), bs):
        b = bat.get(pos[a:a + bs], need_route, need_hid)
        logits = model(b.get("route"), b.get("hid"), b["next_tok"], b.get("logits"))
        tot += F.binary_cross_entropy_with_logits(logits, b["target"], reduction="sum").item()
        n += b["target"].numel()
    model.train()
    return tot / n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--trace", required=True); ap.add_argument("--inputs", choices=["route", "hidden", "hybrid"], default="hybrid")
    ap.add_argument("--horizon", type=int, default=4); ap.add_argument("--route-len", type=int, default=4)
    ap.add_argument("--window", type=int, default=None, help="one head on use within the next W tokens (the eviction forecast the engine loads); 0 trains per-token horizons")
    ap.add_argument("--windows", type=int, nargs="+", default=None, help="one head per window, 8 16 unless --window is given; the engine averages them")
    ap.add_argument("--hid-layers", type=int, nargs="+", default=None, help="layers whose router inputs the hidden family reads; default four evenly spaced layers (9 19 29 39 of 40)")
    ap.add_argument("--width", type=int, default=512)
    ap.add_argument("--steps", type=int, default=12000); ap.add_argument("--bs", type=int, default=512)
    ap.add_argument("--lr", type=float, default=2e-3); ap.add_argument("--pos-weight", type=float, default=4.0)
    ap.add_argument("--holdout-domains", nargs="*", default=[]); ap.add_argument("--test-frac", type=float, default=0.2)
    ap.add_argument("--val-frac", type=float, default=0.1, help="training sequences held out to pick the best step")
    ap.add_argument("--train-frac", type=float, default=1.0, help="train on this share of the training sequences (learning curves)")
    ap.add_argument("--eval-every", type=int, default=500); ap.add_argument("--dropout", type=float, default=0.0)
    ap.add_argument("--weight-decay", type=float, default=0.01)
    ap.add_argument("--test-from", default=None, help="use this checkpoint's test sequences (indices into --trace)")
    ap.add_argument("--experts", type=int, default=None, help="routed experts per layer; default the router logits' width"); ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--embed", required=True, help="target embedding table .npy [V, H] (extract_embed.py)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    torch.manual_seed(a.seed)
    if a.windows is None and a.window is None:
        a.windows = [8, 16]
    if a.windows:
        a.horizon, a.window = len(a.windows), max(a.windows)
    elif a.window:
        a.horizon = 1
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    t = traces.load(a.trace)
    a.experts = a.experts or traces.num_experts(t.root)
    if not a.experts:
        ap.error("--experts is needed for a trace without router logits")
    if a.hid_layers is None:
        a.hid_layers = [round(t.num_layers * (i + 1) / 4) - 1 for i in range(4)]
    ids_all = np.asarray(t.ids)                                          # [L, N, k] int16
    L, k, E = t.num_layers, t.top_k, a.experts
    need_route = a.inputs in ("route", "hybrid"); need_hid = a.inputs in ("hidden", "hybrid")
    hid_layers = a.hid_layers if need_hid else []
    train_s, test_s = build_index(t, a.holdout_domains, a.test_frac, a.seed)
    if a.test_from:
        # keep another run's held-out sequences, e.g. after capturing more sequences into the same trace
        test_s = sorted(int(s) for s in torch.load(a.test_from, map_location="cpu", weights_only=True)["test_seqs"])
        train_s = sorted(set(range(len(t.manifest))) - set(test_s))
    # validation and the train-frac subset come from the training sequences with their own rng,
    # so the test sequences (and the eviction evaluation on them) are identical across runs.
    val_s, rest = split_val(train_s, a.val_frac, a.seed)
    train_s = sorted(rest[: max(1, int(round(len(rest) * a.train_frac)))])
    span = max(a.horizon, a.window)
    ptr, pte = positions(t, train_s, span, a.route_len), positions(t, test_s, span, a.route_len)
    pva = positions(t, val_s, span, a.route_len)
    pva = pva[:: max(1, len(pva) // 8000)]
    embed = np.load(a.embed, mmap_mode="r")
    model = Draft(L, E, k, a.horizon, a.inputs, hid_layers, t.hidden, a.route_len, a.width, embed.shape[1], a.dropout).to(dev)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"{a.inputs}: {n_params / 1e6:.1f}M params, train {len(ptr)} pos ({len(train_s)} seqs), "
          f"val {len(val_s)} seqs, test {len(pte)} pos ({len(test_s)} seqs)", flush=True)
    bat = Batcher(t, ids_all, hid_layers, a.horizon, a.route_len, E, dev, embed, need_hid,
                  windows=a.windows or ([a.window] if a.window else None))
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=a.weight_decay)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=a.lr, total_steps=a.steps, pct_start=0.05)
    rng = np.random.default_rng(a.seed)
    pw = torch.tensor(a.pos_weight, device=dev)
    t0 = time.time()
    best = (math.inf, 0, None)                                          # (val loss, step, state on cpu)
    for step in range(1, a.steps + 1):
        b = bat.get(rng.choice(ptr, a.bs), need_route, need_hid)
        logits = model(b.get("route"), b.get("hid"), b["next_tok"], b.get("logits"))
        loss = F.binary_cross_entropy_with_logits(logits, b["target"], pos_weight=pw)
        opt.zero_grad(set_to_none=True); loss.backward(); opt.step(); sched.step()
        if step % a.eval_every == 0 or step == a.steps:
            vl = val_loss(model, bat, pva, need_route, need_hid)
            if vl < best[0]:
                best = (vl, step, {n: v.detach().cpu().clone() for n, v in model.state_dict().items()})
            ev = evaluate(model, bat, pva, k, [k, 2 * k], need_route, need_hid)
            msg = " ".join(f"h{h + 1}:R@{k}={ev[k][h].mean():.3f}/R@{2 * k}={ev[2 * k][h].mean():.3f}" for h in range(a.horizon))
            print(f"step {step} train {loss.item():.4f} val-bce {vl:.5f} {msg} ({time.time() - t0:.0f}s)", flush=True)
    # the last step overfits small trace sets (val loss turns up long before the end), so keep the best
    model.load_state_dict(best[2])
    print(f"best step {best[1]} val-bce {best[0]:.5f}", flush=True)
    ev = evaluate(model, bat, pte, k, [k, (3 * k) // 2, 2 * k, 4 * k], need_route, need_hid)
    res = {"inputs": a.inputs, "params": n_params, "horizon": a.horizon, "holdout_domains": a.holdout_domains,
           "train_frac": a.train_frac, "train_seqs": len(train_s), "train_pos": int(len(ptr)),
           "best_step": best[1], "val_bce": best[0], "test_bce": val_loss(model, bat, pte[:: max(1, len(pte) // 8000)], need_route, need_hid),
           "recall": {str(kk): v.tolist() for kk, v in ev.items()}}
    torch.save({"state": model.state_dict(), "args": vars(a), "result": res, "test_seqs": test_s}, a.out)
    with open(os.path.splitext(a.out)[0] + ".json", "w") as f:
        json.dump(res, f)
    for kk, v in ev.items():
        print(f"final R@{kk}: " + " ".join(f"h{h + 1}={v[h].mean():.3f}" for h in range(a.horizon)), flush=True)


if __name__ == "__main__":
    main()
