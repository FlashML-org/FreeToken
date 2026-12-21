#!/usr/bin/env python3
"""Held-out eviction test for a trained forecaster: replays the forecaster's test sequences
through a mirror of FreeToken's lrfu admission with and without the forecast bonus (key = last
touch + W x decayed count + round(beta x L x P(use within the window)), W = --freq-weight, beta
in tokens of recency per unit probability). Like the engine it takes a call's misses in ascending id order,
adds the bonus in integer steps, and empties slots [0, 2E) with usage 0 at each sequence's first
decode token, where the engine's overlapped prefill has streamed every layer through them. Each
token's forecast reads its own sequence's last R tokens, as the engine's prefill seeds them, and
a token with fewer than R tokens of its sequence before it gets no bonus, as in the engine.
Hits are counted after the first min(2000, 20 percent) held-out decode tokens, so the cache is
warm; --freq-weight and --age-period default to the serve defaults (--moe-cache-freq-weight 32,
--moe-cache-age-period 128).

Left out: the prefetch, prefill admissions (DSV4 short chunks), and float differences between
train_forecaster.Draft and the engine's unrolled step. Needs numba.

    python evaluate_eviction.py --trace $TRACE --forecaster forecaster.pt --slots 2048
"""
import argparse

import numpy as np
import torch
from numba import njit

import train_forecaster as tf
import traces


@njit(cache=True)
def replay(calls, first, L, E, C, W, age, count_from, bonus, use_bonus):
    n_ids = L * E
    slot_for_id = np.full(n_ids, -1, np.int64)
    id_of_slot = np.full(C, -1, np.int64)
    usage = np.zeros(C, np.int64)
    freq = np.zeros(n_ids, np.int64)
    layer_calls = np.zeros(L, np.int64)
    k = calls.shape[1]
    miss = np.empty(k, np.int64)
    hits = 0; active = 0; step = 0
    for c in range(calls.shape[0]):
        t = c // L; l = c - t * L; base = l * E
        if l == 0 and first[t]:
            # a new request: its prefill streamed through slots [0, 2E) and left them empty
            for s in range(min(2 * E, C)):
                oid = id_of_slot[s]
                if oid >= 0:
                    slot_for_id[oid] = -1
                id_of_slot[s] = -1; usage[s] = 0
        step += 1
        nm = 0
        for j in range(k):
            fid = calls[c, j]; s = slot_for_id[fid]
            if c >= count_from:
                active += 1
            if s >= 0:
                usage[s] = step
                if c >= count_from:
                    hits += 1
            else:
                miss[nm] = fid; nm += 1
            freq[fid] += 1
        layer_calls[l] += 1
        if age > 0 and layer_calls[l] % age == 0:
            for e in range(E):
                freq[base + e] >>= 1
        for fid in np.sort(miss[:nm]):  # ascending id, the kernel's rank order
            best = -1; bk = 0
            for s in range(C):
                if usage[s] == step:
                    continue
                oid = id_of_slot[s]
                key = usage[s]
                if oid >= 0:
                    key += W * freq[oid]
                    if use_bonus:
                        key += bonus[t, oid]
                if best < 0 or key < bk:
                    bk = key; best = s
            oid = id_of_slot[best]
            if oid >= 0:
                slot_for_id[oid] = -1
            id_of_slot[best] = fid; slot_for_id[fid] = best; usage[best] = step
    return hits, active


def bonus_table(F, beta_steps):
    """The engine's int32 bonus per token and (layer, expert): P x beta x L in float32, rounded
    half to even as torch.round does. Chunked to bound the float temporary."""
    out = np.empty(F.shape, np.int32)
    for a in range(0, len(F), 4096):
        out[a:a + 4096] = np.rint(F[a:a + 4096] * np.float32(beta_steps)).astype(np.int32)
    return out


@torch.no_grad()
def forecasts(ckpt, t, token_idx, dev):
    a = argparse.Namespace(**ckpt["args"])
    embed = np.load(a.embed, mmap_mode="r")
    L, k, E = t.num_layers, t.top_k, a.experts
    need_route = a.inputs in ("route", "hybrid"); need_hid = a.inputs in ("hidden", "hybrid")
    hid_layers = a.hid_layers if need_hid else []
    model = tf.Draft(L, E, k, a.horizon, a.inputs, hid_layers, t.hidden, a.route_len, a.width, embed.shape[1]).to(dev)
    model.load_state_dict(ckpt["state"]); model.eval()
    bat = tf.Batcher(t, np.asarray(t.ids), hid_layers, a.horizon, a.route_len, E, dev, embed, need_hid, targets=False)
    seq = t.seq_of_token()[token_idx]
    src = np.maximum(token_idx - 1, t.starts[seq] + a.route_len - 1)
    F = np.zeros((len(token_idx), L * E), np.float32)
    for b0 in range(0, len(token_idx), 512):
        b = bat.get(np.minimum(src[b0:b0 + 512], int(t.lens.sum()) - 2), need_route, need_hid)
        # a multi-window checkpoint has one head per window; the engine averages their probabilities
        F[b0:b0 + 512] = torch.sigmoid(model(b.get("route"), b.get("hid"), b["next_tok"], b.get("logits"))).mean(1).flatten(1).cpu().numpy()
    F[token_idx - t.starts[seq] < a.route_len] = 0  # the engine's step zeroes these (history < R)
    return F


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--trace", required=True); ap.add_argument("--forecaster", required=True)
    ap.add_argument("--slots", type=int, nargs="+", default=[2048])
    ap.add_argument("--betas", type=float, nargs="+", default=[8, 32, 128, 512])
    ap.add_argument("--freq-weight", type=int, default=32, help="as ft serve --moe-cache-freq-weight")
    ap.add_argument("--age-period", type=int, default=128, help="as ft serve --moe-cache-age-period")
    a = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    t = traces.load(a.trace)
    ck = torch.load(a.forecaster, map_location="cpu", weights_only=True)
    mask = np.zeros(int(t.lens.sum()), bool)
    for s in ck["test_seqs"]:
        r = t.manifest[s]; st = int(t.starts[s])
        mask[st + r["n_prompt"]: st + r["n_total"]] = True
    token_idx = np.flatnonzero(mask)
    L, E = t.num_layers, ck["args"]["experts"]
    ids = np.asarray(t.ids)[:, mask, :].astype(np.int64)
    calls = np.ascontiguousarray((ids + (np.arange(L) * E)[:, None, None]).transpose(1, 0, 2).reshape(-1, ids.shape[2]))
    seq = t.seq_of_token()[token_idx]
    first = np.concatenate([[True], seq[1:] != seq[:-1]])  # each sequence's first decode token
    F = forecasts(ck, t, token_idx, dev)
    cf = min(2000, len(token_idx) // 5) * L
    print(f"{len(ck['test_seqs'])} held-out sequences, {len(token_idx)} decode tokens")
    none = np.zeros((1, 1), np.int32)
    res = {(C, None): replay(calls, first, L, E, C, a.freq_weight, a.age_period, cf, none, False) for C in a.slots}
    for beta in a.betas:
        B = bonus_table(F, beta * L)  # one table at a time: it is as large as F
        for C in a.slots:
            res[C, beta] = replay(calls, first, L, E, C, a.freq_weight, a.age_period, cf, B, True)
    for C in a.slots:
        h, act = res[C, None]
        print(f"C={C} lrfu                    miss {1 - h / act:.4f}")
        for beta in a.betas:
            h, act = res[C, beta]
            print(f"C={C} lrfu + forecast beta={beta:<5g} miss {1 - h / act:.4f}")


if __name__ == "__main__":
    main()
