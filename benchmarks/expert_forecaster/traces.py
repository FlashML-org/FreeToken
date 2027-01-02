"""Load captured routing traces (written by freetoken/moe/trace.py, driven by capture.py).

A trace dir holds prefill_len.bin (int32 per recorded call), prefill_tok.bin (int32 per token),
prefill_ids_Lxx.bin (int16 [N, k]), prefill_w_Lxx.bin (fp16 [N, k]), optionally
prefill_h_Lxx.bin (fp16 [N, H], every layer or the FREETOKEN_TRACE_HIDDEN subset),
prefill_logits_Lxx.bin (fp16 [N, E], FREETOKEN_TRACE_LOGITS=1) or logits_Lxx.bin
(precompute_logits.py), and manifest.jsonl ({id, domain, n_prompt, n_total, n_calls} per
sequence, in the same order). Every per-token file also holds the rows of leading warm-up calls
(``skip_tokens``) and of any calls after the manifest's last row. The per-layer hidden and logits
files are memory-mapped; ids and tokens are loaded into memory.
"""
from __future__ import annotations

import glob, json, os
from dataclasses import dataclass

import numpy as np


@dataclass
class Trace:
    root: str
    lens: np.ndarray          # int32 [S] tokens per sequence
    starts: np.ndarray        # int64 [S] first token of each sequence in the flat arrays
    manifest: list            # per sequence dict
    ids: np.ndarray           # int16 [L, N, k], loaded
    num_layers: int
    top_k: int
    hidden: int
    tok: np.ndarray           # int32 [N]
    skip_tokens: int = 0      # rows of leading warm-up calls in every per-token file

    def hidden_states(self, l):
        path = os.path.join(self.root, f"prefill_h_L{l:02d}.bin")
        m = np.memmap(path, dtype=np.float16, mode="r").reshape(-1, self.hidden)
        return m[self.skip_tokens:]  # rows aligned with the manifest's tokens

    def seq_of_token(self):
        out = np.empty(self.lens.sum(), dtype=np.int32)
        for s in range(len(self.lens)):
            out[self.starts[s]: self.starts[s] + self.lens[s]] = s
        return out


def logits_path(root, layer):
    """Router logits of one layer, fp16 [rows, E] with the same rows as the ids (warm-up rows
    included, so index them past ``skip_tokens``): precompute_logits.py's logits_Lxx.bin, else
    the recorder's prefill_logits_Lxx.bin, else None."""
    for name in (f"logits_L{layer:02d}.bin", f"prefill_logits_L{layer:02d}.bin"):
        path = os.path.join(root, name)
        if os.path.exists(path):
            return path
    return None


def num_experts(root):
    """Routed experts per layer, from the width of layer 0's router logits; None without them."""
    path = logits_path(root, 0)
    if path is None:
        return None
    return _row_width(path, 2, os.path.getsize(os.path.join(root, "prefill_tok.bin")) // 4)


def _first_call(calls, man):
    """Index of the manifest's first call in prefill_len.bin: the offset where consecutive runs of
    each row's n_calls calls sum to its n_total. Earlier calls are warm-up, later ones unmanifested."""
    n_calls = np.array([r.get("n_calls", 1) for r in man], dtype=np.int64)
    n_total = np.array([r["n_total"] for r in man], dtype=np.int64)
    first = np.concatenate([[0], np.cumsum(n_calls)[:-1]])
    cs = np.concatenate([[0], np.cumsum(calls, dtype=np.int64)])
    for off in range(0, len(calls) - int(n_calls.sum()) + 1):
        if np.array_equal(cs[off + first + n_calls] - cs[off + first], n_total):
            return off
    raise ValueError(f"manifest ({len(man)} sequences, {int(n_calls.sum())} calls) does not align with "
                     f"the {len(calls)} captured calls")


def _row_width(path, itemsize, rows):
    """Values per row of a per-token file that holds one row for each recorded token."""
    n = os.path.getsize(path) // itemsize
    if n % rows:
        raise ValueError(f"{path}: {n} values do not split into {rows} rows (a partial write?)")
    return n // rows


def load(root):
    calls = np.fromfile(os.path.join(root, "prefill_len.bin"), dtype=np.int32)
    man = [json.loads(l) for l in open(os.path.join(root, "manifest.jsonl")) if l.strip()]
    # align on the raw calls first, then merge each row's chunked calls into one sequence
    off = _first_call(calls, man)
    skip_tokens = int(calls[:off].sum())
    lens = np.array([r["n_total"] for r in man], dtype=np.int32)
    N = int(lens.sum())
    rows = int(calls.sum())  # every recorded token, including warm-up and unmanifested calls
    layers = sorted(glob.glob(os.path.join(root, "prefill_ids_L*.bin")))
    L = len(layers)
    k = _row_width(layers[0], 2, rows)
    ids = np.stack([np.memmap(p, dtype=np.int16, mode="r").reshape(-1, k)[skip_tokens: skip_tokens + N] for p in layers])
    tok = np.fromfile(os.path.join(root, "prefill_tok.bin"), dtype=np.int32)[skip_tokens: skip_tokens + N]
    H = 0
    hps = sorted(glob.glob(os.path.join(root, "prefill_h_L*.bin")))
    if hps:
        H = _row_width(hps[0], 2, rows)
    starts = np.concatenate([[0], np.cumsum(lens)[:-1]]).astype(np.int64)
    return Trace(root, lens, starts, man, ids, L, k, H, tok, skip_tokens)
