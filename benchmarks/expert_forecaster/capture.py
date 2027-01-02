#!/usr/bin/env python3
"""Replay generated sequences through prefill to capture per-layer routing and router inputs.

Each sequence (prompt + completion, re-tokenized, capped at --max-len) is sent as a text prompt
(the server takes no token ids) with max_tokens=1 to a server started with FREETOKEN_TRACE_DIR
set (see freetoken/moe/trace.py); one request at a time, so each prefill call is one sequence
(no chunking below the server's extend limit). Writes <trace_dir>/manifest.jsonl with id,
domain, n_prompt, n_total, n_calls in send order, which is the order of prefill_len.bin.

    python capture.py --server http://127.0.0.1:30000 --model $CKPT --gen gen.jsonl \
        --trace-dir $TRACE --max-len 8000
"""
import argparse, json, os, sys, time

import numpy as np

import requests
from transformers import AutoTokenizer


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--server", required=True); ap.add_argument("--model", required=True)
    ap.add_argument("--gen", required=True); ap.add_argument("--trace-dir", required=True)
    ap.add_argument("--max-len", type=int, default=8000); ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    tok = AutoTokenizer.from_pretrained(a.model)
    model_id = requests.get(a.server + "/v1/models").json()["data"][0]["id"]
    rows = [json.loads(l) for l in open(a.gen) if l.strip()]
    if a.limit:
        rows = rows[: a.limit]
    enable = os.path.join(a.trace_dir, "ENABLE")
    open(enable, "w").close()
    t0 = time.time(); total = 0
    len_path = os.path.join(a.trace_dir, "prefill_len.bin")

    def n_calls():
        return os.path.getsize(len_path) // 4 if os.path.exists(len_path) else 0

    # left on after a crash, recording would add unmanifested calls that traces.py cannot align
    try:
        with open(os.path.join(a.trace_dir, "manifest.jsonl"), "a") as man:
            for i, r in enumerate(rows):
                text = r["prompt_text"] + r["completion_text"]
                ids = tok(text, add_special_tokens=False)["input_ids"]
                if len(ids) > a.max_len:
                    text = tok.decode(ids[: a.max_len])
                # the server encodes a raw-string prompt with the tokenizer's special tokens
                n_prompt = len(tok(r["prompt_text"])["input_ids"])
                before = n_calls()
                js = requests.post(a.server + "/v1/completions", json={"model": model_id, "prompt": text, "max_tokens": 1, "temperature": 0.0}, timeout=600).json()
                if "choices" not in js:
                    print("error", r["id"], js); continue
                for _ in range(100):
                    if n_calls() > before:
                        break
                    time.sleep(0.05)
                if n_calls() == before:
                    sys.exit(f"{r['id']}: no prefill calls recorded; is the server running with "
                             f"FREETOKEN_TRACE_DIR={a.trace_dir} and an offload MoE strategy?")
                got = np.fromfile(len_path, dtype=np.int32)[before:]
                if len(got) != 1:
                    print(f"warning {r['id']}: {len(got)} prefill calls captured (chunked?) {got.tolist()}")
                n_total = int(got.sum())
                man.write(json.dumps({"id": r["id"], "domain": r["domain"], "n_prompt": min(n_prompt, n_total), "n_total": n_total, "n_calls": int(len(got))}) + "\n"); man.flush()
                total += n_total
                print(f"[{i + 1}/{len(rows)}] {r['id']} {n_total} tok, {total / (time.time() - t0):.0f} tok/s", flush=True)
    finally:
        os.remove(enable)


if __name__ == "__main__":
    main()
