#!/usr/bin/env python3
"""Generate completions for a prompt set through a running FreeToken server (/v1/completions).

The chat template is applied here with the checkpoint's tokenizer so the exact prompt text is
known; completions are sampled with the model's recommended thinking-mode settings. Resumable:
ids already in the output file are skipped.

    python generate.py --server http://127.0.0.1:30000 --model $CKPT --prompts prompts.jsonl \
        --out gen.jsonl --concurrency 4
"""
import argparse, asyncio, importlib.util, json, os, time

import aiohttp
from transformers import AutoTokenizer


def load_encoder(path):
    spec = importlib.util.spec_from_file_location("model_encoding", path)
    mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
    return mod.encode_messages


def render(tok, encode, prompt):
    msgs = [{"role": "user", "content": prompt}]
    if encode:
        return encode(msgs, thinking_mode="thinking")
    return tok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False)


async def one(session, url, model_id, rec, tok, encode, a, sem, out_f, lock, stats):
    async with sem:
        text = render(tok, encode, rec["prompt"])
        body = {"model": model_id, "prompt": text, "max_tokens": a.max_tokens, "temperature": a.temperature,
                "top_p": a.top_p, "top_k": a.top_k, "stream": False}
        t0 = time.time()
        async with session.post(url + "/v1/completions", json=body, timeout=aiohttp.ClientTimeout(total=3600)) as r:
            js = await r.json()
        ch = js["choices"][0]
        row = {"id": rec["id"], "domain": rec["domain"], "prompt_text": text, "completion_text": ch["text"],
               "finish_reason": ch.get("finish_reason"), "usage": js.get("usage"), "seconds": time.time() - t0}
        async with lock:
            out_f.write(json.dumps(row) + "\n"); out_f.flush()
            stats["done"] += 1
            stats["tokens"] += (js.get("usage") or {}).get("completion_tokens", 0)
            el = time.time() - stats["t0"]
            print(f"[{stats['done']}/{stats['n']}] {rec['id']} {row['usage']} agg {stats['tokens'] / el:.1f} tok/s", flush=True)


async def main_async(a):
    tok = AutoTokenizer.from_pretrained(a.model)
    encode = load_encoder(a.encoder) if a.encoder else None
    done = set()
    if os.path.exists(a.out):
        done = {json.loads(l)["id"] for l in open(a.out) if l.strip()}
    recs = [json.loads(l) for l in open(a.prompts) if l.strip()]
    recs = [r for r in recs if r["id"] not in done]
    async with aiohttp.ClientSession() as s:
        async with s.get(a.server + "/v1/models") as r:
            model_id = (await r.json())["data"][0]["id"]
        sem, lock = asyncio.Semaphore(a.concurrency), asyncio.Lock()
        stats = {"done": 0, "tokens": 0, "n": len(recs), "t0": time.time()}
        with open(a.out, "a") as out_f:
            await asyncio.gather(*(one(s, a.server, model_id, r, tok, encode, a, sem, out_f, lock, stats) for r in recs))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--server", required=True); ap.add_argument("--model", required=True)
    ap.add_argument("--prompts", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--concurrency", type=int, default=4); ap.add_argument("--max-tokens", type=int, default=1536)
    ap.add_argument("--temperature", type=float, default=0.6); ap.add_argument("--top-p", type=float, default=0.95)
    ap.add_argument("--top-k", type=int, default=20)
    ap.add_argument("--encoder", default=None, help="a model encoding module with encode_messages (DeepSeek-V4), instead of the chat template")
    asyncio.run(main_async(ap.parse_args()))


if __name__ == "__main__":
    main()
