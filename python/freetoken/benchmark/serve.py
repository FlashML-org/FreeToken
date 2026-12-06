"""``ft bench serve``: end-to-end speed of a running ``ft serve``, measured at the client."""

from __future__ import annotations

import argparse
import itertools
import json
import os
import random
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path

import numpy as np

WORKLOADS = ("aime", "gsm8k", "random")
# same names as vllm bench serve: openai = raw prompt on /v1/completions, openai-chat = chat template
BACKENDS = {"openai": "/v1/completions", "openai-chat": "/v1/chat/completions"}
BOXED = "Please reason step by step, and put your final answer within \\boxed{}."
WARMUP_OUTPUT_LEN = 256
GSM8K_URL = "https://raw.githubusercontent.com/openai/grade-school-math/master/grade_school_math/data/test.jsonl"


def parse_args(argv: list[str], prog: str) -> argparse.Namespace:
    p = argparse.ArgumentParser(prog=prog, description=__doc__)
    p.add_argument("--base-url", default="http://127.0.0.1:1919")
    p.add_argument("--backend", choices=BACKENDS, default="openai",
                   help="openai: raw prompt on /v1/completions; openai-chat: /v1/chat/completions, chat template")
    p.add_argument("--workload", choices=WORKLOADS, default="aime",
                   help="aime / gsm8k: real prompts, natural stop; random: random tokens, fixed output length")
    p.add_argument("--bs", type=int, default=1, help="requests sent at once")
    p.add_argument("--num-prompts", type=int, default=None, help="default 10 x bs")
    p.add_argument("--input-len", type=int, default=8192, help="random only: about this many prompt tokens")
    p.add_argument("--output-len", type=int, default=None, help="max_tokens; default 128 for random, else 2048")
    p.add_argument("--ignore-eos", action="store_true",
                   help="generate exactly --output-len tokens (always on for random)")
    p.add_argument("--dataset-path", default=None, help="local jsonl instead of the Hub dataset")
    p.add_argument("--tokenizer", default=None, help="random only: tokenizer path; default the server's model path")
    p.add_argument("--save", default=None, help="write the result JSON here")
    args = p.parse_args(argv)
    if args.bs <= 0:
        p.error("--bs must be greater than 0")
    if args.num_prompts is None:
        args.num_prompts = 10 * args.bs
    if args.output_len is None:
        args.output_len = 128 if args.workload == "random" else 2048
    args.ignore_eos = args.ignore_eos or args.workload == "random"
    return args


def load_jsonl(path: str) -> list[dict]:
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


def load_aime(path: str | None) -> list[str]:
    if path is None:
        from huggingface_hub import hf_hub_download

        path = hf_hub_download("math-ai/aime25", "test.jsonl", repo_type="dataset")
    return [row.get("problem") or row["prompt"] for row in load_jsonl(path)]


def load_gsm8k(path: str | None) -> list[str]:
    if path is None:
        # The Hub copy is parquet only; the original jsonl avoids a pyarrow dependency.
        cache = Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache") / "freetoken" / "gsm8k-test.jsonl"
        if not cache.exists():
            cache.parent.mkdir(parents=True, exist_ok=True)
            urllib.request.urlretrieve(GSM8K_URL, f"{cache}.part")
            os.replace(f"{cache}.part", cache)
        path = str(cache)
    return [row["question"] for row in load_jsonl(path)]


def random_prompts(tokenizer_path: str, n: int, input_len: int) -> list[str]:
    """Random token ids decoded to text, as vllm bench serve's random dataset does."""
    from freetoken.utils.hf import load_tokenizer

    tok = load_tokenizer(tokenizer_path)
    special = set(tok.all_special_ids)
    vocab = [t for t in range(tok.vocab_size) if t not in special]
    prompts = []
    for i in range(n):
        # a random start per prompt, so no two prompts share a prefix
        offset = random.Random(i).randrange(len(vocab))
        ids = [vocab[(offset + i + j) % len(vocab)] for j in range(input_len)]
        # decode -> encode can merge or split tokens; trim back to the target length
        ids = tok.encode(tok.decode(ids), add_special_tokens=False)[:input_len]
        prompts.append(tok.decode(ids))
    return prompts


def build_prompts(args: argparse.Namespace, model_path: str) -> list[str]:
    n = args.num_prompts
    if args.workload == "random":
        return random_prompts(args.tokenizer or model_path, n, args.input_len)
    questions = load_aime(args.dataset_path) if args.workload == "aime" else load_gsm8k(args.dataset_path)
    # The instruction goes last so prompts differ from the first token.
    return [q if "boxed" in q else f"{q}\n{BOXED}" for q in (questions[i % len(questions)] for i in range(n))]


def has_output(choice: dict) -> bool:
    delta = choice.get("delta") or {}
    return bool(choice.get("text") or delta.get("content") or delta.get("reasoning_content")
                or delta.get("reasoning") or delta.get("tool_calls"))


def get_json(url: str) -> dict:
    with urllib.request.urlopen(url, timeout=30) as resp:
        return json.load(resp)


def flush(base_url: str) -> None:
    req = urllib.request.Request(f"{base_url}/v1/cache/flush?timeout=60", method="POST")
    urllib.request.urlopen(req, timeout=90).close()


def request(args: argparse.Namespace, model: str, prompt: str, max_tokens: int) -> dict:
    """One streamed request; sampling is left to the server (the checkpoint's recommendation)."""
    body = {
        "model": model,
        "max_tokens": max_tokens,
        "ignore_eos": args.ignore_eos,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    if args.backend == "openai":
        body["prompt"] = prompt
    else:
        body["messages"] = [{"role": "user", "content": prompt}]
    req = urllib.request.Request(
        f"{args.base_url}{BACKENDS[args.backend]}",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
    )
    stamps: list[float] = []
    last = None
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=3600) as resp:
        for raw in resp:
            line = raw.strip()
            if not line.startswith(b"data:"):
                continue
            payload = line[5:].strip()
            if payload == b"[DONE]":
                break
            now = time.perf_counter()
            chunk = json.loads(payload)
            if "error" in chunk:
                raise RuntimeError(f"server error: {chunk['error']}")
            if chunk.get("usage"):
                last = chunk
            if any(has_output(choice) for choice in chunk["choices"]):
                stamps.append(now)
    if not stamps or last is None:
        raise RuntimeError("never received a valid chunk with output and usage")
    usage, timings = last["usage"], last.get("timings")
    if timings is None:
        raise RuntimeError("server has no timings; launch ft serve with --enable-timings-report")
    row = {
        "input_tokens": usage["prompt_tokens"],
        "cached_tokens": timings["cache_n"],
        "output_tokens": usage["completion_tokens"],
        "start": t0,
        "ttft": stamps[0] - t0,
        "latency": stamps[-1] - t0,
        "itls": [b - a for a, b in itertools.pairwise(stamps)],
        "prefill_tok_s": timings["prompt_per_second"],
        "decode_tok_s": timings["predicted_per_second"],
    }
    if timings.get("draft_n"):
        row["draft_tokens"] = timings["draft_n"]
        row["accepted_tokens"] = timings["draft_n_accepted"]
    return row


def run(args: argparse.Namespace, model: str, prompts: list[str]) -> list[dict]:
    rows: list[dict] = []
    with ThreadPoolExecutor(args.bs) as pool:

        def send(batch: list[str], max_tokens: int) -> list[dict]:
            futures = [pool.submit(request, args, model, p, max_tokens) for p in batch]
            results = []
            for f in futures:
                # a failed request is recorded and skipped in the summary, as vllm bench serve does
                try:
                    results.append(f.result())
                except Exception as e:  # noqa: BLE001
                    results.append({"error": f"{type(e).__name__}: {e}"})
            return results

        send(prompts[: args.bs], WARMUP_OUTPUT_LEN)
        for i in range(0, len(prompts), args.bs):
            flush(args.base_url)
            rows += send(prompts[i : i + args.bs], args.output_len)
            print(f"[bench] {len(rows)}/{len(prompts)} requests", flush=True)
    ok = [r for r in rows if "error" not in r]
    t0 = min((r["start"] for r in ok), default=0.0)
    for r in ok:
        r["start"] -= t0
    return rows


def tpot(r: dict) -> float:
    return (r["latency"] - r["ttft"]) / (r["output_tokens"] - 1)


def summarize(rows: list[dict]) -> dict:
    duration = max(r["start"] + r["latency"] for r in rows)
    total_out = sum(r["output_tokens"] for r in rows)
    s = {
        "completed": len(rows),
        "duration": duration,
        "total_input_tokens": sum(r["input_tokens"] for r in rows),
        "total_output_tokens": total_out,
        "cached_tokens": sum(r["cached_tokens"] for r in rows),
        "output_throughput": total_out / duration,
        "avg_input_tokens": float(np.mean([r["input_tokens"] for r in rows])),
        "avg_output_tokens": float(np.mean([r["output_tokens"] for r in rows])),
    }
    # server-side timings, averaged over requests as llama.cpp's speed_bench does
    s["avg_prefill_tok_s"] = float(np.mean([r["prefill_tok_s"] for r in rows]))
    s["avg_decode_tok_s"] = float(np.mean([r["decode_tok_s"] for r in rows]))
    latencies = {
        "ttft": [r["ttft"] for r in rows],
        "tpot": [tpot(r) for r in rows if r["output_tokens"] > 1],
        "itl": [x for r in rows for x in r["itls"]],
    }
    for name, values in latencies.items():
        # `or 0` as in vllm bench serve: an empty group reports 0
        ms = [v * 1e3 for v in values] or 0
        s[f"mean_{name}_ms"] = float(np.mean(ms))
        s[f"median_{name}_ms"] = float(np.median(ms))
        s[f"std_{name}_ms"] = float(np.std(ms))
        s[f"p99_{name}_ms"] = float(np.percentile(ms, 99))
    drafted = [r for r in rows if "draft_tokens" in r]
    if drafted:
        draft = sum(r["draft_tokens"] for r in drafted)
        accepted = sum(r["accepted_tokens"] for r in drafted)
        # every token after the first comes from a verify step that commits its accepted drafts plus one
        steps = sum(r["output_tokens"] - 1 for r in drafted) - accepted
        s["spec_decode_acceptance_rate"] = accepted / draft
        s["spec_decode_acceptance_length"] = (steps + accepted) / steps if steps > 0 else 0.0
    return s


def report(args: argparse.Namespace, s: dict, warnings: list[str]) -> None:
    def line(label: str, value) -> None:
        print(f"{label:<40} {value:<10.2f}" if isinstance(value, float) else f"{label:<40} {value:<10}")

    def section(title: str) -> None:
        print(f"{title:-^50}")

    print(f"{' Serving Benchmark Result ':=^50}")
    line("Prefill throughput, avg (tok/s):", s["avg_prefill_tok_s"])
    line("  at avg input tokens:", s["avg_input_tokens"])
    line("Decode throughput, avg (tok/s):", s["avg_decode_tok_s"])
    line("Workload:", args.workload)
    line("Batch size:", args.bs)
    line("Successful requests:", s["completed"])
    line("Failed requests:", s["failed"])
    line("Benchmark duration (s):", s["duration"])
    line("Total input tokens:", s["total_input_tokens"])
    line("Prefix cache hit tokens:", s["cached_tokens"])
    line("Total generated tokens:", s["total_output_tokens"])
    line("Output token throughput (tok/s):", s["output_throughput"])
    if "spec_decode_acceptance_length" in s:
        line("Acceptance rate (%):", s["spec_decode_acceptance_rate"] * 100)
        line("Acceptance length:", s["spec_decode_acceptance_length"])
    for name, title in (("ttft", "Time to First Token"), ("tpot", "Time per Output Token (excl. 1st token)"),
                        ("itl", "Inter-token Latency")):
        section(title)
        upper = name.upper()
        line(f"Mean {upper} (ms):", s[f"mean_{name}_ms"])
        line(f"Median {upper} (ms):", s[f"median_{name}_ms"])
        line(f"P99 {upper} (ms):", s[f"p99_{name}_ms"])
    section("Output Length")
    line("Avg output tokens:", s["avg_output_tokens"])
    print("=" * 50)
    for w in warnings:
        print(f"WARNING: {w}")


def main(argv: list[str], prog: str = "ft bench serve") -> int:
    args = parse_args(argv, prog)
    model_card = get_json(f"{args.base_url}/v1/models")["data"][0]
    model = model_card["id"]
    stats = get_json(f"{args.base_url}/v1/stats")
    prompts = build_prompts(args, model_card["root"])
    rows = run(args, model, prompts)
    ok = [r for r in rows if "error" not in r]
    failed = [r["error"] for r in rows if "error" in r]
    if failed:
        print(f"{len(failed)} requests failed (showing up to 10):")
        for e in failed[:10]:
            print(f"  {e}")
    if not ok:
        return 1
    s = summarize(ok)
    s["failed"] = len(failed)

    warnings = []
    if args.workload == "random" and stats["model"]["moe"]:
        warnings.append("random prompts on a MoE model: expert routing differs from real text, "
                        "so offload/hybrid decode numbers may not be representative; use aime or gsm8k")
    hits = sum(1 for r in ok if r["cached_tokens"])
    if hits:
        warnings.append(f"{hits} of {len(ok)} requests hit the prefix cache ({s['cached_tokens']} tokens); "
                        "prefill tok/s excludes them")
    report(args, s, warnings)

    if args.save:
        result = {
            "date": datetime.now().strftime("%Y%m%d-%H%M%S"),
            "model_id": model,
            "backend": args.backend,
            "workload": args.workload,
            "bs": args.bs,
            "num_prompts": args.num_prompts,
            "input_len": args.input_len if args.workload == "random" else None,
            "output_len": args.output_len,
            "ignore_eos": args.ignore_eos,
            "sampling": stats["model"].get("sampling"),
            **s,
            "requests": rows,
        }
        Path(args.save).write_text(json.dumps(result, indent=1))
    return 0
