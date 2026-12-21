#!/usr/bin/env python3
"""Build a domain-diverse prompt set for routing traces (needs `datasets` and Hub access).

Writes one JSON line per prompt: {"id", "domain", "prompt"}. Each loader is best-effort; a
dataset that fails to load is reported and skipped. Sampling is seeded so reruns match.

    python make_prompts.py --per-domain 40 --out prompts.jsonl
"""
import argparse, json, random

from datasets import load_dataset


def take(rows, n, seed):
    rows = list(rows)
    random.Random(seed).shuffle(rows)
    return rows[:n]


def math_rows(n):
    out = []
    try:
        ds = load_dataset("math-ai/aime25", split="test")
        out += [r["problem"] for r in ds]
    except Exception as e:
        print("aime25 failed:", e)
    try:
        ds = load_dataset("HuggingFaceH4/MATH-500", split="test")
        out += [r["problem"] for r in take(ds, n, 1)]
    except Exception as e:
        print("MATH-500 failed:", e)
    return take(out, n, 2)


def gsm_rows(n):
    ds = load_dataset("openai/gsm8k", "main", split="test")
    return [r["question"] for r in take(ds, n, 3)]


def code_rows(n):
    out = []
    try:
        ds = load_dataset("openai/openai_humaneval", split="test")
        out += ["Complete the following Python function. Explain briefly, then give the code.\n\n" + r["prompt"] for r in ds]
    except Exception as e:
        print("humaneval failed:", e)
    try:
        ds = load_dataset("google-research-datasets/mbpp", "full", split="test")
        out += [r["text"] + " Write the Python function and a few test cases." for r in ds]
    except Exception as e:
        print("mbpp failed:", e)
    return take(out, n, 4)


def chat_rows(n):
    try:
        ds = load_dataset("HuggingFaceH4/ultrachat_200k", split="test_sft")
        return [r["prompt"] for r in take(ds.select(range(5000)), n, 5)]
    except Exception as e:
        print("ultrachat failed:", e)
    ds = load_dataset("tatsu-lab/alpaca", split="train")
    return [(r["instruction"] + ("\n\n" + r["input"] if r["input"] else "")) for r in take(ds.select(range(5000)), n, 5)]


def writing_rows(n):
    try:
        ds = load_dataset("euclaise/writingprompts", split="test")
        return ["Write a short story for this prompt: " + r["prompt"].replace("[ WP ]", "").strip() for r in take(ds.select(range(3000)), n, 6)]
    except Exception as e:
        print("writingprompts failed:", e)
        return []


def multilingual_rows(n):
    try:
        ds = load_dataset("CohereForAI/aya_dataset", split="test")
        rows = [r for r in ds if r.get("language") not in ("English",)]
        return [r["inputs"] for r in take(rows, n, 7)]
    except Exception as e:
        print("aya failed:", e)
        return []


def summarize_rows(n):
    try:
        ds = load_dataset("abisee/cnn_dailymail", "3.0.0", split="test")
        return ["Summarize the following article in five bullet points, then give a one-sentence takeaway.\n\n" + r["article"][:6000] for r in take(ds.select(range(3000)), n, 8)]
    except Exception as e:
        print("cnn_dailymail failed:", e)
        return []


def science_rows(n):
    try:
        ds = load_dataset("TIGER-Lab/MMLU-Pro", split="test")
        out = []
        for r in take(ds.select(range(6000)), n, 9):
            opts = "\n".join(f"{chr(65 + i)}. {o}" for i, o in enumerate(r["options"]))
            out.append(f"{r['question']}\n\n{opts}\n\nThink it through and answer with the letter.")
        return out
    except Exception as e:
        print("mmlu-pro failed:", e)
        return []


LOADERS = {
    "math": math_rows, "gsm8k": gsm_rows, "code": code_rows, "chat": chat_rows,
    "writing": writing_rows, "multilingual": multilingual_rows, "summarize": summarize_rows,
    "science": science_rows,
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-domain", type=int, default=40)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    n_total = 0
    with open(a.out, "w") as f:
        for dom, fn in LOADERS.items():
            try:
                rows = fn(a.per_domain)
            except Exception as e:
                print(f"{dom} failed: {e}")
                rows = []
            for i, p in enumerate(rows):
                f.write(json.dumps({"id": f"{dom}-{i:03d}", "domain": dom, "prompt": p}) + "\n")
            print(f"{dom}: {len(rows)}")
            n_total += len(rows)
    print("total", n_total)


if __name__ == "__main__":
    main()
