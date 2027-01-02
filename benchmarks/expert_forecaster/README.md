# Routing forecaster for offload decode

`--moe-forecaster PATH` loads a small predictor trained on routing traces from the
model you're serving. It estimates which experts the next few tokens will need.
LRFU uses that estimate to keep likely hits in the cache. It never fetches an
expert just because the predictor gave it a high score.

On the [original branch](https://github.com/trisanths/FreeToken/tree/2ebafa6c64f91b0a5a70bd6f97ff0183678be8fc),
I ran Qwen3.6-35B-A3B-FP8 on one A10G with 2,048 slots. LRU averaged 31.14 tokens/s.
LRFU with router prefetch reached 38.76. Adding a 16-token forecast at
`--forecast-beta 128` brought that to 42.49. These are means over eight held-out
prompts and four AIME problems, with a fresh server for each run.

To try this on your own prompts, set `CKPT` to the FTW directory and `P` to the
row index in your JSONL file. Train the checkpoint below before the second run.

    python benchmarks/bench_decode_moe.py --model $CKPT --backend offload --greedy --decode 1024 \
        --cache 2048 --aime held_out.jsonl --problem $P --cache-policy lru
    python benchmarks/bench_decode_moe.py --model $CKPT --backend offload --greedy --decode 1024 \
        --cache 2048 --aime held_out.jsonl --problem $P --cache-policy lrfu \
        --prefetch router --prefetch-candidates 12 --prefetch-budget 1 \
        --forecaster forecaster.pt --forecast-beta 128

The lrfu with prefetch arm is the second command without its last line.

The forecaster is model-specific. Training one takes an hour or two on one GPU.

## 1. Prompts and completions

Any text the model will see in deployment works. `make_prompts.py` builds a mix of eight domains
from public datasets; `generate.py` samples completions from a running server (thinking mode
where the model has it; `--encoder` takes a model's own message encoder, as DeepSeek-V4 ships).

    python make_prompts.py --per-domain 40 --out prompts.jsonl
    python generate.py --server http://127.0.0.1:30000 --model $CKPT --prompts prompts.jsonl --out gen.jsonl

## 2. Capture routing through prefill

Start a server with `FREETOKEN_TRACE_DIR` and `--cache-type naive` (every token must be
prefilled), then replay the completions. The recorder runs in the offload MoE path, which auto
selects on discrete GPUs; on a unified-memory GPU pass `--moe-strategy offload`. Each sequence
is one prefill; the recorder writes the routed ids, weights and router inputs of every MoE layer
(see `freetoken/moe/trace.py`). About 160 KB per token for a 40-layer, 2048-wide model.
`FREETOKEN_TRACE_HIDDEN=9,19,29,39` keeps router inputs for those layers only (the trainer's
default `--hid-layers` at 40 layers: four evenly spaced layers, round(L * i / 4) - 1 for
i = 1..4); then `precompute_logits.py` has no inputs for the other layers, so add
`FREETOKEN_TRACE_LOGITS=1`, which writes each layer's router logits as `prefill_logits_Lxx.bin`
(found by `traces.logits_path`) on models whose MoE layers are handed them.

    FREETOKEN_TRACE_DIR=$TRACE ft serve --model $CKPT --cache-type naive ...
    python capture.py --server http://127.0.0.1:30000 --model $CKPT --gen gen.jsonl --trace-dir $TRACE

## 3. Router weights, embeddings, router logits

    python extract_router.py $CKPT router.npz
    python extract_embed.py $CKPT embed.npy
    python precompute_logits.py $TRACE router.npz

Run `precompute_logits.py` only when every layer's router input was kept (the default
`FREETOKEN_TRACE_HIDDEN=1`); skip it after `FREETOKEN_TRACE_LOGITS=1`.

## 4. Train and check

    python train_forecaster.py --trace $TRACE --embed embed.npy --windows 8 16 --out forecaster.pt
    python evaluate_eviction.py --trace $TRACE --forecaster forecaster.pt --slots 2048 --betas 32 128 256

The trainer holds out 20 percent of the sequences for testing and 10 percent of the rest for
validation, and keeps the step with the lowest validation loss: a few hundred sequences overfit
long before the last step. `--windows` (default 8 16) trains one head per window and the engine
averages their probabilities; `--window W` trains a single head. The expert count comes from the
router logits' width; a route-only trace without logits needs `--experts`. On Qwen3.6-35B-A3B
traces (231 training sequences, 2048 slots) held-out miss went from lrfu's 0.2515 to 0.2069 with
one 16-token head and 0.2043 with 8- and 16-token heads, at bonus 128; 32- and 64-token windows
did worse. `evaluate_eviction.py` replays the test sequences through a mirror of the engine's
lrfu admission (misses in ascending id order, an integer bonus, slots [0, 2E) emptied at each
sequence's first decode token) with and without the forecast; its docstring lists what it leaves
out. `--test-from CKPT` keeps another run's test sequences, for example after capturing more
sequences into the same trace.

`seqmoe_baseline.py` trains a matched-size route-only sequence model (a GRU over the last 64
tokens of routing, rolled out recursively, in the style of SeqMoE) and scores it under the same
replay, for comparison with a window forecaster.

## 5. Serve

    ft serve --model $CKPT --moe-cache-policy lrfu --moe-prefetch router --moe-forecaster forecaster.pt \
        --max-running-requests 1

The forecaster needs batch 1 (`--max-running-requests 1`), the lrfu policy, GPU offload decode
(no `--moe-cpu-layers`) and a single GPU. A hidden or hybrid forecaster also needs a model whose
MoE layers are handed router logits; for the others train with `--inputs route`.
`--moe-forecast-beta` (default 32 tokens per unit probability) sets how much a forecast weighs
against recency. 128 was best when the forecaster was trained on traffic like the test prompts
(live on an A10G: +8 to 14 percent tokens/s over lrfu with prefetch); on a domain the forecaster
never saw, 32 was best. The forecast reads the request's last R routed tokens (`--route-len`, default
4) and stays off until R of them exist. Prefill routes only the part of a prompt the radix cache
misses, so a repeated prompt decodes its first few tokens without a forecast; `--cache-type
naive` routes every prompt in full.
