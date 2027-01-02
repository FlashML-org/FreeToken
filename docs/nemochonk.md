# NemoChonk Nano Preview on Ampere

Experimental text inference for the [original Mistral checkpoint](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview/tree/8b1fcd46eae2d962c3ccdab0d1dc929990ac2a07). Install the `nemochonk` extra in the FreeToken environment for Mistral Common and Tekken. Point the engine at the directory containing the consolidated safetensors index, shards, `params.json` and `tekken.json`.

## Coverage

The decoder follows 72 sublayers with 32 Gated DeltaProduct mixers, eight sparse multi-query attention mixers, four dense feed-forwards and 28 routed layers. Each GDP token decays the state once and performs three updates. The sparse indexer selects up to 2,048 causal positions. The latent experts use the checkpoint's packed MXFP4 matrices and block-32 E8M0 scales. Each rank reduces its routed output before the latent RMS norm.

The [reference implementation](https://github.com/mistral/Mistral5-NemoChonk-Preview/tree/16916ca8d880553d3fa46e40715654c1b6d2f2c3/vllm/models/mistral/mistral_large5/nvidia) targets newer GPUs. The Ampere port uses stored BF16 dense projections directly, BF16 KV and BF16 index keys. This bypasses MXFP8 conversion and FP8 indexer rounding. Routing, selected positions and logits may differ. Compare against the reference before relying on generated answers.

One text request runs at a time. The default is 8,192 slots. The four-GPU example below allows 262,144 prompt and generation tokens combined plus three reserved verification slots. Prefix sharing is disabled because the recurrent state and index keys belong to a single request. TP4 supports partial CUDA graph replay during four-row verification. Start every fresh request at offset zero. Vision, tool calls and CPU or hybrid expert compute are unsupported.

The optional MTP path unrolls one checkpoint layer three times. Its own packed experts stay on GPU, sharded along the intermediate dimension. It reuses both target embedding and head. The draft pairs each final target feature with the following token and recomputes provisional rows from verified features on the next step. The target verifies the pending token plus all drafts together. For each GDP layer it saves a state after the third update of every token and restores the convolution window and FP32 state at the committed boundary. The scheduler reserves three slots for speculative rows. Omit both speculative flags for plain decoding.

## Four-GPU verification

Use an idle machine. The opt-in checkpoint test loads the actual weights, compares whole prefill logits against chunked prefill plus one decode step, and exits. The comparison checks state continuation across two execution paths. It does not establish reference-model parity.

```bash
python -m pytest -q tests/models/nemochonk tests/moe/test_expert_shard.py
CUDA_DEVICE_ORDER=PCI_BUS_ID NEMOCHONK_CHECKPOINT="$HOME/models/NemoChonk-Nano-95B-A7B-Preview" \
  python -m pytest -s -q tests/models/nemochonk/test_nano.py -k tp4_checkpoint
NEMOCHONK_LONG=1 CUDA_DEVICE_ORDER=PCI_BUS_ID NEMOCHONK_MTP_CHECKPOINT="$HOME/models/NemoChonk-Nano-95B-A7B-Preview" \
  python -m pytest -s -q tests/models/nemochonk/test_mtp.py -k mtp_tp4
```

For TP greater than one, the engine requires GPU offload and NUMA host pools. Each worker binds to the intersection of its GPU's local CPUs and its inherited CPU set before communication starts. The upstream planner places ranks by PCI locality even when GPU ordinals are interleaved. Unknown locality, rejected memory binding, or resident expert pages outside the assigned node stop startup. Check each rank's CPU list, the placement report, and every rank's pinned-page counts.

On two sockets with two GPUs per socket, each node stores 22.3125 GiB of routed weights. Each GPU reads one 1,024-wide slice of its node's 2,048-wide expert bank. A 13,500-slot cache uses about 10.51 GiB per GPU, plus 2.61 GiB of dense weights per rank. Runtime buffers, workspaces, KV, recurrent state and communication need additional space.

## Local serving experiment

Keep the route check enabled for the initial correctness run. It synchronizes the ranks and disables replay. For throughput measurements, remove `FREETOKEN_CHECK_SPLIT_EXPERTS=1` and restart the server.

```bash
FREETOKEN_CHECK_SPLIT_EXPERTS=1 ft serve \
  --model-path "$HOME/models/NemoChonk-Nano-95B-A7B-Preview" \
  --gpu 0,1,2,3 --tp-size 4 --moe-strategy offload --moe-host-pool numa \
  --moe-cache-size 13500 --expert-load serial --max-running-requests 1 \
  --speculative-algorithm mtp --speculative-num-steps 3 --enable-timings-report \
  --max-seq-len-override 262147 --num-tokens 262176 --max-prefill-length 128 \
  --cache-type naive --attention-backend triton --dtype bfloat16 --text-model-only \
  --host 127.0.0.1 --port 8087
```

## GPU expert reuse

Nano uses the decode slot cache during prefill on a single sharded GPU pool. It admits routes eight tokens at a time, then evaluates the entire chunk with the original MXFP4 kernel. Misses use the same NUMA-local shard gather as decode. Set `FREETOKEN_NANO_FULL_PREFILL=1` to restore whole-layer staging. Decode-only statistics and frequency collection also select whole-layer staging to keep those counters isolated.

Add `NEMOCHONK_IO_AB=1` to the TP4 MTP test above to compare both policies. It warms both paths, resets the GPU expert map per run and reverses the order for the second prompt. The test checks exact chunk-end logits and generated IDs. It counts sharded expert payload per GPU, excluding communication and PCIe protocol overhead.

## Decode operations

The target precomputes FP32 residual coefficients and the GDP decay constant at weight load. Each GDP mixer pads its input once for six projections. The three residual writes share one kernel with separate rounded FP32 products and addition. Through position 2,048 all causal keys qualify, so the target and draft skip scoring projections while still writing every index key. Set `FREETOKEN_NANO_REFERENCE_OPS=1` to use the previous operations. Add `NEMOCHONK_OPS_AB=1` to the long MTP test to compare prefill logits, generated IDs and decode rates in alternating order.

### Four-row verification graphs

TP4 with three drafts runs the first verification eagerly. The next step captures nine sections on the engine stream. Their CUDA graphs include the recurrent mixers, expert routing, NUMA shard loads, FP32 collectives and residual updates. Attention stays eager because its KV addresses, lengths and owning ranks vary. The generic engine graph runner remains disabled. A cache rebuild discards all section graphs before reallocating expert buffers.

Set `FREETOKEN_NANO_VERIFY_GRAPHS=0` for eager verification. Split-expert route checking also selects eager execution. Add `NEMOCHONK_CHECK_REPLAY=1 NEMOCHONK_VERIFY_AB=1` to the long checkpoint test to compare the first three replays against eager section outputs and states, check all verification logits over a short continuation, and time repeated generations in both orders. For timing alone, omit `NEMOCHONK_CHECK_REPLAY`.

The graph pool reuses temporary memory across sections in capture order. A state slice from a later section can therefore occupy memory the first section will overwrite on the next step. The proposer first commits the accepted prefix, including any stop truncation. Before launching section zero, the model copies the selected state and the three preceding convolution rows for every recurrent layer into persistent inputs. This preserves rollback at all four possible prefix lengths.

### Draft graphs

Set `FREETOKEN_NANO_DRAFT_GRAPHS=1` to also capture the fixed sections before and after draft attention on TP4. With three draft tokens, the two sections each have up to four input sizes. Sparse attention and variable-length KV updates stay eager. The proposer releases draft and verification graphs before NCCL shutdown.

Add `NEMOCHONK_DRAFT_AB=1 FREETOKEN_NANO_DRAFT_GRAPHS=1` to the long TP4 MTP test to compare three prompts with draft graphs off, on, on and off. Each trial requests 192 output tokens. The test checks both the proposals and the emitted tokens for exact agreement.

## Long sessions

Each GPU owns the full BF16 keys, values and index for two of the eight target attention layers. The other layers retain their first 8,192 positions plus three speculative rows locally. For longer inputs each owner processes queries for all 16 heads and shares the attention output with the other ranks. Draft KV stays local on each GPU. The selector tiles queries in groups of 16 and evaluates every historical key before top-k selection.

The long test uses real model weights and synthetic cache contents near the limit. It exercises the transition, a 128-row prefill and a four-row verification reaching the last reserved position. This measures addressability and peak memory. End-to-end ingestion time and answer quality on a real 262,144-token session require separate evaluation.

For the 500,000-token variant use 12,000 expert slots, 500,003 sequence slots and 500,032 KV pages. Reproduce its long test with `NEMOCHONK_USABLE=500000 NEMOCHONK_EXPERT_SLOTS=12000` in addition to `NEMOCHONK_LONG=1`.
