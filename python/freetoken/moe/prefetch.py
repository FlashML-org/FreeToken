"""Next-layer expert prefetch for GPU offload decode (``--moe-prefetch router``).

Run the next router early using the current router's input, adjusted for the
difference in norm gains. On Qwen3.6-35B-A3B, the first eight guesses covered
about 79% of the experts the next router picked.

Reserve up to ``budget`` missing experts. Copy them on a side stream while this
layer runs its expert GEMM and the next layer runs attention. Keep those slots
pinned until the next layer checks its real routing decision. It fetches any
remaining misses and waits for the copies before reading the slots.

The side stream rejoins the compute stream in the same forward pass so CUDA
graph replay can capture both streams.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

from freetoken.utils import init_logger

logger = init_logger(__name__)


@dataclass
class TargetRouter:
    """How to predict one MoE layer's experts from the previous layer's router input.

    Score routers: top-k of ``score(x @ weight^T) + bias`` with the norm-gain ratio folded into
    ``weight``; ``score`` is "logits" (softmax routers rank by logits), "sqrtsoftplus" or
    "sigmoid" (DeepSeek-style routers add a selection bias after the score). Hash routers
    (``tid2eid``) are exact: the token id names the experts."""

    weight: torch.Tensor | None = None
    bias: torch.Tensor | None = None
    score: str = "logits"
    tid2eid: torch.Tensor | None = None


def _gain(norm) -> torch.Tensor | None:
    w = getattr(norm, "weight", None)
    return w if isinstance(w, torch.Tensor) and w.dim() == 1 else None


def router_predictors(model, num_layers: int) -> list[TargetRouter | None] | None:
    """Per MoE layer ``l``: how to predict layer ``l+1``'s experts from layer ``l``'s router
    input (None for the last layer). The whole list is None when the model's decoder layers do
    not expose one router per MoE layer (``mlp.gate`` / ``ffn.gate``) with a post-attention
    norm (``post_attention_layernorm`` / ``ffn_norm``)."""
    inner = getattr(model, "model", None)
    layers = getattr(getattr(inner, "layers", None), "op_list", None)
    if layers is None:
        return None
    by_moe: dict[int, tuple[object, torch.Tensor | None]] = {}
    blocks: dict[int, object] = {}
    for layer in layers:
        block = getattr(layer, "mlp", None) or getattr(layer, "ffn", None)
        gate = getattr(block, "gate", None)
        moe_id = getattr(getattr(block, "experts", None), "layer_id", None)
        if gate is None or moe_id is None or not isinstance(getattr(gate, "weight", None), torch.Tensor):
            continue
        norm = getattr(layer, "post_attention_layernorm", None) or getattr(layer, "ffn_norm", None)
        by_moe[int(moe_id)] = (gate, _gain(norm))
        blocks[int(moe_id)] = block
    if len(by_moe) != num_layers:
        return None
    out: list[TargetRouter | None] = []
    for l in range(num_layers):
        if l + 1 >= num_layers:
            out.append(None)
            continue
        gate_next, g_next = by_moe[l + 1]
        _, g_cur = by_moe[l]
        if getattr(gate_next, "hash", False) and getattr(gate_next, "tid2eid", None) is not None:
            out.append(TargetRouter(tid2eid=gate_next.tid2eid))
            continue
        w = gate_next.weight.float()
        if g_next is not None and g_cur is not None:
            # router input = normalized residual x gain: undo this layer's gain, apply the next one's
            # (the stored gains already include Gemma's +1 where the model uses it); a near-zero
            # gain keeps its sign so the ratio never flips a channel
            gc = g_cur.float()
            gc = torch.where(gc.abs() < 1e-2, torch.full_like(gc, 1e-2).copysign(gc), gc)
            w = w * (g_next.float() / gc)[None, :]
        block_next = blocks[l + 1]
        if getattr(block_next, "n_group", 1) not in (None, 1) and getattr(block_next, "topk_group", None) not in (None, getattr(block_next, "n_group", 1)):
            return None  # group-limited top-k: a plain score ranking would predict other experts
        score = getattr(gate_next, "score_func", None)
        bias = getattr(gate_next, "bias", None)
        block_bias = getattr(block_next, "e_score_correction_bias", None)
        if isinstance(block_bias, torch.Tensor):
            # GLM / MiniMax style: sigmoid scores plus a selection bias kept on the block
            bias, score = block_bias, score or "sigmoid"
        out.append(TargetRouter(
            weight=w.to(gate_next.weight.dtype).contiguous(),
            bias=bias.float() if isinstance(bias, torch.Tensor) else None,
            score={"softmax": "logits", None: "logits"}.get(score, score),
        ))
    return out


def _predict(spec: TargetRouter, hidden_states: torch.Tensor, candidates: int) -> torch.Tensor:
    """int32 [candidates] layer-local expert ids, best first (fixed shape for the graph)."""
    if spec.tid2eid is not None:
        from freetoken.core import get_global_ctx

        ids = spec.tid2eid[get_global_ctx().batch.input_ids.reshape(-1)[: hidden_states.shape[0]]]
        flat = ids.reshape(-1).to(torch.int32)
        # -1 pads (the admission kernel skips it and dedups repeats across tokens)
        return flat[:candidates] if flat.numel() >= candidates else torch.cat([flat, flat.new_full((candidates - flat.numel(),), -1)])
    logits = (hidden_states.to(spec.weight.dtype) @ spec.weight.t()).float()     # [bs, E]
    if spec.score == "sqrtsoftplus":
        logits = torch.nn.functional.softplus(logits).sqrt()
    elif spec.score == "sigmoid":
        logits = torch.sigmoid(logits)
    if spec.bias is not None:
        logits = logits + spec.bias
    if logits.shape[0] > 1:
        logits = logits.softmax(-1).amax(0, keepdim=True)                        # any token's likely experts
    return logits[0].topk(candidates).indices.to(torch.int32)


class RouterPrefetcher:
    """Owns the per-layer predictor weights, copy plans and events; see the module docstring."""

    def __init__(self, cache, predictors: list, *, candidates: int, budget: int,
                 blocks_per_bank: int = 4) -> None:
        if cache.cache_policy != "lrfu":
            raise ValueError("--moe-prefetch router needs --moe-cache-policy lrfu")
        # the engine refuses the flag without it and says why; copy_rows reads its descriptors
        assert getattr(cache, "_copy_fused_ok", False), "the prefetch copy needs the fused copy plan"
        if not 1 <= budget <= candidates <= cache.num_experts:
            raise ValueError(f"prefetch needs 1 <= budget ({budget}) <= candidates ({candidates}) <= num_experts")
        if len(predictors) != cache.num_layers or predictors[-1] is not None:
            raise ValueError(f"prefetch needs one predictor per MoE layer, None for the last "
                             f"(got {len(predictors)} for {cache.num_layers} layers)")
        self.cache = cache
        self.L = cache.num_layers
        self.predictors = predictors
        self.candidates, self.budget, self.blocks_per_bank = candidates, budget, blocks_per_bank
        dev = cache.device
        self.side = torch.cuda.Stream(device=dev)
        self.dst = torch.zeros((self.L, budget), dtype=torch.int32, device=dev)
        self.src = torch.zeros((self.L, budget), dtype=torch.int32, device=dev)
        self.num = torch.zeros((self.L, 1), dtype=torch.int64, device=dev)
        self.issued = torch.zeros((self.L,), dtype=torch.int64, device=dev)
        self.fork = [torch.cuda.Event() for _ in range(self.L)]
        self.done = [torch.cuda.Event() for _ in range(self.L)]
        self._pending = [False] * self.L

    def issue(self, layer_id: int, hidden_states: torch.Tensor) -> None:
        """Predict layer ``layer_id + 1``'s experts from this layer's router input, admit the
        missing ones and start their copy on the side stream. Call after this layer's own
        admission (its slots are then protected) and before its expert GEMM."""
        from freetoken.moe.offload_kernels import prefetch_admit

        target = layer_id + 1
        spec = self.predictors[layer_id]
        if spec is None:
            return
        cache = self.cache
        pred = _predict(spec, hidden_states, self.candidates)
        prefetch_admit(cache, target, pred, self.dst[target], self.src[target], self.num[target],
                       self.budget, 1, self.issued[target:target + 1])
        cur = torch.cuda.current_stream(cache.device)
        self.fork[target].record(cur)
        with torch.cuda.stream(self.side):
            self.side.wait_event(self.fork[target])
            # a coded copy decodes on a capped slice of the SMs: the current layer's expert GEMM
            # runs beside it
            cache.copy_rows(target, self.dst[target], self.src[target], self.num[target],
                            blocks_per_bank=self.blocks_per_bank, max_blocks=cache.codec_prefetch_blocks)
            self.done[target].record(self.side)
        self._pending[target] = True

    def wait(self, layer_id: int) -> None:
        """Join the prefetch that targeted ``layer_id`` before its expert GEMM reads the slots."""
        if self._pending[layer_id]:
            torch.cuda.current_stream(self.cache.device).wait_event(self.done[layer_id])
            self._pending[layer_id] = False

    def issued_total(self) -> int:
        return int(self.issued.sum().item())

    def reset_stats(self) -> None:
        """Zero the admission counter (the cache calls this with its own reset and rebuild, so
        capture warm-up forwards are not counted)."""
        self.issued.zero_()
