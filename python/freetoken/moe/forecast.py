"""Routing forecaster for eviction (``--moe-forecaster PATH``).

At the start of each decode step, estimate how likely each expert is to run
within the forecast window. Convert that probability to a recency bonus in
LRFU's eviction key. The bonus only affects which resident slot we replace.
The router still picks the experts, and a high score never triggers a copy.

Inputs, all produced by the forward itself (batch 1):
  route   the top-k expert ids of the last R tokens at every MoE layer
  hidden  the router inputs of the previous token at a few layers, and its router logits at
          every layer (models that pass router logits to the experts; the others need a
          route checkpoint)
  token   the embedding row of the token being decoded, from the target's own table

Prefill seeds this history with the prompt's last R tokens, so a request's first decode step
forecasts from its own sequence as in training; a new request starts from zeros, never from the
previous request's routing. Prefill sees only the part of a prompt the prefix cache missed, and
training never shows a history shorter than R tokens, so the bonus stays zero (plain lrfu) until
R of the request's tokens have been routed. The decode step is fixed-shape torch ops; the GRU is
unrolled by hand so the step captures into the decode graph.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

from freetoken.utils import init_logger

logger = init_logger(__name__)

# the bonus is computed in float32, where 2**31 - 1 rounds up to 2**31 and the int32 cast would
# wrap; this is the largest float32 below 2**31
_BONUS_MAX = float(2**31 - 128)


class ExpertForecaster:
    def __init__(self, cache, embed_weight: torch.Tensor, ckpt_path: str, beta_tokens: float) -> None:
        ck = torch.load(ckpt_path, map_location="cpu", weights_only=True)
        a, sd = ck["args"], ck["state"]
        dev = cache.device
        self.cache = cache
        self.L, self.E = cache.num_layers, cache.num_experts
        self.inputs = a["inputs"]
        self.R = int(a["route_len"])
        self.hid_layers = list(a["hid_layers"]) if self.inputs in ("hidden", "hybrid") else []
        self.width = int(a["width"])
        windows = [int(x) for x in (a.get("windows") or [])]
        self.H = int(a.get("horizon", 1))
        if windows:
            # --windows trains one head per window; the step averages their probabilities
            if len(windows) != self.H or min(windows) <= 0:
                raise ValueError(f"{ckpt_path}: windows {windows} do not match its {self.H} heads")
        elif self.H != 1 or int(a.get("window") or 0) <= 0:
            # --window 0 trains per-token horizons, which the eviction bonus does not model
            raise ValueError(
                f"{ckpt_path}: the engine loads window forecasters (heads over the next --window or "
                f"--windows tokens); this one has window {a.get('window')}, horizon {a.get('horizon', 1)}"
            )
        self.w = {k: v.to(dev) for k, v in sd.items()}
        head_rows = self.w["head.weight"].shape[0]
        if head_rows != self.H * self.L * self.E:
            raise ValueError(f"{ckpt_path}: head covers {head_rows} rows, the model needs {self.H} x {self.L * self.E}")
        self.embed = embed_weight
        self.beta_steps = float(beta_tokens) * self.L   # one token = one call per MoE layer
        self.k = None                                    # routed experts per token, set on first record
        self.ring = None
        self._uid = None                                 # the request whose prefill seeded the history
        # tokens of the request routed into the history, on the device so the captured step reads it
        self.filled = torch.zeros((), dtype=torch.int64, device=dev)
        hidden = embed_weight.shape[1]
        self.hid_buf = torch.zeros((max(len(self.hid_layers), 1), hidden), dtype=torch.float32, device=dev)
        self.logit_buf = torch.zeros((self.L, self.E), dtype=torch.float32, device=dev)
        cache.forecast = torch.zeros((self.L * self.E,), dtype=torch.int32, device=dev)
        logger.info_rank0(
            f"routing forecaster: {self.inputs} inputs, window {windows or a.get('window')} tokens, "
            f"{sum(v.numel() for v in self.w.values()) / 1e6:.1f}M params, bonus {beta_tokens:g} tokens per unit"
        )

    def reset(self) -> None:
        """Forget all routing history and the last forecast (capture dummies, warm-up prefills,
        the previous request). In place, so a captured step keeps its addresses."""
        if self.ring is not None:
            self.ring.zero_()
        self.filled.zero_()
        self.hid_buf.zero_()
        self.logit_buf.zero_()
        self.cache.forecast.zero_()
        self._uid = None

    # ------------------------------------------------------------------ recording (every layer)

    def _ring_for(self, topk_ids: torch.Tensor) -> torch.Tensor:
        if self.ring is None:
            # allocated once, by the first (eager) call, so the captured step keeps its address
            self.k = topk_ids.shape[-1]
            self.ring = torch.zeros((self.R, self.L, self.k), dtype=torch.int64, device=topk_ids.device)
        return self.ring

    def _keep_row(self, layer_id: int, hidden_states: torch.Tensor, router_logits: torch.Tensor | None,
                  row: int) -> None:
        if router_logits is not None:
            self.logit_buf[layer_id].copy_(router_logits.reshape(-1, self.E)[row])
        elif self.inputs in ("hidden", "hybrid"):
            raise ValueError(
                "--moe-forecaster: this model's MoE layers route through routed_forward without "
                f"router logits, which a {self.inputs} forecaster reads; train one with --inputs route"
            )
        if layer_id in self.hid_layers:
            self.hid_buf[self.hid_layers.index(layer_id)].copy_(hidden_states.reshape(-1, hidden_states.shape[-1])[row])

    def record(self, layer_id: int, hidden_states: torch.Tensor, router_logits: torch.Tensor | None,
               topk_ids: torch.Tensor) -> None:
        """Keep this token's routing (before the slot rewrite), router logits and selected
        router inputs for the next step's forecast. Batch 1: row 0."""
        ring = self._ring_for(topk_ids)
        ring[-1, layer_id].copy_(topk_ids.reshape(-1, self.k)[0])
        if layer_id == 0:
            self.filled.add_(1)
        self._keep_row(layer_id, hidden_states, router_logits, 0)

    def record_prefill(self, layer_id: int, uid: int, hidden_states: torch.Tensor,
                       router_logits: torch.Tensor | None, topk_ids: torch.Tensor) -> None:
        """Roll a prefill chunk's routing (before any slot rewrite) into this layer's history and
        keep its last token's router logits and inputs, so the first decode step sees the prompt
        tail. Chunks of one request extend the history; request ``uid``'s first chunk starts it
        from zeros. Eager (prefill is never captured)."""
        if uid != self._uid:
            self.reset()
            self._uid = uid
        ids = topk_ids.reshape(-1, topk_ids.shape[-1])
        col = self._ring_for(ids)[:, layer_id]
        m = min(self.R, ids.shape[0])
        if m < self.R:
            col.copy_(torch.roll(col, -m, 0))  # a short chunk keeps the earlier chunks' last rows in front
        col[-m:].copy_(ids[-m:])
        if layer_id == 0:
            self.filled.add_(ids.shape[0])
        self._keep_row(layer_id, hidden_states, router_logits, -1)

    # ------------------------------------------------------------------ the draft step

    def _gru_last(self, seq: torch.Tensor) -> torch.Tensor:
        """torch.nn.GRU (one layer, batch first) over [1, R, W], hand-unrolled: gates r, z, n."""
        w = self.w
        W = self.width
        h = torch.zeros((1, W), dtype=seq.dtype, device=seq.device)
        for t in range(seq.shape[1]):
            gi = seq[:, t] @ w["route_rnn.weight_ih_l0"].t() + w["route_rnn.bias_ih_l0"]
            gh = h @ w["route_rnn.weight_hh_l0"].t() + w["route_rnn.bias_hh_l0"]
            r = torch.sigmoid(gi[:, :W] + gh[:, :W])
            z = torch.sigmoid(gi[:, W:2 * W] + gh[:, W:2 * W])
            n = torch.tanh(gi[:, 2 * W:] + r * gh[:, 2 * W:])
            h = (1 - z) * n + z * h
        return h

    def step(self, input_ids: torch.Tensor) -> None:
        """Forecast from the previous token's state and this token's embedding; write the bonus.
        Called once per decode step, before the first MoE layer's admission."""
        if self.ring is None:
            return  # nothing recorded yet (first step after load)
        w = self.w
        L, E = self.L, self.E
        tok = self.embed[input_ids.reshape(-1)[:1]].float()                          # [1, H]
        H = self.H
        out = w["bias"].reshape(H, L, E)
        parts = []
        if self.inputs in ("route", "hybrid"):
            mh = torch.zeros((1, self.R, L, E), device=tok.device)
            mh.scatter_(-1, self.ring.unsqueeze(0), 1.0)
            out = out + torch.einsum("hlr,brle->hle", w["copy_w"], mh.flip(1))
            flat = self.ring + (torch.arange(L, device=tok.device) * E)[None, :, None]  # [R, L, k]
            emb = F.embedding(flat.reshape(self.R, -1), w["route_emb.weight"]).mean(1)  # [R, W]
            parts.append(self._gru_last(emb.unsqueeze(0)))
        if self.inputs in ("hidden", "hybrid"):
            lsm = torch.log_softmax(self.logit_buf, -1)
            out = out + w["logit_w"][:, :, None] * lsm[None]
            parts.append(self.hid_buf.reshape(1, -1) @ w["hid_proj.weight"].t() + w["hid_proj.bias"])
            parts.append(torch.softmax(self.logit_buf, -1).reshape(1, -1) @ w["lg_proj.weight"].t() + w["lg_proj.bias"])
        parts.append(tok @ w["tok_proj.weight"].t() + w["tok_proj.bias"])
        z = torch.cat(parts, -1)
        z = F.gelu(z @ w["trunk.0.weight"].t() + w["trunk.0.bias"])
        z = F.gelu(z @ w["trunk.2.weight"].t() + w["trunk.2.bias"])
        logits = out.reshape(H, -1) + (z @ w["head.weight"].t() + w["head.bias"]).reshape(H, -1)
        bonus = (torch.sigmoid(logits).mean(0) * self.beta_steps).round().clamp_(0, _BONUS_MAX)
        # before R tokens are routed (a short prompt, or a prefix-cache hit that prefilled only the
        # suffix) the ring's zero rows read as expert 0 at every layer, which training never shows
        bonus = bonus * (self.filled >= self.R)
        self.cache.forecast.copy_(bonus.to(torch.int32))
        # the oldest routing row becomes this token's row, filled by record() as layers run
        self.ring.copy_(torch.roll(self.ring, -1, 0))
