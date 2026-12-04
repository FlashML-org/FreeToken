"""Inkling 2 DSpark draft, the checkpoint's ``mtp.safetensors``.

One forward drafts the block ``[anchor, mask x (block - 1)]`` at positions ``p .. p + block - 1``: three dense
layers whose attention is bidirectional over the block and reads the context K/V below ``p`` (a local layer only
the last ``window`` of them). The context K/V of position ``q`` come from the target's features there: the
inputs of the tapped layer visits and the final hidden, mixed per layer by ``softmax(fuse_weight)``. A recurrent
Markov head then turns the mask rows into tokens in order, each step biasing the target head's logits.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import torch
import torch.nn.functional as F

from freetoken.models.config import ModelConfig

from .config import Inkling2Args

MTP_FILE = "mtp.safetensors"

DRAFT_LAYER_TENSORS = (
    "dflare_norm.weight", "input_layernorm.weight", "post_attention_layernorm.weight",
    "self_attn.q_proj.weight", "self_attn.k_proj.weight", "self_attn.v_proj.weight", "self_attn.o_proj.weight",
    "self_attn.q_norm.weight", "self_attn.k_norm.weight",
    "self_attn.k_proj_ctx.weight", "self_attn.v_proj_ctx.weight", "self_attn.k_norm_ctx.weight",
    "mlp.gate_proj.weight", "mlp.up_proj.weight", "mlp.down_proj.weight",
)
DRAFT_HEAD_TENSORS = (
    "fuse_weight", "mask_embed", "norm.weight",
    "markov_head.dflare_norm.weight", "markov_head.markov_w1.weight",
    "markov_head.rnn_proj.weight", "markov_head.rnn_proj.bias",
    "markov_head.hidden_out.weight", "markov_head.hidden_out.bias",
)


@dataclass(frozen=True)
class Inkling2DSparkConfig:
    hidden_size: int
    num_layers: int
    num_heads: int
    num_kv_heads: int
    head_dim: int
    intermediate_size: int
    rms_norm_eps: float
    rope_theta: float
    local_layers: tuple[int, ...]
    window: int
    block_size: int
    markov_rank: int
    # tap i reads the input of target visit taps[i]; the last tap, num_visits, is the final hidden
    taps: tuple[int, ...]
    num_visits: int
    # visits that restart the loop from the prelude's output rather than reading the visit before them
    pass_starts: tuple[int, ...]
    loop_start: int

    @property
    def num_taps(self) -> int:
        return len(self.taps)

    def tap_sources(self) -> dict[int, list[int]]:
        """Target visit -> the feature columns its output fills; the final hidden fills the last column."""
        sources: dict[int, list[int]] = {}
        for col, visit in enumerate(self.taps[:-1]):
            src = self.loop_start - 1 if visit in self.pass_starts else visit - 1
            sources.setdefault(src, []).append(col)
        return sources


def config_section(obj: Any) -> dict:
    if obj is None:
        return {}
    return obj if isinstance(obj, dict) else obj.to_dict()


def parse_dspark_config(hf_config: Any, model_config: ModelConfig) -> Inkling2DSparkConfig:
    """The draft's config from the checkpoint's ``mtp_config``."""
    args: Inkling2Args = model_config.inkling2_args
    draft = config_section(getattr(hf_config, "mtp_config", None))
    if not draft:
        raise ValueError("the checkpoint has no mtp_config, so it ships no DSpark draft")
    required = ("hidden_size", "num_hidden_layers", "num_attention_heads", "num_key_value_heads", "head_dim", "intermediate_size",
                "rms_norm_eps", "rope_theta", "local_layer_ids", "sliding_window_size", "block_size", "markov_rank",
                "markov_head_type", "target_layer_ids")
    if missing := [key for key in required if key not in draft]:
        raise ValueError(f"mtp_config lacks {missing}")
    if draft["markov_head_type"] != "rnn_hidden":
        raise NotImplementedError(f"DSpark Markov head {draft['markov_head_type']!r}; only rnn_hidden is implemented")
    if draft.get("q_bias") or draft.get("o_bias"):
        raise NotImplementedError("DSpark drafts with attention biases are not implemented")
    if int(draft["hidden_size"]) != args.hidden_size:
        raise ValueError(f"the DSpark draft's hidden size {draft['hidden_size']} is not the target's {args.hidden_size}")
    num_layers = int(draft["num_hidden_layers"])
    local = tuple(int(i) for i in draft["local_layer_ids"])
    if len(set(local)) != len(local) or any(not 0 <= i < num_layers for i in local):
        raise ValueError(f"mtp_config local_layer_ids {list(local)} must be distinct layers below {num_layers}")
    visits = args.num_visits
    taps = tuple(int(i) for i in draft["target_layer_ids"])
    # visit 0 reads the embedding, which no visit outputs
    if len(taps) < 2 or list(taps) != sorted(set(taps)) or taps[0] < 1 or taps[-1] != visits:
        raise ValueError(f"mtp_config target_layer_ids {list(taps)} must be sorted visits in [1, {visits}) followed by {visits}, the final hidden")
    block, rank = int(draft["block_size"]), int(draft["markov_rank"])
    if block < 2 or rank <= 0:
        raise ValueError(f"DSpark needs block_size >= 2 and markov_rank > 0, got {block} and {rank}")
    return Inkling2DSparkConfig(
        hidden_size=args.hidden_size, num_layers=num_layers, num_heads=int(draft["num_attention_heads"]),
        num_kv_heads=int(draft["num_key_value_heads"]), head_dim=int(draft["head_dim"]),
        intermediate_size=int(draft["intermediate_size"]), rms_norm_eps=float(draft["rms_norm_eps"]),
        rope_theta=float(draft["rope_theta"]), local_layers=local, window=int(draft["sliding_window_size"]),
        block_size=block, markov_rank=rank, taps=taps, num_visits=visits,
        pass_starts=tuple(args.loop_start + p * args.num_loop_layers for p in range(1, args.num_passes)),
        loop_start=args.loop_start,
    )


def mtp_file(model_path: str) -> str:
    """Local path of the draft weights of a checkpoint dir or Hub repo id."""
    from freetoken.utils.hf import optional_hf_file

    found = optional_hf_file(model_path, MTP_FILE)
    if found is None:
        raise ValueError(f"{model_path} has no {MTP_FILE}, the DSpark draft")
    return found


def rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    xf = x.float()
    return (xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps) * weight.float()).to(x.dtype)


def addrms_norm(x: torch.Tensor, residual: torch.Tensor, weight: torch.Tensor, eps: float) -> tuple[torch.Tensor, torch.Tensor]:
    """The RMSNorm of the fp32 ``residual + x`` and that sum rounded, the new residual."""
    s = residual.float() + x.float()
    return (s * torch.rsqrt(s.pow(2).mean(-1, keepdim=True) + eps) * weight.float()).to(x.dtype), s.to(residual.dtype)


class Inkling2DSparkDraft:
    """The draft's weights and math. The proposer owns the context K/V, the per-request state and the attention."""

    def __init__(self, config: Inkling2DSparkConfig, weights: dict[str, torch.Tensor], target_model) -> None:
        c = self.config = config
        head = target_model.lm_head.weight
        if head.dtype != torch.bfloat16:
            raise ValueError(f"the DSpark draft reads the target's LM head in bf16, got {head.dtype}")
        self.device, self.dtype = head.device, head.dtype
        # the anchor's input is the target's first-layer input: the normalized embedding
        self.target_embed = target_model.model._normed_embedding
        self.target_lm_head = head
        self.q_size, self.kv_size = c.num_heads * c.head_dim, c.num_kv_heads * c.head_dim
        self.layers = []
        for i in range(c.num_layers):
            w = lambda name, i=i: weights[f"layers.{i}.{name}"]  # noqa: E731
            self.layers.append({
                "qkv": torch.cat([w("self_attn.q_proj.weight"), w("self_attn.k_proj.weight"), w("self_attn.v_proj.weight")]),
                "kv_ctx": torch.cat([w("self_attn.k_proj_ctx.weight"), w("self_attn.v_proj_ctx.weight")]),
                "o": w("self_attn.o_proj.weight"),
                "gate_up": torch.cat([w("mlp.gate_proj.weight"), w("mlp.up_proj.weight")]),
                "down": w("mlp.down_proj.weight"),
                "q_norm": w("self_attn.q_norm.weight"), "k_norm": w("self_attn.k_norm.weight"),
                "k_norm_ctx": w("self_attn.k_norm_ctx.weight"),
                "input_ln": w("input_layernorm.weight"), "post_ln": w("post_attention_layernorm.weight"),
                "dflare_norm": w("dflare_norm.weight"),
            })
        self.norm, self.mask_embed = weights["norm.weight"], weights["mask_embed"]
        # row i mixes the taps for layer i, the last row for the Markov head; rounded like the reference's buffer
        self.fuse_alpha = torch.softmax(weights["fuse_weight"].float(), dim=-1).to(self.dtype)
        r = c.markov_rank
        self.markov_norm = weights["markov_head.dflare_norm.weight"]
        self.markov_w1 = weights["markov_head.markov_w1.weight"]
        rnn_w = weights["markov_head.rnn_proj.weight"]
        # rnn_proj reads [state, emb(prev), hidden, f_rnn]: the first two change every step, the last two once per block
        self.rnn_w_step, self.rnn_w_ctx = rnn_w[:, : 2 * r].contiguous(), rnn_w[:, 2 * r :].contiguous()
        self.rnn_bias = weights["markov_head.rnn_proj.bias"].float()
        self.fold_weight, self.fold_bias = self.fold_hidden_out(weights["markov_head.hidden_out.weight"], weights["markov_head.hidden_out.bias"])
        self.cos_sin: torch.Tensor | None = None

    @torch.no_grad()
    def fold_hidden_out(self, out_w: torch.Tensor, out_b: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """``hidden_out`` folded into the LM head rows in fp64: the Markov bias over the vocab is ``latent @ W^T + b``."""
        head = self.target_lm_head
        weight = torch.empty(head.shape[0], self.config.markov_rank, dtype=self.dtype, device=self.device)
        bias = torch.empty(head.shape[0], dtype=self.dtype, device=self.device)
        proj, b = out_w.double(), out_b.double()
        for lo in range(0, head.shape[0], 8192):
            rows = head[lo : lo + 8192].double()
            weight[lo : lo + 8192] = rows @ proj
            bias[lo : lo + 8192] = rows @ b
        return weight, bias

    @classmethod
    def load(cls, config: Inkling2DSparkConfig, target_model, model_path: str) -> Inkling2DSparkDraft:
        import safetensors

        path = mtp_file(model_path)
        device = target_model.lm_head.weight.device
        expected = set(DRAFT_HEAD_TENSORS) | {f"layers.{i}.{name}" for i in range(config.num_layers) for name in DRAFT_LAYER_TENSORS}
        weights = {}
        with safetensors.safe_open(path, framework="pt", device=str(device)) as f:
            for name in f.keys():
                if name not in expected:
                    raise ValueError(f"{path}: unexpected DSpark tensor {name!r}")
                weights[name] = f.get_tensor(name).to(torch.bfloat16)
        if missing := sorted(expected - set(weights)):
            raise ValueError(f"{path}: DSpark tensors missing: {missing}")
        cls.check_shapes(config, weights, target_model.lm_head.weight.shape[0], path)
        return cls(config, weights, target_model)

    @staticmethod
    def check_shapes(c: Inkling2DSparkConfig, w: dict[str, torch.Tensor], vocab: int, path: str) -> None:
        H, q, kv, r = c.hidden_size, c.num_heads * c.head_dim, c.num_kv_heads * c.head_dim, c.markov_rank
        shapes = {"fuse_weight": (c.num_layers + 1, c.num_taps), "mask_embed": (H,), "norm.weight": (H,),
                  "markov_head.dflare_norm.weight": (H,), "markov_head.rnn_proj.weight": (3 * r, 2 * r + 2 * H),
                  "markov_head.rnn_proj.bias": (3 * r,), "markov_head.hidden_out.weight": (H, r), "markov_head.hidden_out.bias": (H,)}
        for i in range(c.num_layers):
            p = f"layers.{i}."
            shapes.update({p + "self_attn.q_proj.weight": (q, H), p + "self_attn.k_proj.weight": (kv, H), p + "self_attn.v_proj.weight": (kv, H),
                           p + "self_attn.o_proj.weight": (H, q), p + "self_attn.k_proj_ctx.weight": (kv, H), p + "self_attn.v_proj_ctx.weight": (kv, H),
                           p + "mlp.gate_proj.weight": (c.intermediate_size, H), p + "mlp.up_proj.weight": (c.intermediate_size, H),
                           p + "mlp.down_proj.weight": (H, c.intermediate_size)})
        for name, shape in shapes.items():
            if tuple(w[name].shape) != shape:
                raise ValueError(f"{path}: {name} is {tuple(w[name].shape)}, expected {shape}")
        if w["markov_head.markov_w1.weight"].shape[1] != r or w["markov_head.markov_w1.weight"].shape[0] < vocab:
            raise ValueError(f"{path}: markov_w1 {tuple(w['markov_head.markov_w1.weight'].shape)} does not cover vocab {vocab} x rank {r}")

    def build_rope(self, max_position: int) -> None:
        """The fp32 cos|sin table of positions below ``max_position``."""
        c = self.config
        # not the cached shared table: max_position follows the page table, so every rebuild would keep one more
        inv_freq = 1.0 / (c.rope_theta ** (torch.arange(0, c.head_dim, 2, dtype=torch.float, device=self.device) / c.head_dim))
        freqs = torch.arange(max_position, dtype=torch.float, device=self.device)[:, None] * inv_freq[None, :]
        self.cos_sin = torch.cat((freqs.cos(), freqs.sin()), dim=-1)

    # ---------------------------------------------------------------- target features

    def mix(self, features: torch.Tensor, row: int, weight: torch.Tensor) -> torch.Tensor:
        """RMSNorm of the ``fuse_alpha[row]``-weighted sum of the taps in ``features [n, taps*H]``, in fp32."""
        c = self.config
        taps = features.view(features.shape[0], c.num_taps, c.hidden_size).float()
        mixed = (taps * self.fuse_alpha[row].float()[None, :, None]).sum(1)
        return (mixed * torch.rsqrt(mixed.pow(2).mean(-1, keepdim=True) + c.rms_norm_eps) * weight.float()).to(self.dtype)

    def rope(self, x: torch.Tensor, positions: torch.Tensor) -> torch.Tensor:
        """NeoX rotary of ``x [n, heads, d]`` in fp32."""
        half = x.shape[-1] // 2
        cs = self.cos_sin[positions.long()]
        cos, sin = cs[:, None, :half], cs[:, None, half:]
        x1, x2 = x[..., :half].float(), x[..., half:].float()
        return torch.cat((x1 * cos - x2 * sin, x2 * cos + x1 * sin), dim=-1).to(x.dtype)

    def context_kv(self, layer: int, features: torch.Tensor, positions: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Layer ``layer``'s context K/V ``[n, kv_heads, d]`` of the target features at ``positions``."""
        c, w, n = self.config, self.layers[layer], features.shape[0]
        kv = F.linear(self.mix(features, layer, w["dflare_norm"]), w["kv_ctx"])
        k = rms_norm(kv[:, : self.kv_size].reshape(n, c.num_kv_heads, c.head_dim), w["k_norm_ctx"], c.rms_norm_eps)
        return self.rope(k, positions), kv[:, self.kv_size :].reshape(n, c.num_kv_heads, c.head_dim)

    def f_rnn(self, features: torch.Tensor) -> torch.Tensor:
        """The Markov head's context from the features of the token before the anchor."""
        return self.mix(features, -1, self.markov_norm)

    # ---------------------------------------------------------------- block forward

    def forward_block(
        self, anchor: torch.Tensor, positions: torch.Tensor,
        attend: Callable[[int, torch.Tensor, torch.Tensor, torch.Tensor], torch.Tensor],
    ) -> torch.Tensor:
        """Final hidden ``[bs, block, H]`` of the blocks ``[anchor, mask x (block-1)]`` at ``positions [bs*block]``.

        ``attend(layer, q, k, v)`` returns ``[bs*block, heads, d]``: the block's queries over its own keys and the layer's context.
        """
        c = self.config
        bs, block = anchor.shape[0], c.block_size
        x = self.mask_embed.expand(bs, block, -1).clone()
        x[:, 0] = self.target_embed.forward(anchor)
        x = x.view(bs * block, -1)
        residual = None
        for i, w in enumerate(self.layers):
            if residual is None:
                residual, h = x, rms_norm(x, w["input_ln"], c.rms_norm_eps)
            else:
                h, residual = addrms_norm(x, residual, w["input_ln"], c.rms_norm_eps)
            qkv = F.linear(h, w["qkv"])
            q = rms_norm(qkv[:, : self.q_size].reshape(-1, c.num_heads, c.head_dim), w["q_norm"], c.rms_norm_eps)
            k = rms_norm(qkv[:, self.q_size : self.q_size + self.kv_size].reshape(-1, c.num_kv_heads, c.head_dim), w["k_norm"], c.rms_norm_eps)
            v = qkv[:, self.q_size + self.kv_size :].reshape(-1, c.num_kv_heads, c.head_dim)
            o = attend(i, self.rope(q, positions), self.rope(k, positions), v.contiguous())
            o = F.linear(o.reshape(bs * block, self.q_size), w["o"])
            h, residual = addrms_norm(o, residual, w["post_ln"], c.rms_norm_eps)
            gate, up = F.linear(h, w["gate_up"]).float().chunk(2, dim=-1)
            x = F.linear((F.silu(gate) * up).to(h.dtype), w["down"])
        out, _ = addrms_norm(x, residual, self.norm, c.rms_norm_eps)
        return out.view(bs, block, -1)

    # ---------------------------------------------------------------- Markov head

    def markov_context(self, hidden: torch.Tensor, f_rnn: torch.Tensor) -> torch.Tensor:
        """fp32 ``rnn_proj`` bias plus its ``[hidden, f_rnn]`` term, ``[bs, steps, 3r]``."""
        inputs = torch.cat([hidden, f_rnn[:, None].expand_as(hidden)], dim=-1)
        return (inputs.float() @ self.rnn_w_ctx.float().T) + self.rnn_bias

    def markov_step(self, state: torch.Tensor, prev: torch.Tensor, context: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """The new state and the bf16 vocab bias after the previous token ``prev``."""
        r = self.config.markov_rank
        inputs = torch.cat([state, self.markov_w1[prev.long()]], dim=-1)
        raw = (context + inputs.float() @ self.rnn_w_step.float().T).to(self.dtype).float()
        # each op rounds to bf16 like the reference's bf16 torch ops
        rnd = lambda t: t.to(self.dtype).float()  # noqa: E731
        gate, cand, out = raw[:, :r], raw[:, r : 2 * r], raw[:, 2 * r :]
        gate, cand = rnd(torch.sigmoid(gate)), rnd(torch.tanh(cand))
        new_state = (rnd(gate * state.float()) + rnd(rnd(1.0 - gate) * cand)).to(self.dtype)
        latent = torch.tanh(out).to(self.dtype)
        return new_state, torch.addmm(self.fold_bias, latent, self.fold_weight.T)

    def walk(self, hidden: torch.Tensor, anchor: torch.Tensor, f_rnn: torch.Tensor, softcap: float,
             pick: Callable[[int, torch.Tensor], torch.Tensor]) -> torch.Tensor:
        """Tokens ``[bs, steps]`` from the mask rows' ``hidden [bs, steps, H]``; ``pick(j, logits)`` chooses step j's token."""
        bs, steps, _ = hidden.shape
        base = F.linear(hidden, self.target_lm_head)
        context = self.markov_context(hidden, f_rnn)
        state = hidden.new_zeros(bs, self.config.markov_rank)
        prev, tokens = anchor, []
        for j in range(steps):
            state, bias = self.markov_step(state, prev, context[:, j])
            x = (base[:, j].float() + bias.float()).to(self.dtype).float()
            prev = pick(j, (torch.tanh(x / softcap) * softcap).to(self.dtype))
            tokens.append(prev)
        return torch.stack(tokens, dim=1)


__all__ = ["Inkling2DSparkConfig", "Inkling2DSparkDraft", "mtp_file", "parse_dspark_config"]
