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

from freetoken.kernel.triton.dspark import mix_rmsnorm
from freetoken.layers import (
    LinearReplicated,
    OPList,
    RMSNorm,
    RMSNormFused,
    silu_and_mul,
)
from freetoken.layers.base import BaseOP
from freetoken.layers.quantization import finalize_quant
from freetoken.models.config import ModelConfig
from freetoken.models.loader import MergeRule, iter_merged_tensors
from freetoken.utils import torch_dtype

from .config import Inkling2Args

MTP_FILE = "mtp.safetensors"

# NOTE: the context rules come first, since ".k_proj" also matches ".k_proj_ctx"
DSPARK_MERGE_RULES = {
    ".k_proj_ctx": MergeRule(".kv_proj_ctx", "k", ("k", "v")),
    ".v_proj_ctx": MergeRule(".kv_proj_ctx", "v", ("k", "v")),
    ".q_proj": MergeRule(".qkv_proj", "q", ("q", "k", "v")),
    ".k_proj": MergeRule(".qkv_proj", "k", ("q", "k", "v")),
    ".v_proj": MergeRule(".qkv_proj", "v", ("q", "k", "v")),
    ".gate_proj": MergeRule(".gate_up_proj", "gate", ("gate", "up")),
    ".up_proj": MergeRule(".gate_up_proj", "up", ("gate", "up")),
}
# the Markov head reads these by hand, so they are plain tensors rather than layers
DSPARK_RENAMES = {
    "markov_head.markov_w1.weight": "markov_head.markov_w1",
    "markov_head.rnn_proj.weight": "markov_head.rnn_proj_weight",
    "markov_head.rnn_proj.bias": "markov_head.rnn_proj_bias",
    "markov_head.hidden_out.weight": "markov_head.hidden_out_weight",
    "markov_head.hidden_out.bias": "markov_head.hidden_out_bias",
}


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


class Inkling2DSparkAttention(BaseOP):
    """Attention of one draft layer: projections and per-head norms of the block, and of the context K/V from the target's features."""

    def __init__(self, c: Inkling2DSparkConfig, *, prefix: str) -> None:
        H, d = c.hidden_size, c.head_dim
        self.num_heads, self.num_kv_heads, self.head_dim = c.num_heads, c.num_kv_heads, d
        self.q_size, self.kv_size = c.num_heads * d, c.num_kv_heads * d
        q, kv = self.q_size, self.kv_size
        self.qkv_proj = LinearReplicated(H, q + 2 * kv, has_bias=False, output_sizes=[q, kv, kv], prefix=f"{prefix}.qkv_proj")
        self.o_proj = LinearReplicated(q, H, has_bias=False, prefix=f"{prefix}.o_proj")
        self.kv_proj_ctx = LinearReplicated(H, 2 * kv, has_bias=False, output_sizes=[kv, kv], prefix=f"{prefix}.kv_proj_ctx")
        self.q_norm = RMSNorm(d, c.rms_norm_eps)
        self.k_norm = RMSNorm(d, c.rms_norm_eps)
        self.k_norm_ctx = RMSNorm(d, c.rms_norm_eps)

    def head_norm(self, norm: RMSNorm, x: torch.Tensor, heads: int) -> torch.Tensor:
        return norm.forward(x.reshape(-1, self.head_dim)).view(-1, heads, self.head_dim)

    def forward(self, h: torch.Tensor, positions: torch.Tensor, rope, attend) -> torch.Tensor:
        """``attend(q, k, v)`` runs the attention of the block rows ``h`` at ``positions``."""
        q_size, kv_size = self.q_size, self.kv_size
        qkv = self.qkv_proj.forward(h)
        q = self.head_norm(self.q_norm, qkv[:, :q_size], self.num_heads)
        k = self.head_norm(self.k_norm, qkv[:, q_size : q_size + kv_size], self.num_kv_heads)
        v = qkv[:, q_size + kv_size :].reshape(-1, self.num_kv_heads, self.head_dim)
        o = attend(rope(q, positions), rope(k, positions), v.contiguous())
        return self.o_proj.forward(o.reshape(h.shape[0], q_size))

    def context_kv(self, mixed: torch.Tensor, positions: torch.Tensor, rope) -> tuple[torch.Tensor, torch.Tensor]:
        """The context K/V ``[n, kv_heads, d]`` of the mixed target features at ``positions``."""
        kv = self.kv_proj_ctx.forward(mixed)
        k = self.head_norm(self.k_norm_ctx, kv[:, : self.kv_size], self.num_kv_heads)
        return rope(k, positions), kv[:, self.kv_size :].reshape(-1, self.num_kv_heads, self.head_dim)


class Inkling2DSparkMLP(BaseOP):
    def __init__(self, c: Inkling2DSparkConfig, *, prefix: str) -> None:
        H, inter = c.hidden_size, c.intermediate_size
        self.gate_up_proj = LinearReplicated(H, 2 * inter, has_bias=False, output_sizes=[inter, inter], prefix=f"{prefix}.gate_up_proj")
        self.down_proj = LinearReplicated(inter, H, has_bias=False, prefix=f"{prefix}.down_proj")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj.forward(silu_and_mul(self.gate_up_proj.forward(x)))


class Inkling2DSparkLayer(BaseOP):
    """One dense draft layer; ``dflare_norm`` normalizes the target features mixed for its context K/V."""

    def __init__(self, c: Inkling2DSparkConfig, index: int, *, prefix: str) -> None:
        self.index = index
        self.dflare_norm = RMSNorm(c.hidden_size, c.rms_norm_eps)
        self.input_layernorm = RMSNormFused(c.hidden_size, c.rms_norm_eps)
        self.post_attention_layernorm = RMSNormFused(c.hidden_size, c.rms_norm_eps)
        self.self_attn = Inkling2DSparkAttention(c, prefix=f"{prefix}.self_attn")
        self.mlp = Inkling2DSparkMLP(c, prefix=f"{prefix}.mlp")

    def forward(self, x: torch.Tensor, residual: torch.Tensor | None, positions: torch.Tensor, rope, attend) -> tuple[torch.Tensor, torch.Tensor]:
        h, residual = self.input_layernorm.forward(x, residual)
        h, residual = self.post_attention_layernorm.forward(self.self_attn.forward(h, positions, rope, attend), residual)
        return self.mlp.forward(h), residual


class Inkling2DSparkMarkovHead(BaseOP):
    def __init__(self, c: Inkling2DSparkConfig, markov_rows: int) -> None:
        H, r = c.hidden_size, c.markov_rank
        self.rank = r
        self.dflare_norm = RMSNorm(H, c.rms_norm_eps)
        self.markov_w1 = torch.empty(markov_rows, r)
        self.rnn_proj_weight, self.rnn_proj_bias = torch.empty(3 * r, 2 * r + 2 * H), torch.empty(3 * r)
        self.hidden_out_weight, self.hidden_out_bias = torch.empty(H, r), torch.empty(H)

    @torch.no_grad()
    def build_tables(self, lm_head_weight: torch.Tensor) -> None:
        """Tables built from the loaded weights and the target's LM head; underscore names keep them out of this module's state dict."""
        r = self.rank
        rnn = self.rnn_proj_weight.float()
        # rnn_proj reads [state, emb(prev), hidden, f_rnn]: the first two change every step, the last two once per block
        self._rnn_step, self._rnn_context = rnn[:, : 2 * r].contiguous(), rnn[:, 2 * r :].contiguous()
        self._rnn_bias = self.rnn_proj_bias.float()
        # the Markov bias over the vocab is latent @ fold_weight^T + fold_bias, folded in fp64
        vocab = lm_head_weight.shape[0]
        self._fold_weight = torch.empty(vocab, r, dtype=lm_head_weight.dtype, device=lm_head_weight.device)
        self._fold_bias = torch.empty(vocab, dtype=lm_head_weight.dtype, device=lm_head_weight.device)
        proj, b = self.hidden_out_weight.double(), self.hidden_out_bias.double()
        for lo in range(0, vocab, 8192):
            rows = lm_head_weight[lo : lo + 8192].double()
            self._fold_weight[lo : lo + 8192] = rows @ proj
            self._fold_bias[lo : lo + 8192] = rows @ b


    def context(self, hidden: torch.Tensor, f_rnn: torch.Tensor) -> torch.Tensor:
        """fp32 ``rnn_proj`` bias plus its ``[hidden, f_rnn]`` term, ``[bs, steps, 3r]``."""
        inputs = torch.cat([hidden, f_rnn[:, None].expand_as(hidden)], dim=-1)
        return (inputs.float() @ self._rnn_context.T) + self._rnn_bias

    def step(self, state: torch.Tensor, prev: torch.Tensor, context: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """The new state and the bf16 vocab bias after the previous token ``prev``."""
        r, dtype = self.rank, state.dtype
        inputs = torch.cat([state, self.markov_w1[prev.long()]], dim=-1)
        raw = (context + inputs.float() @ self._rnn_step.T).to(dtype).float()
        # each op rounds to bf16 like the reference's bf16 torch ops
        rnd = lambda t: t.to(dtype).float()  # noqa: E731
        gate, cand, out = raw[:, :r], raw[:, r : 2 * r], raw[:, 2 * r :]
        gate, cand = rnd(torch.sigmoid(gate)), rnd(torch.tanh(cand))
        new_state = (rnd(gate * state.float()) + rnd(rnd(1.0 - gate) * cand)).to(dtype)
        latent = torch.tanh(out).to(dtype)
        return new_state, torch.addmm(self._fold_bias, latent, self._fold_weight.T)


class Inkling2DSparkDraft(BaseOP):
    """The draft model. The proposer owns the context K/V, the per-request state and the attention."""

    def __init__(self, config: Inkling2DSparkConfig, markov_rows: int) -> None:
        c = self.config = config
        self.layers = OPList([Inkling2DSparkLayer(c, i, prefix=f"layers.{i}") for i in range(c.num_layers)])
        self.norm = RMSNormFused(c.hidden_size, c.rms_norm_eps)
        self.mask_embed = torch.empty(c.hidden_size)
        self.fuse_weight = torch.empty(c.num_layers + 1, c.num_taps)
        self.markov_head = Inkling2DSparkMarkovHead(c, markov_rows)

    @classmethod
    def load(cls, config: Inkling2DSparkConfig, target_model, model_path: str) -> Inkling2DSparkDraft:
        import safetensors

        path = mtp_file(model_path)
        head = target_model.lm_head.weight
        if head.dtype != torch.bfloat16:
            raise ValueError(f"the DSpark draft reads the target's LM head in bf16, got {head.dtype}")
        device, dtype, vocab = head.device, head.dtype, head.shape[0]
        w1 = "markov_head.markov_w1.weight"
        with safetensors.safe_open(path, framework="pt", device=str(device)) as f:
            if w1 not in f.keys():
                raise ValueError(f"{path}: DSpark tensors missing: [{w1!r}]")
            markov_rows = f.get_slice(w1).get_shape()[0]
            if markov_rows < vocab:
                raise ValueError(f"{path}: markov_w1 has {markov_rows} rows, fewer than the vocab {vocab}")
            with torch.device("meta"), torch_dtype(dtype):
                draft = cls(config, markov_rows)
            expected = draft.state_dict()
            loaded = {}
            for name, tensor in iter_merged_tensors(((n, f.get_tensor(n)) for n in f.keys()), DSPARK_MERGE_RULES, model_name="dspark"):
                name = DSPARK_RENAMES.get(name, name)
                if name not in expected:
                    raise ValueError(f"{path}: unexpected DSpark tensor {name!r}")
                if tensor.shape != expected[name].shape:
                    raise ValueError(f"{path}: {name} is {tuple(tensor.shape)}, expected {tuple(expected[name].shape)}")
                loaded[name] = tensor.to(device=device, dtype=dtype)
        if missing := sorted(set(expected) - set(loaded)):
            raise ValueError(f"{path}: DSpark tensors missing: {missing}")
        draft.load_state_dict(loaded)
        # not the root: after attach_target it reaches the target's LM head, which the target finalized already
        finalize_quant(draft.layers)
        draft.attach_target(target_model)
        return draft

    def attach_target(self, target_model) -> None:
        """Borrow the target's embedding and LM head and build the tables that depend on them."""
        # the target's own modules and tables built at load; underscore names keep them out of this module's state dict
        # the anchor's input is the target's first-layer input: the normalized embedding
        self._embed = target_model.model._normed_embedding
        self._lm_head = target_model.lm_head
        # row i mixes the taps for layer i, the last row for the Markov head; rounded like the reference's buffer
        self._fuse_alpha = torch.softmax(self.fuse_weight.float(), dim=-1).to(self.fuse_weight.dtype)
        # the RMSNorm weight of each fuse_alpha row's mix
        self._mix_norm_weight = torch.stack([layer.dflare_norm.weight for layer in self.layers.op_list] + [self.markov_head.dflare_norm.weight])
        self.markov_head.build_tables(target_model.lm_head.weight)

    @property
    def dtype(self) -> torch.dtype:
        return self.mask_embed.dtype

    @property
    def device(self) -> torch.device:
        return self.mask_embed.device

    def build_rope(self, max_position: int) -> None:
        """The fp32 cos|sin table of positions below ``max_position``."""
        c = self.config
        # not the cached shared table: max_position follows the page table, so every rebuild would keep one more
        inv_freq = 1.0 / (c.rope_theta ** (torch.arange(0, c.head_dim, 2, dtype=torch.float, device=self.device) / c.head_dim))
        freqs = torch.arange(max_position, dtype=torch.float, device=self.device)[:, None] * inv_freq[None, :]
        self._cos_sin = torch.cat((freqs.cos(), freqs.sin()), dim=-1)

    def rope(self, x: torch.Tensor, positions: torch.Tensor) -> torch.Tensor:
        """NeoX rotary of ``x [n, heads, d]`` in fp32."""
        half = x.shape[-1] // 2
        cs = self._cos_sin[positions.long()]
        cos, sin = cs[:, None, :half], cs[:, None, half:]
        x1, x2 = x[..., :half].float(), x[..., half:].float()
        return torch.cat((x1 * cos - x2 * sin, x2 * cos + x1 * sin), dim=-1).to(x.dtype)

    # ---------------------------------------------------------------- target features

    def mix(self, features: torch.Tensor, pick: torch.Tensor | None = None, f_rnn: torch.Tensor | None = None,
            rows: torch.Tensor | None = None) -> torch.Tensor:
        """Each layer's RMSNorm of its ``fuse_alpha``-weighted sum of the taps in ``features [n, taps*H]``, ``[layers, n, H]``.

        With ``pick``, also the Markov head's context of the rows ``features[pick]`` (the tokens before the anchors) into ``f_rnn[rows]``.
        """
        c = self.config
        return mix_rmsnorm(features, self._fuse_alpha, self._mix_norm_weight, c.rms_norm_eps, c.num_layers, pick, f_rnn, rows)

    def context_kv(self, layer: int, mixed: torch.Tensor, positions: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Layer ``layer``'s context K/V ``[n, kv_heads, d]`` from its mix of the target features at ``positions``."""
        return self.layers.op_list[layer].self_attn.context_kv(mixed, positions, self.rope)

    # ---------------------------------------------------------------- block forward

    def forward_block(
        self, anchor: torch.Tensor, positions: torch.Tensor,
        attend: Callable[[int, torch.Tensor, torch.Tensor, torch.Tensor], torch.Tensor],
    ) -> torch.Tensor:
        """Final hidden ``[bs, block, H]`` of the blocks ``[anchor, mask x (block-1)]`` at ``positions [bs*block]``.

        ``attend(layer, q, k, v)`` returns ``[bs*block, heads, d]``: the block's queries over its own keys and the layer's context.
        """
        bs, block = anchor.shape[0], self.config.block_size
        x = self.mask_embed.expand(bs, block, -1).clone()
        x[:, 0] = self._embed.forward(anchor)
        x = x.view(bs * block, -1)
        residual = None
        for layer in self.layers.op_list:
            x, residual = layer.forward(x, residual, positions, self.rope, lambda q, k, v, i=layer.index: attend(i, q, k, v))
        out, _ = self.norm.forward(x, residual)
        return out.view(bs, block, -1)

    # ---------------------------------------------------------------- Markov head

    def walk(self, hidden: torch.Tensor, anchor: torch.Tensor, f_rnn: torch.Tensor, softcap: float,
             pick: Callable[[int, torch.Tensor], torch.Tensor]) -> torch.Tensor:
        """Tokens ``[bs, steps]`` from the mask rows' ``hidden [bs, steps, H]``; ``pick(j, logits)`` chooses step j's token."""
        head = self.markov_head
        bs, steps, H = hidden.shape
        base = self._lm_head.logits(hidden.reshape(bs * steps, H)).view(bs, steps, -1)
        context = head.context(hidden, f_rnn)
        state = hidden.new_zeros(bs, head.rank)
        prev, tokens = anchor, []
        for j in range(steps):
            state, bias = head.step(state, prev, context[:, j])
            x = (base[:, j].float() + bias.float()).to(self.dtype).float()
            prev = pick(j, (torch.tanh(x / softcap) * softcap).to(self.dtype))
            tokens.append(prev)
        return torch.stack(tokens, dim=1)


__all__ = ["Inkling2DSparkConfig", "Inkling2DSparkDraft", "mtp_file", "parse_dspark_config"]
