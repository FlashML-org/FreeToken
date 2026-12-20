"""One shared Nano MTP block, unrolled up to three times on one live sequence."""
from __future__ import annotations

import json
import os
from pathlib import Path

import torch

from freetoken.layers.quantization.moe import ExpertView, MoEConfig
from freetoken.layers.quantization.moe.mxfp4 import NanoMxfp4MoEKernel
from freetoken.spec.proposer import Proposer, SpecProposal

from .model import NemoChonkForCausalLM, rms
from .weight import checkpoint


class DraftExperts:
    """A fixed local intermediate slice of all 512 experts. No target LRU traffic."""

    def __init__(self, files, tp, device, config):
        self.top_k = config.num_experts_per_tok
        self.limit = config.clamp
        width = 4096 // tp.size
        self.kernel = NanoMxfp4MoEKernel()
        cfg = MoEConfig(num_experts=512, hidden=768, intermediate=width, top_k=self.top_k,
                        activation="squared_relu", limit=self.limit)
        banks = {k: torch.empty(512, *v.shape, device=device, dtype=v.dtype)
                 for k, v in self.kernel.layout(cfg).items()}
        for start in range(0, 512, 32):
            pieces = {}
            for matrix, role, axis in (("w1", "up", 0), ("w2", "down", 1)):
                for suffix, div in (("", 2), ("_scale", 32)):
                    n = width if axis == 0 else width // div
                    rows = []
                    for i in range(start, start + 32):
                        key = f"mtp_layers.0.experts.{i}.{matrix}.weight{suffix}"
                        weight = files[key].get_tensor(key)
                        if weight.dtype != torch.uint8 or weight.size(axis) != tp.size * n:
                            raise ValueError(f"invalid packed MTP expert {key}")
                        rows.append(weight.narrow(axis, tp.rank * n, n))
                    pieces[role + suffix] = torch.stack(rows)
            self.kernel.pack(pieces, cfg, {k: t[start:start + 32] for k, t in banks.items()})
        self.view = ExpertView(banks, n=512)

    def routed_forward(self, z, weights, ids, *, reduce):
        assert not reduce
        return self.kernel.apply(self, z, weights, ids, self.view, is_prefill=len(z) > 1)


class NanoDraft(NemoChonkForCausalLM):
    """Single residual stream, private contiguous KV, shared target embedding and head."""

    def __init__(self, path, target):
        self.config, self.tp = target.config, target.tp
        self.reuse_ops = target.reuse_ops
        self._indices = {}
        device = target.weight("output.weight").device
        with checkpoint(path) as files:
            for name, shard in files.items():
                if not name.startswith("mtp_") or ".experts." in name or name.endswith(".qscale_weight"):
                    continue
                t = shard.get_tensor(name)
                if name.endswith(("attention.wq.weight", "shared_experts.w1.weight")):
                    t = t.chunk(self.tp.size, dim=0)[self.tp.rank]
                elif name.endswith(("attention.wo.weight", "shared_experts.w2.weight")):
                    t = t.chunk(self.tp.size, dim=1)[self.tp.rank]
                dtype = torch.float32 if name.endswith("router_biases") else torch.bfloat16
                setattr(self, name.replace(".", "_"), t.contiguous().to(device=device, dtype=dtype))
            self.experts = [DraftExperts(files, self.tp, device, self.config)]
        self._target = target
        self.graph_draft = os.getenv("FREETOKEN_NANO_DRAFT_GRAPHS", "0") == "1"
        self._sections_ready = set()
        self._draft_graphs = {}
        length = self.config.context_slots
        k = torch.empty(length, 256, dtype=torch.bfloat16, device=device)
        self._draft_kv = k, torch.empty_like(k), torch.arange(length, device=device, dtype=torch.int32)[None]

    def reset_draft_graphs(self):
        for graph, _, _ in self._draft_graphs.values():
            graph.reset()
        self._draft_graphs.clear()
        self._sections_ready.clear()

    def _run_section(self, fn, args, capture):
        if not capture:
            return fn(*args)
        key = fn.__name__, len(args[0])
        if key not in self._sections_ready:
            result = fn(*args)
            self._sections_ready.add(key)
            return result
        if key not in self._draft_graphs:
            inputs = tuple(t.contiguous().clone() for t in args)
            graph = torch.cuda.CUDAGraph()
            graph.capture_begin()
            try:
                outputs = fn(*inputs)
            finally:
                graph.capture_end()
            self._draft_graphs[key] = graph, inputs, outputs
        graph, inputs, outputs = self._draft_graphs[key]
        # Copy before replay. The preceding draft's hidden row can still be
        # a view of the output of the same post-attention graph.
        for dst, src in zip(inputs, args):
            dst.copy_(src)
        graph.replay()
        return outputs

    def _norm(self, x, key):
        return rms(x, self.weight(key + ".weight"), self.config.rms_norm_eps)

    def _before_attention(self, tokens, hidden):
        e = self._norm(self._target.embeddings(tokens), "mtp_norm_e")
        h = self._norm(hidden, "mtp_norm_h")
        x = self.linear(torch.cat((e, h), -1), "mtp_linear")
        p = "mtp_layers.0."
        return x, self._norm(x, p + "shortcut_moe_pre_norm"), self._norm(x, p + "attention_norm")

    def _after_attention(self, x, shortcut, y):
        p = "mtp_layers.0."
        residual = x.float() + y
        ffn = self.moe(self._norm(residual, p + "ffn_norm"), shortcut, p, 0)
        return self._norm(residual + ffn, "mtp_norm")

    def forward(self, tokens, hidden, start, *, proposing=False):
        from freetoken.moe import split_check

        capture = (proposing and self.graph_draft and self.reuse_ops and self._target.graph_verify
                   and self.tp.size == 4 and len(tokens) <= 4 and not split_check.ENABLED)
        x, shortcut, q = self._run_section(self._before_attention, (tokens, hidden), capture)
        # Keep variable-length KV updates and the sparse index outside the graphs.
        y = self.sparse(q, "mtp_layers.0.attention.", 0, start, None)
        return self._run_section(self._after_attention, (x, shortcut, y), capture)


class NanoProposer(Proposer):
    wanted_layers = frozenset()

    @classmethod
    def adjust_config(cls, config, override):
        if config.speculative_draft_model_path or config.speculative_token_map:
            raise ValueError("Nano MTP uses the target checkpoint and vocabulary")
        params = json.loads((Path(config.model_path) / "params.json").read_text())
        mtp = params["mtp"]
        if not (mtp["depth"] == 3 and mtp["n_layers"] == 1 and mtp["is_moe"]
                and mtp["norm_strategy"] == "megatron" and mtp["target_activation_layers"] == "-1"
                and mtp["shortcut_moe"] and mtp["nope"] == "nope"
                and all(mtp["dsa"][k] == params["dsa"][k]
                        for k in ("n_heads", "head_dim", "topk", "norm_eps", "rope_head_dim"))):
            raise ValueError("unsupported Nano MTP geometry")

    @classmethod
    def num_steps(cls, config):
        return 3, 3

    def __init__(self, config, target_model):
        super().__init__(config, target_model)
        self.target = target_model
        self.draft = NanoDraft(config.model_path, target_model)
        self.uid = None

    def feature_sink(self, batch):
        return self

    def detach(self, *, keep_kv):
        # A rebuilt expert pool has new device addresses.
        self.draft.reset_draft_graphs()
        self.target.reset_verify_graphs()
        super().detach(keep_kv=keep_kv)

    def final_hidden(self, x):
        self.hidden = x

    def on_prefill(self, batch, next_tokens_gpu):
        # Position i pairs target feature h_i with token i+1, even across chunks.
        # The last row waits for the real pending token or the next prompt chunk.
        req = batch.reqs[0]
        start = self.target._offset - len(batch.input_ids)
        if start == 0:
            self.uid = req.uid
            hidden, ids = self.hidden[:-1], batch.input_ids[1:]
        else:
            if self.uid != req.uid or self.start != start - 1:
                raise RuntimeError("discontinuous Nano MTP prefill")
            hidden = torch.cat((self.tail, self.hidden[:-1]))
            ids = batch.input_ids
        if len(ids):
            self.draft.forward(ids, hidden, start - int(start > 0))
        self.start = self.target._offset - 1
        self.tail = self.hidden[-1:]
        self.verified = None

    def propose(self, reqs, rows, pending):
        req, = reqs
        n = req.cached_len - self.start
        if self.uid != req.uid or not 1 <= n <= self.k + 1:
            raise RuntimeError("Nano draft and target prefixes differ")
        if self.verified is None:
            if n != 1:
                raise RuntimeError("missing verified features")
            ids, hidden = pending, self.tail
        else:
            # The scheduler has applied stop truncation. Commit that exact prefix
            # and overwrite every provisional KV row from here with target features.
            self.target.commit_prefix(self.start, n)
            ids = torch.cat((self.verified[1:n], pending))
            hidden = self.hidden[:n]
        start = self.start
        drafts = []
        for _ in range(self.k):
            hidden = self.draft.forward(ids, hidden, start, proposing=True)[-1:]
            start += len(ids)
            # All ranks see the same rank-ordered FP32 vocabulary, including ties.
            ids = self.target.logits(hidden).argmax(-1)
            drafts.append(ids)
        return SpecProposal(torch.stack(drafts, dim=1))

    def post_verify(self, batch, out, emitted):
        self.start = batch.reqs[0].cached_len
        self.verified = batch.input_ids

    def release(self, req):
        if req.uid == self.uid:
            self.uid = self.hidden = self.tail = self.verified = None
