"""Single-stream Nano text decoder. The scheduler owns the paged KV and expert pools."""
from __future__ import annotations

import os

import torch
import torch.nn.functional as F

from freetoken.core import get_global_ctx
from freetoken.distributed import ShardSpec, get_parallel
from freetoken.layers import make_moe_layer
from freetoken.layers.moe import OffloadMoELayer
from freetoken.models.blocks import BaseLLMModel

from .config import NanoConfig
from .verify import VerifySection, sections


def route(logits, bias, count, scale):
    scores = logits.float().sigmoid()
    ids = (scores + bias).topk(count, dim=-1).indices
    weights = scores.gather(-1, ids)
    return weights / weights.sum(-1, keepdim=True) * scale, ids.int()


def sparse_indices(q, keys, weights, start, topk):
    length = keys.size(0)
    # Keep the full history. Bound the temporary score matrix by dividing
    # queries into tiles, so top-k never competes across separate key ranges.
    if length > 8192 and q.is_cuda and q.dtype == keys.dtype == torch.bfloat16:
        positions = torch.arange(length, device=keys.device, dtype=torch.int32)
        selected = []
        for i in range(0, len(q), 16):
            tile = q[i:i + 16]
            scores = torch.mm(tile.flatten(0, 1), keys.T, out_dtype=torch.float32)
            scores.relu_().view(len(tile), 4, length).mul_(weights[i:i + 16].float()[:, :, None])
            total = scores.view(len(tile), 4, length).sum(1)
            del scores
            future = positions[None] > positions[start + i:start + i + len(tile), None]
            selected.append(total.masked_fill_(future, -torch.inf).topk(topk, sorted=False).indices.int())
        return torch.cat(selected)
    positions = torch.arange(length, device=keys.device)
    future = positions[None, :] > positions[start:, None]
    if length <= topk:
        return positions.expand(len(q), -1).masked_fill(future, -1).int()
    scores = (q.float() @ keys.float().T).relu_()
    scores = (scores * weights.float().unsqueeze(-1)).sum(1)
    values, ids = scores.masked_fill_(future, -torch.inf).topk(topk, sorted=False)
    return ids.masked_fill_(values.isneginf(), -1).int()


def delta_steps(q, k, v, decay, beta):
    # GDP updates the same state three times per token. Only the first update decays it.
    t, h, steps, d = k.shape
    queries = q.new_zeros(t, steps, h, d)
    queries[:, -1] = q
    log_g = decay.new_zeros(t, steps, h)
    log_g[:, 0] = decay
    return tuple(a.flatten(0, 1).unsqueeze(0).contiguous() for a in
                 (queries, k.transpose(1, 2), v.transpose(1, 2), log_g, beta.transpose(1, 2)))


def rms(x, weight, eps):
    if x.is_cuda:
        from freetoken.kernel.triton.nano import nano_rms

        return nano_rms(x, weight, eps)
    y = x.float()
    return (y * torch.rsqrt(y.square().mean(-1, keepdim=True) + eps) * weight.float()).bfloat16()


class NanoOffloadMoE(OffloadMoELayer):
    """Keep routed shards in the same GPU slots through prefill and verification."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.reuse_prefill = os.getenv("FREETOKEN_NANO_FULL_PREFILL") != "1"

    def _prefill_routed(self, hidden_states, topk_weights, topk_ids):
        cache = self.offload_cache
        assert cache is not None
        # Use the same policy for every layer. Whole-layer double buffering
        # prefetches the next layer and invalidates the slots under its buffers.
        if (not self.reuse_prefill or cache.source_runs is None or cache.decode_target != "gpu"
                or len(cache.pool_sizes) != 1 or cache.cache_size < self.num_experts
                or cache.collect_stats or cache.collect_decode_freq):
            return super()._prefill_routed(hidden_states, topk_weights, topk_ids)

        # Flashlib deduplicates a K x K tile. Limit K to 80 routes and leave
        # the GEMM batched. All groups touch at most num_experts distinct slots
        # in total, so LRU cannot evict any earlier group before the GEMM.
        for routes in topk_ids.split(8):
            cache.ensure_experts(self.layer_id, routes)
            cache.copy_missing()
        return self._expert_gemm(
            cache, hidden_states, topk_weights, topk_ids,
            views=cache.pool_bank_views(self.layer_id), n=None,
            alphas=cache.alphas_for_slots(self.layer_id), is_prefill=True,
        )


class NemoChonkForCausalLM(BaseLLMModel):
    def __init__(self, config: NanoConfig):
        self.config = config
        self.reuse_ops = os.getenv("FREETOKEN_NANO_REFERENCE_OPS") != "1"
        self._constants = {}
        self.graph_verify = os.getenv("FREETOKEN_NANO_VERIFY_GRAPHS", "1") == "1"
        self._sections = sections(config.blocks)
        self.reset_verify_graphs()
        self.tp = get_parallel().tp
        self.experts = []
        self._history = {}
        self._indices = {}
        self._offset = 0
        self._uid = None
        self._param("tok_embeddings.weight", (config.vocab_size, config.hidden_size), 0)
        self._param("output.weight", (config.vocab_size, config.hidden_size), 0)
        self._param("norm.weight", (3072,))
        self._param("wide_residual_readout.read_logit", (3,))
        for block in config.blocks:
            prefix = f"layers.{block.mixer}."
            self._connection(prefix, "attention")
            self._mixer(prefix + "attention.", block.sparse)
            if block.dense is not None:
                dense = f"layers.{block.dense}."
                self._connection(dense, "ffn")
                self._ffn(dense + "ffn.ffn.", 12288)
            if block.bank is not None:
                self._connection(prefix, "ffn")
                self._param(prefix + "shortcut_moe_reader.read_logit", (3,))
                self._param(prefix + "shortcut_moe_pre_norm.weight", (3072,))
                self._param(prefix + "router_biases", (512,), dtype=torch.float32)
                self._param(prefix + "gate.weight", (512, 3072))
                self._param(prefix + "routed_expert_down_proj.weight", (768, 3072))
                self._param(prefix + "routed_expert_norm.weight", (768,))
                self._param(prefix + "routed_expert_up_proj.weight", (3072, 768))
                self._ffn(prefix + "shared_experts.", 4096)
                expert = make_moe_layer(
                    config, layer_id=block.bank, hidden_size=768, activation="squared_relu",
                    offload_cls=NanoOffloadMoE,
                    limit=config.clamp, quant_config=config.quant, prefix=prefix + "experts",
                )
                self.experts.append(expert)

    def _param(self, name, shape, axis=None, dtype=torch.bfloat16):
        attr = name.replace(".", "_")
        local = list(shape)
        if axis is not None:
            local[axis] //= self.tp.size
        setattr(self, attr, torch.empty(local, dtype=dtype))
        if axis is not None:
            self.register_shard(attr, ShardSpec(axis))

    def _connection(self, prefix, role):
        self._param(prefix + role + "_norm.weight", (3072,))
        conn = prefix + role + "_connection."
        for suffix in ("reader.read_logit", "writer.write_logit", "writer.discount.retention_logit"):
            self._param(conn + suffix, (3,))

    def _ffn(self, prefix, width):
        self._param(prefix + "w1.weight", (width, 3072), 0)
        self._param(prefix + "w2.weight", (3072, width), 1)

    def _mixer(self, prefix, sparse):
        if sparse:
            self._param(prefix + "wq.weight", (4096, 3072), 0)
            self._param(prefix + "wo.weight", (3072, 4096), 1)
            for name in ("wk", "wv"):
                self._param(prefix + name + ".weight", (256, 3072))
            idx = prefix + "indexer."
            for name, width in (("wq_b", 512), ("wk", 128), ("weights_proj", 4)):
                self._param(idx + name + ".weight", (width, 3072))
            for name, width in (("k_norm", 128), ("q_input_norm", 3072)):
                self._param(idx + name + ".weight", (width,))
                self._param(idx + name + ".bias", (width,))
            return
        for name, width in (("q", 3072), ("k", 9216), ("v", 4608)):
            self._param(prefix + "w" + name + ".weight", (width, 3072), 0)
            self._param(prefix + name + "_conv1d.weight", (width, 4), 0)
        for name, width in (("wo_gate", 1536), ("w_beta", 72), ("w_decay", 24)):
            self._param(prefix + name + ".weight", (width, 3072), 0)
        self._param(prefix + "wo.weight", (3072, 1536), 1)
        self._param(prefix + "o_norm.weight", (1536,), 0)
        self._param(prefix + "decay.A_log", (24,), 0)
        self._param(prefix + "decay.dt_bias", (24,), 0)

    def weight(self, name):
        return getattr(self, name.replace(".", "_"))

    def load_state_dict(self, state_dict, **kwargs):
        self.reset_verify_graphs()
        super().load_state_dict(state_dict, **kwargs)
        # These coefficients depend only on immutable weights. Rebuild them
        # on every load and keep the original checkpoint attributes intact.
        self._constants.clear()
        for name, w in self.state_dict().items():
            if name.endswith("_read_logit"):
                self._constants[name] = w.float().sigmoid()
            elif name.endswith("_write_logit"):
                self._constants[name] = 2 * w.float().sigmoid()
            elif name.endswith("_retention_logit"):
                self._constants[name] = 1 - self.config.max_forget * (-w.float()).sigmoid()
            elif name.endswith("_decay_A_log"):
                self._constants[name] = -w.float().exp()

    def reset_verify_graphs(self):
        for section in getattr(self, "_graphs", {}).values():
            section.graph.reset()
        if getattr(self, "_graphs", None):
            # The last request can still hold slices of private pool storage.
            self._history.clear()
            self._uid = None
        self._graphs = {}
        self._graph_pool = None
        self._warm = False

    def reduce_rows(self, x):
        # The ring's chunk boundaries can change which rank is summed first
        # for a given channel when the row count changes. Fix the summation
        # order through the service's full 128-row prefill window as well.
        if self.tp.size == 1 or len(x) > 128:
            return self.tp.all_reduce(x)
        return self.tp.all_gather(x).view(self.tp.size, *x.shape).sum(0)

    def linear(self, x, name, *, fp32=False):
        # Keep single-row decode and multi-row verification on the same GEMM shape.
        count = len(x)
        if count < 32:
            x = F.pad(x, (0, 0, 0, 32 - count))
        weight = self.weight(name + ".weight")
        if fp32:
            return torch.mm(x, weight.T, out_dtype=torch.float32)[:count]
        return F.linear(x, weight)[:count]

    def read(self, streams, prefix, role):
        if role == "shortcut_moe":
            reader, norm = "shortcut_moe_reader", "shortcut_moe_pre_norm"
        elif role == "final":
            reader, norm = "wide_residual_readout", "norm"
        else:
            reader, norm = role + "_connection.reader", role + "_norm"
        key = prefix + reader + ".read_logit"
        factors = (self._constants[key.replace(".", "_")] if self.reuse_ops
                   else self.weight(key).float().sigmoid())
        x = (streams * factors[:, None]).sum(1)
        return rms(x, self.weight(prefix + norm + ".weight"), self.config.rms_norm_eps)

    def write(self, streams, update, prefix, role):
        writer = prefix + role + "_connection.writer."
        if self.reuse_ops and streams.is_cuda:
            from freetoken.kernel.triton.nano import nano_residual_write

            key = writer.replace(".", "_")
            return nano_residual_write(streams, update, self._constants[key + "discount_retention_logit"],
                                       self._constants[key + "write_logit"])
        retention = 1 - self.config.max_forget * (-self.weight(writer + "discount.retention_logit").float()).sigmoid()
        write = 2 * self.weight(writer + "write_logit").float().sigmoid()
        return streams * retention[:, None] + update[:, None, :].float() * write[:, None]

    def gdp(self, x, p, verify=False):
        from freetoken.kernel.fla.fused_recurrent import fused_recurrent_gated_delta_rule

        heads = 24 // self.tp.size
        history, state = self._history.get(p, ({}, None))

        # The six projections consume the same input. Retain the exact 32-row
        # GEMM geometry while doing the pad and copy only once per mixer.
        padded = F.pad(x, (0, 0, 0, 32 - len(x))) if self.reuse_ops and len(x) < 32 else x

        def project(name):
            return self.linear(padded, p + name)[:len(x)]

        def conv(name):
            raw = project("w" + name)
            if name not in history:
                history[name] = raw.new_zeros(3, raw.size(-1))
            rows = torch.cat((history[name], raw))
            history[name] = rows if verify else rows[-3:].clone()
            weight = self.weight(p + name + "_conv1d.weight")
            out = (rows.unfold(0, 4, 1).float() * weight.float()).sum(-1)
            return F.silu(out).to(x.dtype)

        q = conv("q").view(-1, heads, 128)
        k = conv("k").view(-1, heads, 3, 128)
        v = conv("v").view(-1, heads, 3, 64)
        beta = project("w_beta").float().view(-1, heads, 3).sigmoid()
        dt = project("w_decay").float() + self.weight(p + "decay.dt_bias")
        a = (self._constants[p.replace(".", "_") + "decay_A_log"] if self.reuse_ops
             else -self.weight(p + "decay.A_log").float().exp())
        decay = a * F.softplus(dt)
        if state is None:
            state = x.new_zeros((1, heads, 64, 128), dtype=torch.float32)
        steps = delta_steps(q, k, v, decay, beta)
        if verify:
            # GDP writes three times per token. Keep the last write for each
            # position, starting from the previous committed FP32 state.
            state = state.expand(len(x), -1, -1, -1).clone()
            slots = torch.arange(len(x), device=x.device, dtype=torch.int32).repeat_interleave(3)[None]
        else:
            slots = x.new_zeros((1, steps[0].size(1)), dtype=torch.int32)
        y, state = fused_recurrent_gated_delta_rule(
            *steps, initial_state=state, inplace_final_state=True, ssm_state_indices=slots,
            use_qk_l2norm_in_kernel=True,
        )
        self._history[p] = history, state
        gate = project("wo_gate").view(-1, heads, 64)
        gated = y[0, 2::3].float() * F.silu(gate.float())
        norm = self.weight(p + "o_norm.weight").view(heads, 64)
        out = rms(gated, norm, self.config.rms_norm_eps)
        return self.reduce_rows(self.linear(out.flatten(1), p + "wo", fp32=True))

    def sparse(self, x, p, slot, start, ctx):
        end = start + len(x)
        pool = ctx.kv_cache if ctx is not None and self.config.context_slots > 8192 else None
        q = self.linear(x, p + "wq").view(len(x), -1, 256)
        if pool is not None and self.tp.size > 1 and pool.distributed(start, end, ctx.batch.phase):
            # Only the owning rank scans the full index and reads KV. Exchange
            # queries and attention outputs, never historical keys or values.
            full = self.tp.all_gather(q).view(self.tp.size, len(x), -1, 256)
            if slot % self.tp.size == self.tp.rank:
                all_q = full.transpose(0, 1).reshape(len(x), 16, 256).contiguous()
                y = self.attend(x, p, slot, start, ctx, pool, all_q).float().contiguous()
            else:
                y = x.new_zeros((len(x), 16, 256), dtype=torch.float32)
            y = self.tp.all_reduce(y).chunk(self.tp.size, dim=1)[self.tp.rank].to(x.dtype)
        else:
            y = self.attend(x, p, slot, start, ctx, pool, q)
        return self.reduce_rows(self.linear(y.flatten(1), p + "wo", fp32=True))

    def attend(self, x, p, slot, start, ctx, pool, q):
        from freetoken.kernel.triton.qsa import qsa_sparse_paged_attention

        idx = p + "indexer."
        end = start + len(x)

        def norm(y, name):
            return F.layer_norm(y, (y.size(-1),), self.weight(idx + name + ".weight"),
                                self.weight(idx + name + ".bias"), self.config.index_eps)

        if pool is not None:
            keys_kv, values_kv, keys = pool.layers[slot]
        else:
            if slot not in self._indices:
                self._indices[slot] = x.new_empty((self.config.context_slots, 128))
            keys = self._indices[slot]
        keys[start:end] = norm(self.linear(x, idx + "wk"), "k_norm")
        # Keep writing index keys from position zero. Queries and scores are
        # disposable while all causal keys fit in the attention window.
        if end <= self.config.index_topk and self.reuse_ops:
            indices = None
        else:
            query = self.linear(norm(x, "q_input_norm"), idx + "wq_b").view(-1, 4, 128)
            weights = self.linear(x, idx + "weights_proj")
            indices = sparse_indices(query, keys[:end], weights, start, self.config.index_topk)
        # The paged cache writer takes one flat row per token, even for a single KV head.
        k = self.linear(x, p + "wk")
        v = self.linear(x, p + "wv")
        # PAGE_TABLE_WIDTH is a Triton constexpr. Keep the allocation width
        # fixed across steps. Only causal indices below end reach the kernel.
        if pool is not None:
            keys_kv[start:end], values_kv[start:end] = k, v
            table = pool.positions
        elif ctx is None:
            keys_kv, values_kv, positions = self._draft_kv
            keys_kv[start:end], values_kv[start:end] = k, v
            table = positions
        else:
            pool, batch = ctx.kv_cache, ctx.batch
            pool.store_kv(k, v, batch.out_loc, slot)
            table = ctx.page_table[batch.reqs[0].table_idx].view(1, -1)
            keys_kv = pool.k_cache(slot).view(-1, 256)
            values_kv = pool.v_cache(slot).view(-1, 256)
        if end <= self.config.index_topk:
            # All causal keys participate. A single FP32 softmax avoids split-K reductions
            # changing the route of a later expert when the prefill chunk size changes.
            rows = table[0, :end].long()
            keys_fp, values_fp = keys_kv[rows].float(), values_kv[rows].float()
            if ctx is not None and 1 < len(x) <= 32:
                # Softmax with a masked tail can select a different reduction tree.
                # Match the exact prefix length of each ordinary decode step.
                outputs = []
                for i in range(len(x)):
                    length = start + i + 1
                    scores = (q[i:i + 1].float() @ keys_fp[:length].T) * (256 ** -0.5)
                    outputs.append(scores.softmax(-1) @ values_fp[:length])
                y = torch.cat(outputs).to(x.dtype)
            else:
                scores = (q.float() @ keys_fp.T) * (256 ** -0.5)
                if indices is not None:
                    scores.masked_fill_(indices[:, None, :] < 0, -torch.inf)
                elif len(x) > 1:
                    positions = torch.arange(end, device=x.device)
                    scores.masked_fill_(positions[None, None, :] > positions[start:, None, None], -torch.inf)
                y = (scores.softmax(-1) @ values_fp).to(x.dtype)
        else:
            y = qsa_sparse_paged_attention(
                q, keys_kv.view(-1, 1, 1, 256), values_kv.view(-1, 1, 1, 256),
                indices, table.int(), q.new_zeros(len(x), dtype=torch.int32),
            )
        return y

    def dense_partial(self, x, p):
        clamp = self.config.clamp
        up = self.linear(x, p + "w1")
        hidden = (clamp * torch.tanh(up.float() / clamp)).relu().square().to(x.dtype)
        return self.linear(hidden, p + "w2", fp32=True)

    def moe(self, x, shortcut, p, bank):
        logits = self.linear(shortcut, p + "gate", fp32=True)
        if len(logits) < 4:
            logits = F.pad(logits, (0, 0, 0, 4 - len(logits)))
        weights, ids = route(logits, self.weight(p + "router_biases"),
                             self.config.num_experts_per_tok, self.config.routed_scaling_factor)
        weights, ids = weights[:len(x)], ids[:len(x)]
        z = self.linear(shortcut, p + "routed_expert_down_proj")
        z = self.experts[bank].routed_forward(z, weights, ids, reduce=False)
        shared = self.dense_partial(x, p + "shared_experts.")
        # The two sums are independent. Pack them into one FP32 collective, then apply
        # the nonlinear latent norm only to the complete 768-wide routed result.
        z, shared = self.reduce_rows(torch.cat((z, shared), dim=1)).split((768, 3072), dim=1)
        z = rms(z, self.weight(p + "routed_expert_norm.weight"), self.config.rms_norm_eps)
        return self.linear(z, p + "routed_expert_up_proj", fp32=True) + shared

    def embeddings(self, ids):
        embed = self.weight("tok_embeddings.weight")
        local = ids.long() - self.tp.rank * len(embed)
        valid = (local >= 0) & (local < len(embed))
        x = embed[local.clamp(0, len(embed) - 1)] * valid[:, None]
        return self.tp.all_reduce(x.float())

    def logits(self, hidden):
        weight = self.weight("output.weight").T
        local = torch.mm(F.pad(hidden, (0, 0, 0, 4 - len(hidden))), weight,
                         out_dtype=torch.float32)[:len(hidden)]
        # NCCL concatenates in rank-major order. Each verify row has its own vocabulary.
        parts = self.tp.all_gather(local).view(self.tp.size, len(hidden), -1)
        return parts.transpose(0, 1).reshape(len(hidden), -1)

    def commit_prefix(self, start, count):
        if not 1 <= count <= self._offset - start:
            raise ValueError("invalid Nano verify prefix")
        for p, (history, states) in self._history.items():
            if len(states) != self._offset - start:
                raise RuntimeError("missing Nano verify states")
            # Replay stages these views before any section reuses graph storage.
            self._history[p] = ({k: rows[count:count + 3] for k, rows in history.items()},
                                states[count - 1:count])
        self._offset = start + count

    def _section(self, blocks, streams, attention, verify):
        for block in blocks:
            p = f"layers.{block.mixer}."
            if block.bank is not None:
                shortcut = self.read(streams, p, "shortcut_moe")
            if block.sparse:
                y = attention
            else:
                x = self.read(streams, p, "attention")
                y = self.gdp(x, p + "attention.", verify)
            streams = self.write(streams, y, p, "attention")
            if block.dense is not None:
                p = f"layers.{block.dense}."
                y = self.reduce_rows(self.dense_partial(self.read(streams, p, "ffn"), p + "ffn.ffn."))
            elif block.bank is not None:
                y = self.moe(self.read(streams, p, "ffn"), shortcut, p, block.bank)
            else:
                continue
            streams = self.write(streams, y, p, "ffn")
        return streams

    def forward(self):
        from freetoken.moe import split_check

        ctx = get_global_ctx()
        batch = ctx.batch
        verify = batch.phase == "verify"
        if len(batch.reqs) != 1 or (verify and batch.features is None):
            raise ValueError("Nano supports a single stream with optional MTP")
        req = batch.reqs[0]
        start = req.cached_len
        if start == 0:
            self._history.clear()
            self._uid = req.uid
        elif req.uid != self._uid or start != self._offset:
            raise RuntimeError("Nano state does not match the request prefix")
        ids = batch.input_ids
        streams = self.embeddings(ids).unsqueeze(1).expand(-1, 3, -1)
        eligible = (verify and len(ids) == 4 and self.graph_verify and self.reuse_ops
                    and self.tp.size == 4 and not split_check.ENABLED and start > 0)
        if eligible and self._warm:
            for graph in self._graphs.values():
                graph.stage_history(self._history)
        slot = 0
        for i, blocks in enumerate(self._sections):
            attention = None
            if blocks[0].sparse:
                p = f"layers.{blocks[0].mixer}."
                x = self.read(streams, p, "attention")
                attention = self.sparse(x, p + "attention.", slot, start, ctx)
                slot += 1
            if eligible and self._warm:
                if i not in self._graphs:
                    graph = VerifySection(self, blocks, streams, attention, self._graph_pool)
                    graph.stage_history(self._history)
                    self._graphs[i] = graph
                    if self._graph_pool is None:
                        self._graph_pool = graph.graph.pool()
                streams = self._graphs[i].replay(streams, attention, self._history)
            else:
                streams = self._section(blocks, streams, attention, verify)
        if eligible:
            self._warm = True
        self._offset = start + len(ids)
        hidden = self.read(streams if batch.features is not None else streams[-1:], "", "final")
        if batch.features is not None:
            batch.features.final_hidden(hidden)
        return self.logits(hidden if verify else hidden[-1:])
