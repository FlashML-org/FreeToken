"""DSparkProposer: drafts one block of k tokens per step with a DSpark draft over the target's tapped features.

The draft's context K/V are extra layers of the target's KV pool, one per draft layer: a local layer joins the
sliding-window group and a global one the full group. So they take the target's slots, and every free,
rollback and prefix-cache resume of the target covers them too. A position's context K/V read the tokens up to
it only, so no lookahead key is needed.
"""

from __future__ import annotations

import itertools
from dataclasses import replace
from typing import TYPE_CHECKING, ClassVar, List

import torch

from freetoken.engine.sample import make_device_tensor
from freetoken.kernel.triton.attention import MAX_DECODE_ROWS, decode_kv_split_cap, decode_paged_attention, extend_paged_attention, gather_kv_indices
from freetoken.spec.proposer import DraftContext, Proposer, SpecProposal, check_draft_path
from freetoken.utils import init_logger

if TYPE_CHECKING:
    from freetoken.core import Batch, Req
    from freetoken.models.inkling2.dspark import Inkling2DSparkConfig, Inkling2DSparkDraft

logger = init_logger(__name__)


class DSparkFeatureSink:
    """The tapped visits' outputs and the final hidden of every row, side by side in ``buffer [rows, taps*H]``."""

    def __init__(self, config: Inkling2DSparkConfig, buffer: torch.Tensor) -> None:
        self.cols = config.tap_sources()
        self.wanted_layers = frozenset(self.cols)
        self.final_col, self.hidden, self.buffer = config.num_taps - 1, config.hidden_size, buffer
        self.got: set[int] = set()

    def write_column(self, col: int, x: torch.Tensor) -> None:
        self.buffer[: x.shape[0], col * self.hidden : (col + 1) * self.hidden].copy_(x)

    def final_hidden(self, x: torch.Tensor) -> None:
        self.got.add(-1)
        self.write_column(self.final_col, x)

    def layer_output(self, layer_id: int, x: torch.Tensor, residual: torch.Tensor | None = None, num_streams: int = 1) -> None:
        assert residual is None and num_streams == 1, "Inkling 2 hands over one summed stream"
        self.got.add(layer_id)
        for col in self.cols[layer_id]:
            self.write_column(col, x)


def dspark_draft_ref(config) -> str:
    drafts = dict(config.model_spec.spec_drafts)
    if "dspark" not in drafts:
        raise ValueError(f"DSpark is not supported for {config.hf_config.architectures[0]}")
    return drafts["dspark"]


def dspark_draft_config(config) -> Inkling2DSparkConfig:
    from freetoken.models.register import _load_attr

    module = dspark_draft_ref(config).split(":")[0]
    return _load_attr(module, "parse_dspark_config")(config.hf_config, config.model_config)


def with_draft_kv_layers(model_config, draft: Inkling2DSparkConfig):
    """``model_config`` with one KV layer per draft layer after the target's: local layers in the sliding-window group, the others in the full group."""
    base = model_config.kv_layer_count
    groups = {g.name: g for g in model_config.attention_groups}
    full, swa = groups.get("full"), groups.get("swa")
    if full is None or swa is None:
        raise ValueError("DSpark keeps its context K/V on the target's full and sliding-window KV groups")
    for group in (full, swa):
        if (group.num_kv_heads, group.head_dim) != (draft.num_kv_heads, draft.head_dim):
            raise ValueError(
                f"the DSpark draft's K/V ({draft.num_kv_heads} heads x {draft.head_dim}) do not fit the target's {group.name} KV "
                f"({group.num_kv_heads} x {group.head_dim})"
            )
    # the target frees a slot's window K/V once it leaves its window, so a wider draft window would read freed slots
    if draft.window > swa.sliding_window:
        raise ValueError(f"the DSpark draft's window {draft.window} exceeds the target's {swa.sliding_window}")
    local = tuple(base + i for i in range(draft.num_layers) if i in draft.local_layers)
    others = tuple(base + i for i in range(draft.num_layers) if i not in draft.local_layers)
    new_groups = tuple(
        replace(g, layer_ids=g.layer_ids + (local if g is swa else others)) if g in (full, swa) else g
        for g in model_config.attention_groups
    )
    return replace(model_config, num_kv_layers=base + draft.num_layers, attention_groups=new_groups)


def window_context(table: torch.Tensor, rows: torch.Tensor, starts: torch.Tensor, window: int, to_window_slot) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """``(indptr, slots, lengths)``: the window slots of positions ``[max(0, p - window), p)`` of each request, ``lengths[i]`` of them from ``slots[indptr[i]]``.

    ``indptr`` is not a CSR offset list: ``indptr[i + 1] - indptr[i]`` can run past ``lengths[i]``, so readers bound each request by its lengths or positions.

    Every request gets ``window`` entries whatever its ``p``, so the shapes stay fixed for a captured graph.
    """
    bs, dev = rows.shape[0], rows.device
    p = starts.to(torch.int32)
    lengths = torch.clamp(p, max=window)
    pos = (starts.view(-1, 1) - window + torch.arange(window, device=dev)).clamp(min=0)
    slots = to_window_slot(table[rows.view(-1, 1), pos]).view(-1)
    indptr = torch.cat([torch.arange(bs, device=dev, dtype=torch.int32) * window + (window - lengths), p.new_full((1,), bs * window)])
    return indptr, slots, lengths


class DSparkProposer(Proposer):
    # the support of a sampled draft: the step's top logits at the request's temperature
    SAMPLE_TOP_K: ClassVar[int] = 64

    @classmethod
    def num_steps(cls, config) -> tuple[int, int]:
        # one forward drafts the whole trained block [anchor, mask x (block-1)]; a smaller k keeps its first drafts
        k = dspark_draft_config(config).block_size - 1
        return k, k

    @classmethod
    def adjust_config(cls, config, override) -> None:
        from freetoken.models.inkling2.dspark import mtp_file

        super().adjust_config(config, override)
        if config.speculative_token_map:
            raise ValueError("--speculative-token-map does not apply to DSpark, whose Markov head biases the whole vocabulary")
        if config.use_dummy_weight:
            raise ValueError("DSpark reads its draft from the checkpoint, so it cannot run with --dummy-weight")
        draft = dspark_draft_config(config)
        path = config.speculative_draft_model_path or config.model_path
        if config.speculative_draft_model_path:
            check_draft_path(path)
        # before the target loads, which takes minutes
        mtp_file(path)
        override("model_config", with_draft_kv_layers(config.model_config, draft))

    @classmethod
    def budget(cls, config) -> tuple[int, int]:
        c, item = dspark_draft_config(config), config.dtype.itemsize
        feature = c.num_taps * c.hidden_size * item
        verify = config.max_running_req * (config.speculative_num_steps + 1) * feature
        prefill = getattr(config, "max_extend_tokens", 8192) * feature
        f_rnn = (config.max_running_req + 1) * c.hidden_size * item
        # a block runs up to block_size - 1 positions past the last one a request may take
        rope = (config.max_seq_len + c.block_size) * c.head_dim * 4
        # the draft attention's per-step scratch: every request's slot list and the split partials
        bs, H = config.max_running_req, c.num_heads
        indices = bs * (config.max_seq_len + c.block_size) * 4
        dev = torch.cuda.current_device()
        rows = max(b * decode_kv_split_cap(b, H, c.num_kv_heads, dev, config.kv_format) for b in range(1, bs + 1)) * c.block_size
        partials = rows * H * (c.head_dim + 1) * 4
        return verify + prefill + f_rnn + rope + indices + partials, 0

    @classmethod
    def target_may_be_windowed(cls, config) -> bool:
        # the context K/V live on the target's own layers, which every window free covers
        return True

    def __init__(self, config, target_model) -> None:
        from freetoken.models.register import _load_attr

        super().__init__(config, target_model)
        self.device = target_model.lm_head.weight.device
        self.draft_config = c = dspark_draft_config(config)
        path = config.speculative_draft_model_path or config.model_path
        draft_cls = _load_attr(*dspark_draft_ref(config).split(":"))
        self.draft: Inkling2DSparkDraft = draft_cls.load(c, target_model, path)
        self.softcap = config.model_config.final_logit_softcapping
        self.block, self.width = c.block_size, self.k + 1
        # the draft's KV layers follow the target's in the pool
        self.kv_base = config.model_config.kv_layer_count - c.num_layers
        self.aux_buf = self.f_rnn = None
        self.pending_prefill: tuple[DSparkFeatureSink, list[tuple[int, int]]] | None = None
        self.step_graphs: dict[tuple[int, bool], torch.cuda.CUDAGraph] = {}
        self.advance_graphs: dict[int, torch.cuda.CUDAGraph] = {}
        logger.info_rank0(
            f"speculative decoding: DSpark draft {c.num_layers} layers (local {list(c.local_layers)}, window {c.window}), "
            f"block {c.block_size}, {self.k} drafts per step, features of target visits {list(c.taps)} (the last is the final hidden)"
        )

    # ------------------------------------------------------------------ lifecycle

    def attach(self, ctx: DraftContext) -> None:
        super().attach(ctx)
        c, mr = self.draft_config, self.config.max_running_req
        self.aux_buf = torch.zeros(mr * self.width, c.num_taps * c.hidden_size, dtype=self.draft.dtype, device=ctx.device)
        self.f_rnn = torch.zeros(mr + 1, c.hidden_size, dtype=self.draft.dtype, device=ctx.device)
        self.draft.build_rope(ctx.page_table.shape[1] + self.block)

    def detach(self, *, keep_kv: bool) -> None:
        self.step_graphs, self.advance_graphs = {}, {}
        self.aux_buf = self.f_rnn = None
        self.pending_prefill = None
        super().detach(keep_kv=keep_kv)

    # ------------------------------------------------------------------ target features

    def feature_sink(self, batch: Batch) -> DSparkFeatureSink:
        c = self.draft_config
        if batch.phase == "verify":
            return DSparkFeatureSink(c, self.aux_buf)
        spans = [(req.table_idx, req.device_len - req.cached_len) for req in batch.reqs]
        rows = sum(n for _, n in spans)
        sink = DSparkFeatureSink(c, torch.empty(rows, c.num_taps * c.hidden_size, dtype=self.draft.dtype, device=self.device))
        self.pending_prefill = sink, spans
        return sink

    def store_context(self, features: torch.Tensor, positions: torch.Tensor, out_loc: torch.Tensor, pick: torch.Tensor, rows: torch.Tensor) -> None:
        """Context K/V of the ``features`` rows, and the Markov context of the rows ``pick`` into ``f_rnn[rows]``."""
        kv = self.ctx.kv_cache
        mixed = self.draft.mix(features, pick, self.f_rnn, rows)
        for i in range(self.draft_config.num_layers):
            k, v = self.draft.context_kv(i, mixed[i], positions)
            kv.store_kv(k.flatten(1), v.flatten(1), out_loc, self.kv_base + i)

    def on_prefill(self, batch: Batch, next_tokens_gpu: torch.Tensor) -> None:
        """Context K/V of every chunk row, and each request's Markov context from its last row."""
        (sink, spans), self.pending_prefill = self.pending_prefill, None
        if sink.got != set(sink.wanted_layers) | {-1}:
            raise RuntimeError(
                f"the target handed the DSpark draft visits {sorted(sink.got - {-1})}, not {sorted(sink.wanted_layers)} "
                "and the final hidden: its forward does not export every tap to the feature sink"
            )
        n = sink.buffer.shape[0]
        last = make_device_tensor(list(itertools.accumulate(m for _, m in spans)), torch.int64, self.device) - 1
        table = make_device_tensor([row for row, _ in spans], torch.int64, self.device)
        self.store_context(sink.buffer, batch.positions[:n], batch.out_loc[:n], last, table)

    def advance_context(self, n: int, bs: int, positions: torch.Tensor, out_loc: torch.Tensor, emitted: torch.Tensor, rows: torch.Tensor) -> None:
        """The first ``n`` verify rows' context K/V, and each of the ``bs`` requests' Markov context from its last accepted row."""
        pick = torch.arange(bs, device=self.device) * self.width + emitted[:bs]
        self.store_context(self.aux_buf[:n], positions[:n], out_loc[:n], pick, rows[:bs])

    def post_verify(self, batch: Batch, out: torch.Tensor, emitted: torch.Tensor) -> None:
        """Context K/V of every verify row, and each request's Markov context from its last accepted row."""
        # a rejected row's slot is freed with the row, and the next verify writes its position again
        bs, padded = batch.size, batch.padded_size
        n = padded * self.width
        graph = self.advance_graphs.get(padded)
        if graph is None:
            self.advance_context(bs * self.width, bs, batch.positions, batch.out_loc, emitted.to(self.device), batch.active_table_idx.to(self.device))
            return
        positions, out_loc, accepted, rows = self.advance_inputs
        positions[:n].copy_(batch.positions[:n])
        out_loc[:n].copy_(batch.out_loc[:n])
        accepted[:padded].zero_()
        accepted[:bs].copy_(emitted[:bs])
        rows[:padded].copy_(batch.active_table_idx[:padded])
        graph.replay()

    # ------------------------------------------------------------------ draft step

    def block_attention(self, rows: torch.Tensor, starts: torch.Tensor):
        """``attend(layer, q, k, v)`` for the draft's block forward: the block's own keys plus the context below each start."""
        if self.width < self.block or self.block > MAX_DECODE_ROWS:
            # the verify allocates slots for k + 1 rows only, so the later block rows have none to store their K/V in;
            # and the decode kernel takes at most MAX_DECODE_ROWS rows per request
            return self.extend_block_attention(rows, starts)
        c, kv, table = self.draft_config, self.ctx.kv_cache, self.ctx.page_table
        bs, block, dev = rows.shape[0], self.block, rows.device
        H, Hkv, D = c.num_heads, c.num_kv_heads, c.head_dim
        qo_indptr = torch.arange(bs + 1, device=dev, dtype=torch.int32) * block
        # NOTE: the scheduler allocates the verify rows' slots before the draft step; post_verify overwrites the block K/V stored here
        out_loc = table[rows.view(-1, 1), starts.view(-1, 1) + torch.arange(block, device=dev)].view(-1)
        ends = (starts + block).to(torch.int32)
        full_indptr = torch.cat([ends.new_zeros(1), ends.cumsum(0, dtype=torch.int32)])
        full_indices = torch.empty(bs * table.shape[1], dtype=torch.int32, device=dev)
        gather_kv_indices(table, rows, full_indptr.view(1, -1), full_indices.view(1, -1))
        local_window = c.window + block
        local_indptr, local_indices, n_local = window_context(table, rows, starts + block, local_window, kv.translate_loc_from_full_to_swa)
        # every row sits at the block's last key, so it sees the whole block
        full_pos, local_pos = ((n - 1).repeat_interleave(block) for n in (ends, n_local))
        splits = decode_kv_split_cap(bs, H, Hkv, dev.index, kv.kv_format)
        logits = torch.empty(bs * block, H, splits, D, dtype=torch.float32, device=dev)
        lse = torch.empty(bs * block, H, splits, dtype=torch.float32, device=dev)

        def attend(layer: int, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
            kv_layer = self.kv_base + layer
            local = layer in c.local_layers
            kv.store_kv(k.flatten(1), v.flatten(1), out_loc, kv_layer)
            return decode_paged_attention(
                q, kv.k_cache(kv_layer).view(-1, Hkv, D), kv.v_cache(kv_layer).view(-1, Hkv, D),
                local_indptr if local else full_indptr, local_indices if local else full_indices,
                local_pos if local else full_pos, logits, lse, D**-0.5,
                # the slot list already holds just the window; the same window here only bounds the split count
                sliding_window=local_window if local else None,
                kv_format=kv.kv_format, k_scale=kv.k_scale(kv_layer), v_scale=kv.v_scale(kv_layer),
                qo_indptr=qo_indptr, max_q_len=block,
            )

        return attend

    def extend_block_attention(self, rows: torch.Tensor, starts: torch.Tensor):
        """:meth:`block_attention` with the block's K/V kept out of the pool."""
        c, kv, table = self.draft_config, self.ctx.kv_cache, self.ctx.page_table
        bs, block, dev = rows.shape[0], self.block, rows.device
        qo_indptr = torch.arange(bs + 1, device=dev, dtype=torch.int32) * block
        p = starts.to(torch.int32)
        width = table.shape[1]
        # global layers read the table rows themselves: positions [0, p)
        full_indptr = torch.cat([rows.to(torch.int32) * width, p.new_zeros(1)])
        full_indices = table.view(-1)
        local_indptr, local_indices, n_local = window_context(table, rows, starts, c.window, kv.translate_loc_from_full_to_swa)
        # every row of a block attends to the whole block
        local_ends, full_ends = ((prefix + block).repeat_interleave(block) for prefix in (n_local, p))

        def attend(layer: int, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
            kv_layer = self.kv_base + layer
            local = layer in c.local_layers
            Hkv, D = c.num_kv_heads, c.head_dim
            return extend_paged_attention(
                q, kv.k_cache(kv_layer).view(-1, Hkv, D), kv.v_cache(kv_layer).view(-1, Hkv, D),
                qo_indptr, local_indptr if local else full_indptr, local_indices if local else full_indices,
                n_local if local else p, block, D**-0.5, k_extend=k, v_extend=v,
                block_ends=local_ends if local else full_ends,
                kv_format=kv.kv_format, k_scale=kv.k_scale(kv_layer), v_scale=kv.v_scale(kv_layer),
            )

        return attend

    def draft_step(self, anchor, starts, rows, temps, greedy, sample: bool):
        """``(tokens [bs, k], support, probs)``; support and probs are None unless ``sample``, where a greedy row takes its argmax."""
        positions = (starts.view(-1, 1) + torch.arange(self.block, device=starts.device)).view(-1)
        hidden = self.draft.forward_block(anchor, positions, self.block_attention(rows, starts))
        hidden, f_rnn = hidden[:, 1 : self.width], self.f_rnn[rows]
        if not sample:
            return self.draft.walk(hidden, anchor, f_rnn, self.softcap), None, None
        support, probs = [], []
        first = torch.zeros(anchor.shape[0], dtype=torch.int64, device=anchor.device)

        def pick(j: int, logits: torch.Tensor) -> torch.Tensor:
            vals, ids = logits.float().topk(self.SAMPLE_TOP_K, dim=-1)
            q = torch.softmax(vals / temps[:, None], dim=-1)
            # a greedy row verifies its argmax, which topk puts first
            q = torch.where(greedy[:, None], torch.nn.functional.one_hot(first, q.shape[1]).float(), q)
            idx = (q.cumsum(-1) < torch.rand(q.shape[0], 1, device=q.device)).sum(-1, keepdim=True).clamp(max=q.shape[1] - 1)
            support.append(ids)
            probs.append(q)
            return ids.gather(1, idx).squeeze(1)

        tokens = self.draft.walk(hidden, anchor, f_rnn, self.softcap, pick)
        return tokens, torch.stack(support, dim=1), torch.stack(probs, dim=1)

    def capture_graphs(self, bs_list: List[int], pool) -> None:
        """Per batch size, one graph for a greedy draft step, one for a sampled one, and one for the context advance after a verify."""
        if not bs_list:
            return
        ctx, dev, max_bs = self.ctx, self.device, max(bs_list)
        dummy = ctx.dummy_req.table_idx
        n = max_bs * self.width
        self.step_inputs = (
            torch.zeros(max_bs, dtype=torch.int64, device=dev),           # anchor
            torch.zeros(max_bs, dtype=torch.int64, device=dev),           # starts
            torch.full((max_bs,), dummy, dtype=torch.int64, device=dev),  # table rows
            torch.ones(max_bs, dtype=torch.float32, device=dev),          # temperature
            torch.ones(max_bs, dtype=torch.bool, device=dev),             # greedy
        )
        # outside the graph pool: the target's verify graph, captured first, reuses its blocks before the rejection reads these
        self.step_outputs = (
            torch.zeros(max_bs, self.k, dtype=torch.int64, device=dev),
            torch.zeros(max_bs, self.k, self.SAMPLE_TOP_K, dtype=torch.int64, device=dev),
            torch.zeros(max_bs, self.k, self.SAMPLE_TOP_K, dtype=torch.float32, device=dev),
        )
        self.advance_inputs = (
            torch.zeros(n, dtype=torch.int32, device=dev),                # positions
            # the warm-up run writes here: the dummy page, not a slot the prefix cache may hold
            ctx.page_table[dummy, :1].repeat(n),                          # out_loc
            torch.zeros(max_bs, dtype=torch.int64, device=dev),           # accepted drafts
            torch.full((max_bs,), dummy, dtype=torch.int64, device=dev),  # table rows
        )

        def step(bs: int, sample: bool) -> None:
            for out, got in zip(self.step_outputs, self.draft_step(*(t[:bs] for t in self.step_inputs), sample)):
                if got is not None:
                    out[:bs].copy_(got)

        def advance(bs: int) -> None:
            self.advance_context(bs * self.width, bs, *self.advance_inputs)

        for bs in sorted(bs_list, reverse=True):
            for key, fn, graphs in (
                ((bs, False), lambda: step(bs, False), self.step_graphs),
                ((bs, True), lambda: step(bs, True), self.step_graphs),
                (bs, lambda: advance(bs), self.advance_graphs),
            ):
                # outside the graph: triton compiles and the allocator warms up here
                with torch.cuda.stream(ctx.stream):
                    fn()
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph, pool=pool, stream=ctx.stream):
                    fn()
                if pool is None:
                    pool = graph.pool()
                graphs[key] = graph
        logger.info_rank0(f"speculative decoding: DSpark draft graphs captured for bs {sorted(bs_list)}")

    def propose(self, reqs: List[Req], rows: torch.Tensor, pending: torch.Tensor) -> SpecProposal:
        bs = len(reqs)
        greedy = [r.sampling_params.is_greedy for r in reqs]
        sample = not all(greedy)
        padded = next((b for b in sorted({b for b, _ in self.step_graphs}) if b >= bs), None)
        pad = (padded or bs) - bs
        pin = dict(pin_memory=True)
        starts = torch.tensor([r.cached_len for r in reqs] + [0] * pad, dtype=torch.int64, **pin)
        flags = torch.tensor(greedy + [True] * pad, dtype=torch.bool, **pin)
        temps = torch.tensor([1.0 if g else max(r.sampling_params.temperature, 1e-5) for r, g in zip(reqs, greedy)] + [1.0] * pad, dtype=torch.float32, **pin)
        if padded is None:
            to = lambda t: t.to(self.device, non_blocking=True)  # noqa: E731
            tokens, support, probs = self.draft_step(pending.to(torch.int64), to(starts), rows, to(temps), to(flags), sample)
        else:
            anchor, g_starts, g_rows, g_temps, g_greedy = self.step_inputs
            anchor[:bs].copy_(pending)
            g_rows[:bs].copy_(rows)
            if pad:
                # padded rows draft on the dummy table row at position 0
                anchor[bs:padded].zero_()
                g_rows[bs:padded].fill_(self.ctx.dummy_req.table_idx)
            g_starts[:padded].copy_(starts, non_blocking=True)
            g_temps[:padded].copy_(temps, non_blocking=True)
            g_greedy[:padded].copy_(flags, non_blocking=True)
            self.step_graphs[(padded, sample)].replay()
            tokens, support, probs = (t[:bs] for t in self.step_outputs)
        return SpecProposal(tokens, support, probs) if sample else SpecProposal(tokens)
