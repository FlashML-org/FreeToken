"""Qwen3.8-Flash-Next QSA compressed-block sparse attention backend.

Serves ``AttnType.QSA`` over ``kvcache/qsa_pool.py``: paged GQA K/V for the 12 full-attention
layers, a compressed index-key slab holding one key per ``index_ratio`` tokens, and a
per-request pending ring for the group a forward leaves open. The 36 GDN layers never reach
this backend, and the model has no dense attention layer, so :meth:`forward` is not served --
``models/qwen4_exp/attention.py`` calls :meth:`qsa_plan` before its projections, then
:meth:`qsa_prepare` (steps 1-4, one kernel), :meth:`qsa_select` (5) and :meth:`qsa_attend` (6).

One QSA layer's forward, all ragged over ``[T, ...]`` metadata:

1. pool each row's closing group (members at positions >= ``cached_len`` come from this
   forward's raw index keys, the older ones from the pending ring), zero-centered rmsnorm it
   and rope it at the group's first position, then scatter it into the slab row
   ``out_loc // index_ratio`` (rows whose group does not close land on the request's scratch
   row and are never read);
2. store this forward's last ``ring_capacity`` raw index keys per request into the ring;
3. norm+rope the indexer queries at their own positions;
4. norm+rope the attention q/k and store K/V at ``batch.out_loc``;
5. score every COMPLETE visible block (``sum_h relu(<q_h, k_bar_b>) / sqrt(index_head_dim)``,
   clamped to ``kvlen // index_ratio`` -- slab rows are never cleared, so stale rows must stay
   unreachable), take the top ``index_budget // index_ratio`` blocks, expand them to token
   indices plus the causal tail of the open group;
6. attend to exactly those tokens.

Addressing: the engine pins ``page_size == 64`` (this backend's ``page_sizes``), so a group of
``index_ratio`` tokens never straddles a page and ``block_table[req, p] = page_table[req, p *
64] // 64`` names both the K/V page and, viewed as ``page_size // index_ratio`` compressed
rows, the block's slab page. Decode stages that table plus the live lengths and table_idx into
static buffers (``prepare_for_replay``) so the whole path is CUDA-graph capturable.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import TYPE_CHECKING, Callable, List

import torch
from freetoken.core import Batch, get_global_ctx
from freetoken.utils import init_logger

from .base import AttentionSpec, BaseAttnBackend, BaseAttnMetadata

logger = init_logger(__name__)

if TYPE_CHECKING:
    from freetoken.models import ModelConfig

_CPU_PINNED = {"device": "cpu", "dtype": torch.int32, "pin_memory": True}
# Block-score transient budget (vLLM's number): the fp32 [rows, n_blocks] logits tile is
# 256 KB per row at a 1M-token context, so a long prefill must be scored in row chunks.
_LOGITS_WORKSPACE_BYTES = 128 << 20


def _uniform_rows(seqlens_q: list[int]) -> int:
    """Rows per request when every request has the same small number (decode, spec verify), else 1."""
    from freetoken.kernel.triton.qsa.score import MAX_ROWS_PER_REQUEST

    rows = seqlens_q[0] if seqlens_q else 1
    return rows if 1 <= rows <= MAX_ROWS_PER_REQUEST and all(n == rows for n in seqlens_q) else 1


TORCH_TOPK_ENV = "FREETOKEN_QSA_TORCH_TOPK"


def _resolve_block_topk() -> Callable | None:
    """The in-repo Triton selection (top-k and expansion), or None to fall back on torch.topk."""
    if os.getenv(TORCH_TOPK_ENV, "0") == "1":
        logger.info(f"qsa_sparse block top-k: torch.topk ({TORCH_TOPK_ENV}=1)")
        return None
    try:
        from freetoken.kernel.triton.qsa import qsa_select
    except Exception as exc:
        logger.info(f"qsa_sparse block top-k: torch.topk (triton unavailable: {exc})")
        return None
    logger.info("qsa_sparse block top-k: triton qsa_select")
    return qsa_select


@dataclass
class QSASparseMetadata(BaseAttnMetadata):
    # fmt: off
    is_decode:        bool
    last_indices:     torch.Tensor  # gpu
    qo_indptr_cpu:    torch.Tensor  # cpu pinned int32 [bs+1]
    kv_len_cpu:       torch.Tensor  # cpu pinned int32 [bs]
    rows_per_req:     int = 1       # >1: every request has this many consecutive rows (spec verify), scored together
    max_extend_len:   int = 1       # most rows of one request in this forward
    # Ragged per-token / per-request addressing. Decode defers these to the static graph
    # buffers (prepare_for_replay) or to a lazy eager snapshot at the first QSA layer.
    token_to_req:     torch.Tensor | None = None  # [T] int32
    cu_seqlens:       torch.Tensor | None = None  # [bs+1] int32
    seq_lens:         torch.Tensor | None = None  # [bs] int32, device_len
    ring_slots:       torch.Tensor | None = None  # [bs] int32, Req.table_idx
    block_table:      torch.Tensor | None = None  # [bs, W//page_size] int32, physical page ids
    # Per-forward scatter plans, built once by the first QSA layer and reused by the rest.
    # positions is bound here (not in prepare_metadata) because a capture batch has none yet.
    cmp_rows:         torch.Tensor | None = None  # [T] int32, compressed slab destination
    ring_rows:        torch.Tensor | None = None  # [T] int32, flat ring row or -1
    positions:        torch.Tensor | None = None  # [T] int32, logical query positions
    # mrope only, built once per forward: row r of the caches is token r's [cos | sin] (queries) or its group start's (keys)
    q_rope_cache:     torch.Tensor | None = None  # [T, rotary_dim] float32
    k_rope_cache:     torch.Tensor | None = None  # [T, rotary_dim] float32
    # Ragged prefill tile map, cached per forward across QSA layers when rows_per_req == 1 and max_extend_len > 1.
    tile_starts:      torch.Tensor | None = None  # [num_q_tiles] int32
    tile_counts:      torch.Tensor | None = None  # [num_q_tiles] int32
    tile_size:        int = 1
    tile_ranges:      tuple[int, list[tuple[int, int, int, int]]] | None = None  # (rows_per_chunk, [(start, end, t0, t1)])
    tile_starts_cpu:  torch.Tensor | None = None  # [num_q_tiles] int32 cpu pinned
    tile_counts_cpu:  torch.Tensor | None = None  # [num_q_tiles] int32 cpu pinned
    q_index:          torch.Tensor | None = None  # [T, index_heads, index_head_dim], the current layer's normed+roped index queries
    # fmt: on

    def get_last_indices(self, bs: int) -> torch.Tensor:
        return self.last_indices[:bs]


class QSASparseAttnBackend(BaseAttnBackend):
    def __init__(self, config: ModelConfig) -> None:
        from freetoken.kvcache.qsa_pool import QSAKVCache

        args = config.qwen4_args
        assert args is not None, "qsa_sparse backend needs ModelConfig.qwen4_args"
        self.head_dim = config.head_dim
        self.index_heads = args.index_n_heads
        self.token_topk = args.index_budget
        self.kvcache = get_global_ctx().kv_cache
        assert isinstance(self.kvcache, QSAKVCache), (
            f"qsa_sparse backend needs a QSA pool, got {type(self.kvcache).__name__}"
        )
        self.device = self.kvcache.device
        self.dtype = self.kvcache.dtype
        self.index_dtype = torch.uint8 if self.kvcache.index_fp8 else self.dtype
        self.index_head_dim = self.kvcache.index_head_dim
        self.ratio = self.kvcache.index_ratio
        self.ring_capacity = self.kvcache.ring_capacity
        self.page_size = get_global_ctx().page_size
        assert self.page_size % self.ratio == 0, (
            f"QSA needs page_size ({self.page_size}) divisible by index_ratio ({self.ratio})"
        )
        self.cmp_page_size = self.page_size // self.ratio
        self.block_topk = self.token_topk // self.ratio
        self.select_width = self.token_topk + self.ratio - 1
        assert self.token_topk % self.ratio == 0, "QSA budget must be a whole number of blocks"
        # The sparse attend kernel bakes 1/sqrt(head_dim) into its exp2 scale.
        assert config.attn_sm_scale in (None, self.head_dim**-0.5), (
            "qsa_sparse serves the default 1/sqrt(head_dim) attention scale only"
        )
        # QSA layer -> index slab slot, in sparse-layer order (the pool's own convention).
        group = self._qsa_group(config)
        self._idx_slot = {lid: i for i, lid in enumerate(group.layer_ids)}
        self.rotary_config = group.rotary_config
        assert (group.rotary_config.scaling or {}).get("rope_type") != "proportional", (
            "qsa_prepare ropes the attention q/k with the indexer's rope table, which is not the attention's under proportional rope"
        )
        self._index_cos_sin: torch.Tensor | None = None
        self._section_table: torch.Tensor | None = None
        if group.rotary_config.mrope_section is not None:
            from freetoken.layers.rotary import build_section_table

            self._section_table = build_section_table(
                tuple(group.rotary_config.mrope_section), group.rotary_config.mrope_layout
            ).to(self.device)

        from freetoken.kernel.triton.qsa import FUSED_KV_FORMATS

        self.kv_format = self.kvcache.kv_format.name
        assert self.kv_format in FUSED_KV_FORMATS, f"qsa_prepare cannot store {self.kv_format} K/V"
        self._block_topk_kernel = _resolve_block_topk()
        # decode staging (static buffers under CUDA graphs; eager decode snapshots per step)
        self._graph: dict[str, torch.Tensor] = {}
        self.eager_select_scratch: torch.Tensor | None = None
        self.capture_bs: List[int] = []
        self._capture_rows_per_req = 1

    @staticmethod
    def _qsa_group(config: ModelConfig):
        from freetoken.models.config import FullAttentionGroupConfig

        groups = [
            g
            for g in config.attention_groups
            if isinstance(g, FullAttentionGroupConfig) and g.index_ratio > 1
        ]
        assert len(groups) == 1, f"expected one QSA attention group, got {len(groups)}"
        return groups[0]

    # ----- slab views ---------------------------------------------------------------------
    def _cmp_pages(self, slot: int) -> torch.Tensor:
        """The compressed slab as ``[pages, page_size // ratio, 1, dim]``, the score kernel's
        paged layout. The scratch rows past ``cmp_scratch_base`` stay out of the view."""
        rows = self.kvcache.cmp_k_cache(slot)[: self.kvcache.cmp_scratch_base]
        return rows.view(-1, self.cmp_page_size, 1, self.index_head_dim)

    def _index_rope_cache(self) -> torch.Tensor:
        """cos/sin table of the indexer rope: same rotary_dim and frequencies as the main
        attention with ``head_size`` 128 instead of 256, so the attention's own table.

        The table itself (not RotaryEmbedding.forward) because the indexer's norm+rope is one
        fused kernel and the compressed keys rope at their group's position, not the query's."""
        if self._index_cos_sin is None:
            from freetoken.layers.rotary import rope_cos_sin_table

            rotary = self.rotary_config
            with torch.device(self.device):
                self._index_cos_sin = rope_cos_sin_table(
                    self.index_head_dim,
                    rotary.rotary_dim,
                    rotary.max_position,
                    rotary.base,
                    tuple(rotary.scaling.items()) if rotary.scaling else None,
                )
        return self._index_cos_sin

    # ----- metadata -----------------------------------------------------------------------
    def prepare_metadata(self, batch: Batch) -> None:
        reqs = batch.padded_reqs if hasattr(batch, "padded_reqs") else batch.reqs
        seqlens_q = [r.extend_len for r in reqs]
        seqlens_k = [r.device_len for r in reqs]
        is_decode = getattr(batch, "phase", None) == "decode"
        qo_indptr = torch.tensor([0] + seqlens_q, **_CPU_PINNED).cumsum_(0).to(torch.int32)
        kv_len = torch.tensor(seqlens_k, **_CPU_PINNED)
        last = (qo_indptr[1:].to(torch.int32) - 1).to(self.device, non_blocking=True)
        md = QSASparseMetadata(
            is_decode=is_decode,
            last_indices=last,
            qo_indptr_cpu=qo_indptr,
            kv_len_cpu=kv_len,
            rows_per_req=_uniform_rows(seqlens_q),
            max_extend_len=max(seqlens_q, default=1),
        )
        batch.attn_metadata = md
        if not is_decode:
            table_idx = torch.tensor([r.table_idx for r in reqs], **_CPU_PINNED)
            md.cu_seqlens = qo_indptr.to(self.device, non_blocking=True)
            # on device: a CPU repeat_interleave over 2+ requests starts the OpenMP pool on every verify step
            md.token_to_req = torch.repeat_interleave(
                torch.arange(len(reqs), dtype=torch.int32, device=self.device),
                md.cu_seqlens.diff(),
                output_size=sum(seqlens_q),
            )
            md.seq_lens = kv_len.to(self.device, non_blocking=True)
            md.ring_slots = table_idx.to(self.device, non_blocking=True)
            md.block_table = self._block_table(md.ring_slots.to(torch.int64))
            if md.rows_per_req == 1 and md.max_extend_len > 1:
                from freetoken.kernel.triton.qsa.score import build_prefill_tile_map, prefill_tile_size

                tile_size = prefill_tile_size(
                    self.index_heads, self.device.index, index_fp8=self.kvcache.index_fp8
                )
                if tile_size > 1:
                    ts_cpu, tc_cpu = build_prefill_tile_map(qo_indptr, tile_size=tile_size)
                    md.tile_size = tile_size
                    md.tile_starts_cpu, md.tile_counts_cpu = ts_cpu, tc_cpu
                    md.tile_starts = ts_cpu.to(self.device, non_blocking=True)
                    md.tile_counts = tc_cpu.to(self.device, non_blocking=True)
        # Decode addressing is DEFERRED: a graph-bound step stages it into the static
        # buffers (prepare_for_replay), an eager step snapshots at the first QSA layer.

    def _block_base_view(self) -> torch.Tensor:
        """Every-``page_size``-th column of the page table: the per-page base slots. A strided
        VIEW, so gathering rows through it materializes only [bs, W/page_size]."""
        return get_global_ctx().page_table[:, :: self.page_size]

    def _block_table(self, table_idx: torch.Tensor) -> torch.Tensor:
        return (self._block_base_view().index_select(0, table_idx) // self.page_size).to(
            torch.int32
        )

    def _stage_decode(self, md: QSASparseMetadata, bs: int, table_idx: torch.Tensor) -> None:
        """Copy this step's addressing into the static graph buffers and point the metadata
        at them (restage-per-replay, m3/dsa precedent)."""
        self._graph["block_table"][:bs].copy_(
            self._block_base_view().index_select(0, table_idx) // self.page_size
        )
        self._graph["kvlen"][:bs].copy_(md.kv_len_cpu.to(self.device, non_blocking=True))
        self._graph["table_idx"][:bs].copy_(table_idx)
        md.block_table = self._graph["block_table"][:bs]
        md.seq_lens = self._graph["kvlen"][:bs]
        md.ring_slots = self._graph["table_idx"][:bs]
        md.token_to_req = self._graph["token_to_req"][: bs * self._capture_rows_per_req]
        md.rows_per_req = _uniform_rows([self._capture_rows_per_req])
        md.cu_seqlens = self._graph["cu_seqlens"][: bs + 1]

    def _snapshot_decode(self, md: QSASparseMetadata, batch: Batch) -> None:
        """Eager decode (not graph-staged): this step's rows, once per forward. The live
        page-table row may mutate for the next batch while this one runs, so gather now."""
        reqs = batch.padded_reqs if hasattr(batch, "padded_reqs") else batch.reqs
        bs = len(reqs)
        table_idx = torch.tensor([r.table_idx for r in reqs], **_CPU_PINNED)
        md.ring_slots = table_idx.to(self.device, non_blocking=True)
        md.block_table = self._block_table(md.ring_slots.to(torch.int64))
        md.seq_lens = md.kv_len_cpu.to(self.device, non_blocking=True)
        md.token_to_req = torch.arange(bs, dtype=torch.int32, device=self.device)
        md.cu_seqlens = torch.arange(bs + 1, dtype=torch.int32, device=self.device)
        md.rows_per_req = 1

    # ----- dense layers -------------------------------------------------------------------
    def forward(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        layer_id: int,
        batch: Batch,
        attn_spec: AttentionSpec | None = None,
    ) -> torch.Tensor:
        raise NotImplementedError(
            "qsa_sparse serves QSA layers only (Qwen3.8-Flash-Next has no dense attention "
            "layer); the QSA layer calls qsa_plan, qsa_prepare, qsa_select and qsa_attend"
        )

    # ----- QSA layers ---------------------------------------------------------------------
    def qsa_plan(self, layer_id: int, batch: Batch) -> None:
        """Build this forward's index-write plan at the first QSA layer, before the projections."""
        md = batch.attn_metadata
        assert isinstance(md, QSASparseMetadata)
        if md.block_table is None:
            self._snapshot_decode(md, batch)
        if self._idx_slot[layer_id] == 0 or md.cmp_rows is None:
            # Rebuilt at the first QSA layer of every forward, not cached on the metadata: a
            # capture batch runs its warmup and its capture through ONE metadata object, and a
            # cached plan would bake the warmup's addresses into the graph.
            self._plan_index_writes(md, batch)

    def qsa_prepare(self, attn, index, layer_id: int, batch: Batch) -> tuple[torch.Tensor, torch.Tensor]:
        """Norm+rope q/k and the index rows, store K/V, refresh the index cache; return q ``[T, num_q, head_dim]`` and the raw gate ``[T, num_q * head_dim]``."""
        from freetoken.kernel.triton.qsa import qsa_prepare, qsa_store_rows

        md = batch.attn_metadata
        assert isinstance(md, QSASparseMetadata)
        slot = self._idx_slot[layer_id]
        rows = attn.qkv.shape[0]
        md.q_index = self._scratch(
            "q_index", rows, self.index_heads, self.index_head_dim, dtype=self.index_dtype
        )
        # NOTE: in one kernel a ring write can hit a row a straddling group still has to read once a request has more rows than this
        store_ring = md.max_extend_len <= self.ring_capacity - self.ratio + 1
        ring = self.kvcache.pending_ring(slot)
        q, gate = qsa_prepare(
            attn.qkv,
            attn.num_q_heads,
            attn.num_kv_heads,
            attn.q_norm_weight,
            attn.k_norm_weight,
            attn.eps,
            index.q,
            index.k,
            index.q_norm_weight,
            index.k_norm_weight,
            index.eps,
            md.positions,
            self._index_rope_cache(),
            md.q_rope_cache,
            md.k_rope_cache,
            batch.out_loc,
            md.token_to_req,
            md.cu_seqlens,
            md.ring_slots,
            md.cmp_rows,
            md.ring_rows,
            ring,
            self.kvcache.cmp_k_cache(slot),
            md.q_index,
            self.ratio,
            store_ring,
            self.kv_format,
            *self.fused_kv_caches(layer_id),
        )
        if not store_ring:
            qsa_store_rows(ring, md.ring_rows, index.k)
        return q, gate

    def fused_kv_caches(self, layer_id: int) -> tuple[torch.Tensor | None, ...]:
        """Slot-flat K/V caches and their scales (None without scales) for the prepare kernel."""
        k_cache, v_cache = self.kvcache.k_cache(layer_id), self.kvcache.v_cache(layer_id)
        flat = (-1, *k_cache.shape[2:])
        return k_cache.view(flat), v_cache.view(flat), self.kvcache.k_scale(layer_id), self.kvcache.v_scale(layer_id)

    def qsa_select(self, layer_id: int, batch: Batch) -> torch.Tensor:
        """Return each row's selected token indices from the index cache ``qsa_prepare`` just refreshed."""
        md = batch.attn_metadata
        assert isinstance(md, QSASparseMetadata) and md.q_index is not None
        return self._select(md.q_index, md, self._idx_slot[layer_id])

    def qsa_attend(
        self,
        q: torch.Tensor,
        indices: torch.Tensor,
        layer_id: int,
        batch: Batch,
    ) -> torch.Tensor:
        """Attend each row over its selected tokens; ``qsa_prepare`` stored this forward's K/V."""
        from freetoken.kernel.triton.qsa import qsa_sparse_paged_attention

        md = batch.attn_metadata
        return qsa_sparse_paged_attention(
            q,
            self.kvcache.k_cache(layer_id),
            self.kvcache.v_cache(layer_id),
            indices,
            md.block_table,
            md.token_to_req,
            torch.empty_like(q),
            kv_format=self.kvcache.kv_format,
            k_scale=self.kvcache.k_scale(layer_id),
            v_scale=self.kvcache.v_scale(layer_id),
            positions=batch.positions if batch.positions is not None else None,
        )

    def _plan_index_writes(self, md: QSASparseMetadata, batch: Batch) -> None:
        """Per-token slab row and ring row for this forward; the other QSA layers reuse it
        (it is layer-invariant). Pure device arithmetic: no host sync, graph-capturable."""
        from freetoken.kernel.triton.qsa import qsa_plan_index_writes

        md.positions = batch.positions
        mrope = self._section_table is not None
        md.cmp_rows, md.ring_rows, q_rope, k_rope = qsa_plan_index_writes(
            batch.out_loc,
            batch.positions,
            md.token_to_req,
            md.ring_slots,
            md.cu_seqlens,
            self.ratio,
            self.ring_capacity,
            self.kvcache.cmp_scratch_base,
            rope_positions=batch.get_attn_positions() if mrope else None,
            slot_positions=self.kvcache.rope_positions if mrope else None,
            cos_sin=self._index_rope_cache() if mrope else None,
            section_table=self._section_table,
        )
        if mrope:
            md.q_rope_cache, md.k_rope_cache = q_rope, k_rope

    def _select(self, q_index: torch.Tensor, md: QSASparseMetadata, slot: int) -> torch.Tensor:
        """Score complete visible blocks, take the top-k, expand them to token indices."""
        from freetoken.kernel.triton.qsa import expand_qsa_block_indices, qsa_mqa_paged

        rows = q_index.shape[0]
        positions = md.positions
        cmp_pages = self._cmp_pages(slot)
        columns = md.block_table.shape[1] * self.cmp_page_size
        indices = self._scratch("indices", rows, self.select_width, dtype=torch.int32)
        group = md.rows_per_req
        select = self._block_topk_kernel
        rows_per_chunk = max(group, _LOGITS_WORKSPACE_BYTES // max(columns * 4, 1) // group * group)
        use_tiles = False
        if md.tile_starts is not None and md.tile_counts is not None and md.tile_starts_cpu is not None and md.tile_counts_cpu is not None:
            if rows_per_chunk >= md.tile_size:
                use_tiles = True
                if md.tile_ranges is None or md.tile_ranges[0] != rows_per_chunk:
                    ts_list = md.tile_starts_cpu.tolist()
                    tc_list = md.tile_counts_cpu.tolist()
                    ranges: list[tuple[int, int, int, int]] = []
                    t0 = 0
                    while t0 < len(ts_list):
                        start_row = ts_list[t0]
                        end_row = start_row + tc_list[t0]
                        t1 = t0 + 1
                        while t1 < len(ts_list) and (ts_list[t1] + tc_list[t1] - start_row) <= rows_per_chunk:
                            end_row = ts_list[t1] + tc_list[t1]
                            t1 += 1
                        ranges.append((start_row, end_row, t0, t1))
                        t0 = t1
                    md.tile_ranges = (rows_per_chunk, ranges)
                chunk_plan = md.tile_ranges[1]
        if not use_tiles:
            chunk_plan = [
                (start, min(start + rows_per_chunk, rows), 0, 0)
                for start in range(0, rows, rows_per_chunk)
            ]
        for start, end, t0, t1 in chunk_plan:
            chunk = slice(start, end)
            logits = self._scratch("logits", end - start, columns, dtype=torch.float32)
            visible = self._scratch("visible", end - start, dtype=torch.int32)
            qsa_mqa_paged(
                q_index[chunk],
                cmp_pages,
                md.block_table,
                md.token_to_req[chunk],
                positions[chunk],
                md.seq_lens,
                self.ratio,
                logits,
                visible,
                rows_per_request=group,
                min_scored=self.block_topk if select is not None else 0,
                tile_starts=md.tile_starts[t0:t1] if use_tiles else None,
                tile_counts=md.tile_counts[t0:t1] if use_tiles else None,
                row_offset=start if use_tiles else 0,
                row_tile_size=md.tile_size if use_tiles else 1,
            )
            if select is not None:
                select(
                    logits,
                    md.block_table,
                    md.token_to_req[chunk],
                    positions[chunk],
                    md.seq_lens,
                    cmp_pages.shape[0],
                    self.cmp_page_size,
                    self.ratio,
                    self.token_topk,
                    indices[chunk],
                    self.select_scratch_rows(end - start, columns, rows_per_chunk),
                )
            else:
                blocks = self._scratch("blocks", end - start, self.block_topk, dtype=torch.int32)
                self._top_blocks(logits, visible, blocks)
                expand_qsa_block_indices(
                    blocks,
                    positions[chunk],
                    md.seq_lens,
                    md.token_to_req[chunk],
                    self.ratio,
                    self.token_topk,
                    indices[chunk],
                )
        return indices

    def _top_blocks(
        self,
        logits: torch.Tensor,
        visible: torch.Tensor,
        blocks: torch.Tensor,
    ) -> None:
        """Top ``block_topk`` complete blocks per row with torch.topk, row-relative, -1 padded."""
        assert blocks.shape == (logits.shape[0], self.block_topk), (
            f"qsa block top-k output must be [rows, {self.block_topk}], got {tuple(blocks.shape)}"
        )
        # The score kernel only writes columns below visible_blocks; mask the rest so a
        # stale row cannot win a slot. Real block scores are relu sums, never -inf.
        columns = logits.shape[1]
        column = torch.arange(columns, dtype=torch.int32, device=logits.device)
        logits.masked_fill_(column.unsqueeze(0) >= visible.unsqueeze(1), -float("inf"))
        width = min(self.block_topk, columns)
        values, chosen = torch.topk(logits, width, dim=-1)
        blocks[:, :width] = torch.where(values > -float("inf"), chosen.to(torch.int32), -1)
        if width < self.block_topk:
            blocks[:, width:] = -1

    def select_scratch_width(self, columns: int) -> int:
        """int32 columns per row the Triton selection wants as scratch, 0 when it wants none."""
        if self._block_topk_kernel is None:
            return 0
        from freetoken.kernel.triton.qsa import qsa_select_scratch_width

        return qsa_select_scratch_width(columns, self.block_topk)

    def select_scratch_rows(self, rows: int, columns: int, max_rows: int | None = None) -> torch.Tensor | None:
        """The selection's split scratch: the static decode buffer when it fits, else a kept buffer of ``max_rows`` rows.

        Both are zeroed once; the kernel leaves its counters at zero after every launch.
        """
        width = self.select_scratch_width(columns)
        if not width:
            return None
        for buffer in (self._graph.get("select_scratch"), self.eager_select_scratch):
            if buffer is not None and rows <= buffer.shape[0] and buffer.shape[1] == width:
                return buffer[:rows]
        self.eager_select_scratch = torch.zeros((max(rows, max_rows or 0), width), dtype=torch.int32, device=self.device)
        return self.eager_select_scratch[:rows]

    # ----- scratch ------------------------------------------------------------------------
    def _scratch(self, name: str, rows: int, *shape: int, dtype: torch.dtype) -> torch.Tensor:
        """A per-forward transient: the static decode buffer when it is wide enough (so a
        captured graph keeps one address), otherwise a fresh allocation."""
        buffer = self._graph.get(name)
        if buffer is not None and rows <= buffer.shape[0] and buffer.shape[1:] == shape:
            return buffer[:rows]
        return torch.empty((rows, *shape), dtype=dtype, device=self.device)

    # ----- CUDA graph (decode) --------------------------------------------------------------
    def init_capture_graph(self, max_seq_len: int, bs_list: List[int], rows_per_req: int = 1) -> None:
        self.capture_bs = sorted(bs_list)
        self._capture_rows_per_req = rows_per_req
        max_bs = max(bs_list)
        rows = max_bs * rows_per_req
        width = get_global_ctx().page_table.shape[1]
        pages = -(-width // self.page_size)
        columns = pages * self.cmp_page_size
        chunk = max(1, min(rows, _LOGITS_WORKSPACE_BYTES // max(columns * 4, 1)))
        select_scratch = self.select_scratch_width(columns)

        def empty(*shape: int, dtype: torch.dtype) -> torch.Tensor:
            return torch.empty(shape, dtype=dtype, device=self.device)

        self._graph = {
            "block_table": torch.zeros((max_bs, pages), dtype=torch.int32, device=self.device),
            "kvlen": torch.zeros(max_bs, dtype=torch.int32, device=self.device),
            "table_idx": torch.zeros(max_bs, dtype=torch.int32, device=self.device),
            "token_to_req": torch.arange(max_bs, dtype=torch.int32, device=self.device).repeat_interleave(rows_per_req),
            "cu_seqlens": torch.arange(max_bs + 1, dtype=torch.int32, device=self.device) * rows_per_req,
            "logits": empty(chunk, columns, dtype=torch.float32),
            "visible": empty(rows, dtype=torch.int32),
            "blocks": empty(rows, self.block_topk, dtype=torch.int32),
            "indices": empty(rows, self.select_width, dtype=torch.int32),
            "q_index": empty(rows, self.index_heads, self.index_head_dim, dtype=self.index_dtype),
        }
        if select_scratch:
            # zero once: the selection leaves its split counters at zero after every launch
            self._graph["select_scratch"] = torch.zeros((chunk, select_scratch), dtype=torch.int32, device=self.device)

    def prepare_for_capture(self, batch: Batch) -> None:
        self.prepare_metadata(batch)
        md = batch.attn_metadata
        assert isinstance(md, QSASparseMetadata)
        bs = batch.size
        dummy = torch.full(
            (bs,), batch.padded_reqs[0].table_idx, dtype=torch.int64, device=self.device
        )
        self._stage_decode(md, bs, dummy)

    def prepare_for_replay(self, batch: Batch) -> None:
        md = batch.attn_metadata
        assert isinstance(md, QSASparseMetadata)
        assert batch.active_table_idx is not None, "graph batch is missing its page-table rows"
        self._stage_decode(md, batch.padded_size, batch.active_table_idx.to(torch.int64))

    def reset_capture(self) -> None:
        super().reset_capture()
        self._graph = {}


__all__ = ["QSASparseAttnBackend", "QSASparseMetadata"]
