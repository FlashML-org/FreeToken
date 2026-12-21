"""Cache FTW expert rows in pinned RAM when the full banks won't fit.

``PoolState`` maps experts to host slots on the GPU. After admission, the
captured graph signals ``DiskService`` with a fixed-size list of disk misses.
The coordinator asks ``ExpertPool`` to read those rows, patches the copy plan,
then releases the GPU. From there the usual gather kernel copies the rows
from the pool into GPU slots.

The pool owns the pinned banks, host map and replacement policy. A separate
thread promotes frequently used rows off the critical path. The watchdog keeps
the GPU from waiting forever if a worker dies.
"""

from __future__ import annotations

import math
import os
import threading
import time
from collections import deque
from dataclasses import dataclass

import torch

from freetoken.utils import init_logger

logger = init_logger(__name__)


@dataclass
class PoolState:
    """Device-side pool bookkeeping, shaped once and never reallocated (CUDA-graph safe)."""

    host_slot: torch.Tensor  # int32 [num_layers * num_experts]; -1 = disk only
    disk_ids: torch.Tensor  # int32 [plan]: flat ids of this call's disk misses
    disk_pos: torch.Tensor  # int32 [plan]: their positions in the copy plan
    num_disk: torch.Tensor  # int64 [1]


def alloc_pool_state(num_layers: int, num_experts: int, plan_slots: int, device: torch.device) -> PoolState:
    return PoolState(
        host_slot=torch.full((num_layers * num_experts,), -1, dtype=torch.int32, device=device),
        disk_ids=torch.zeros((plan_slots,), dtype=torch.int32, device=device),
        disk_pos=torch.zeros((plan_slots,), dtype=torch.int32, device=device),
        num_disk=torch.zeros((1,), dtype=torch.int64, device=device),
    )


class ExpertPool:
    """A pinned host pool of ``rows`` expert rows per role and the map from expert to row.

    ``row_specs`` gives each role's ``(row_shape, dtype)`` exactly as the GPU slot cache stores
    it, so a pool row and a slot row are byte-identical and the fused gather needs no
    translation. Replacement is lrfu over pool rows with the GPU policy's form of key:
    last-touch step plus ``freq_weight`` x a decayed count fed from counter snapshots. The
    pool's step is the decode token (``advance`` once per token), while the GPU clock moves
    once per admission call, one per MoE layer, so the same ``freq_weight`` weighs frequency
    about ``num_layers`` times more here. That is deliberate: a hot expert the GPU holds never
    touches the pool, and it keeps its pool copy for ``freq_weight`` x count tokens instead of
    losing it to the next cold miss.
    Reads go through ``ExpertStore``; ``fetch`` blocks until the rows landed."""

    def __init__(
        self,
        extents,
        row_specs: dict[str, tuple[tuple[int, ...], torch.dtype]],
        *,
        rows: int,
        device: torch.device,
        freq_weight: int = 32,
        chunk_bytes: int = 4 << 20,
        plan_slots: int | None = None,
    ) -> None:
        from freetoken.kernel.expert_store import open_expert_store
        from freetoken.kernel.pinned import alloc_pinned_tensor
        from freetoken.moe.host_banks import HostBank

        self.extents = extents
        self.num_layers, self.num_experts = extents.num_layers, extents.num_experts
        self.total = self.num_layers * self.num_experts
        if not 1 <= rows <= self.total:
            raise ValueError(f"pool rows must be in [1, {self.total}], got {rows}")
        if set(row_specs) != set(extents.roles):
            raise ValueError(f"pool roles {sorted(row_specs)} do not match the checkpoint's {sorted(extents.roles)}")
        self.rows = rows
        self.device = device
        self.freq_weight = freq_weight
        # born pinned and page aligned: direct reads DMA into a row, the GPU gathers from it
        self.banks: dict[str, HostBank] = {
            role: HostBank((rows, *shape), dtype, backing="cuda") for role, (shape, dtype) in row_specs.items()
        }
        self.row_bytes = {role: math.prod(shape) * torch.empty((), dtype=dtype).element_size() for role, (shape, dtype) in row_specs.items()}
        for role, nbytes in self.row_bytes.items():
            if nbytes != extents.extent(role, 0).row_bytes:
                raise ValueError(f"role {role!r}: kernel row is {nbytes} bytes, the checkpoint row {extents.extent(role, 0).row_bytes}")
        self.bytes_per_row = sum(self.row_bytes.values())
        plan = plan_slots or max(self.num_experts, 1)
        self.state = alloc_pool_state(self.num_layers, self.num_experts, plan, device)
        # the coordinator's copy of host_slot; the graph copies it to the device after each wait
        self.mirror = alloc_pinned_tensor(self.total, dtype=torch.int32) if device.type == "cuda" else torch.empty(self.total, dtype=torch.int32)
        self.mirror.fill_(-1)
        self.owner = torch.full((rows,), -1, dtype=torch.int64)  # flat id per pool row
        self.usage = torch.zeros((rows,), dtype=torch.int64)  # decode step of the last touch
        self.freq = torch.zeros((self.total,), dtype=torch.int32)
        self.step = 0  # decode steps served
        self.store = open_expert_store(extents, chunk_bytes=chunk_bytes)
        self.disk_rows = 0  # demand misses served from disk on a decode step's critical path
        self.staged_rows = 0  # rows staged for prefill layers
        self.disk_bytes = 0  # every byte read after the initial fill
        self.promotions = 0  # rows landed in the background and mapped since
        self._lock = threading.Lock()
        # rows a prefill plan references, per double-buffer slot, until the gather that reads
        # them has run (its event); a decode step's rings served meanwhile must not reuse them
        self._prefill_rows: dict[int, list[int]] = {}
        self._prefill_events: dict[int, object] = {}
        # promotion in flight: rows unmapped and waiting for bytes, experts queued so a second
        # plan skips them, pairs for the promoter to read, pairs read and waiting to be mapped
        self._pending: set[int] = set()
        self._queued: set[int] = set()
        self._to_land: deque[tuple[int, int]] = deque()
        self._landed: deque[tuple[int, int]] = deque()

    # ---------------------------------------------------------------- addressing

    def row_addr(self, role: str, row: int) -> int:
        return self.banks[role].addr + row * self.row_bytes[role]

    def _requests(self, pairs) -> list:
        """``(role, layer, expert, dst)`` items for every role of every ``(flat_id, row)`` pair."""
        items = []
        for flat_id, row in pairs:
            layer, expert = divmod(int(flat_id), self.num_experts)
            for role in self.extents.roles:
                items.append((role, layer, expert, self.row_addr(role, row)))
        return items

    def _land(self, pairs, store=None) -> int:
        """Read every role of the given (flat id, row) pairs; blocks until all landed. The
        caller accounts the rows: a demand read is critical path, a promotion is not."""
        from freetoken.kernel.expert_store import stage_rows

        store = store or self.store
        n = stage_rows(store, self.extents, self._requests(pairs))
        store.flush(0)
        return n

    def _assign(self, flat_id: int, row: int) -> None:
        old = int(self.owner[row])
        if old >= 0:
            self.mirror[old] = -1
        self.owner[row] = flat_id
        self.mirror[flat_id] = row
        self.usage[row] = self.step

    # ---------------------------------------------------------------- filling

    def fill_initial(self) -> None:
        """Round-robin across layers, lowest expert ids first, so every layer has coverage
        before the counters exist; the promotion queue reshapes the pool from there."""
        pairs = []
        per_layer = [0] * self.num_layers
        for row in range(self.rows):
            layer = row % self.num_layers
            expert = per_layer[layer]
            per_layer[layer] += 1
            pairs.append((layer * self.num_experts + expert, row))
        self._land(pairs)
        for flat_id, row in pairs:
            self._assign(flat_id, row)
        self.sync_device()
        logger.info(
            f"expert pool: {self.rows} rows ({self.rows * self.bytes_per_row / 2**30:.2f} GiB pinned) "
            f"filled round-robin over {self.num_layers} layers via {self.store.io_backend()}"
        )

    def sync_device(self) -> None:
        self.state.host_slot.copy_(self.mirror.to(self.state.host_slot.device), non_blocking=False)

    def resize_plan(self, plan_slots: int) -> None:
        """Reshape the report tensors to the cache's plan width (attach, rebuild); the map
        is refilled from the mirror, which is the source of truth."""
        if self.state.disk_ids.numel() == plan_slots:
            return
        self.state = alloc_pool_state(self.num_layers, self.num_experts, plan_slots, self.device)
        self.sync_device()

    # ---------------------------------------------------------------- serving misses

    def victims(self, n: int, protect: set[int]) -> list[int]:
        """``n`` pool rows to overwrite, coldest first: empty rows, then the lowest lrfu key.
        Rows in ``protect`` (the running step still reads them) and rows mid-promotion are
        never chosen. One vectorised pass: this runs on the decode critical path."""
        if n == 0:
            return []
        key = self.usage + self.freq_weight * self.freq[self.owner.clamp(min=0)].to(torch.int64)
        key = torch.where(self.owner < 0, torch.full_like(key, -1), key)
        blocked = list(protect | self._pending | self._prefill_blocked())
        if blocked:
            key[blocked] = torch.iinfo(torch.int64).max
        if n > self.rows:
            raise RuntimeError(f"expert pool: cannot free {n} rows of {self.rows}")
        vals, idx = torch.topk(key, n, largest=False)
        if int(vals[-1]) == torch.iinfo(torch.int64).max:
            raise RuntimeError(f"expert pool: cannot free {n} rows with {len(blocked)} blocked of {self.rows}")
        return idx.tolist()

    def fetch(self, flat_ids: list[int], protect: set[int]) -> list[int]:
        """Land the disk-only experts ``flat_ids`` into pool rows (victims chosen here) and
        return the row of each, in order. Duplicates share a row. Blocks on the reads, with
        the lock released: the victims are unmapped and reserved first, so no other pick and
        no prefill plan can hand them out while the bytes land, and a hung read cannot hold
        the lock against the engine thread."""
        if not flat_ids:
            return []
        ids = torch.tensor(flat_ids, dtype=torch.int64)
        with self._lock:
            self.freq.index_add_(0, ids, torch.ones(ids.numel(), dtype=torch.int32))
            todo: list[int] = []
            for fid, row in zip(flat_ids, self.mirror[ids].tolist()):
                if row < 0 and fid not in todo:
                    todo.append(fid)
            rows = self.victims(len(todo), protect) if todo else []
            pairs = list(zip(todo, rows))
            for _fid, row in pairs:
                old = int(self.owner[row])
                if old >= 0:
                    self.mirror[old] = -1
                    self.owner[row] = -1
                self._pending.add(row)
        if pairs:
            try:
                self._land(pairs)
            except BaseException:
                with self._lock:
                    for _fid, row in pairs:
                        self._pending.discard(row)  # empty rows, free for the next pick
                raise
            with self._lock:
                self.disk_rows += len(pairs)
                self.disk_bytes += len(pairs) * self.bytes_per_row
                for fid, row in pairs:
                    self._pending.discard(row)
                    self._assign(fid, row)
        with self._lock:
            return self.mirror[ids].tolist()

    def advance(self) -> None:
        """A new decode step: the coordinator calls this at the first layer's ring."""
        with self._lock:
            self.step += 1

    def reset_stats(self) -> None:
        """Zero the tier's counters with the cache's, so a reported rate never mixes two windows."""
        with self._lock:
            self.disk_rows = self.staged_rows = self.disk_bytes = self.promotions = 0

    def protect_prefill(self, buffer: int, rows: list[int]) -> None:
        """A prefill plan for double-buffer slot ``buffer`` reads these rows; keep them until
        ``prefill_gathered`` hands over the event recorded after its gather."""
        with self._lock:
            self._prefill_rows[buffer] = rows
            self._prefill_events[buffer] = None

    def plan_prefill(self, layer: int, buffer: int) -> tuple[list[int], list[int], list[int]]:
        """``(pooled_experts, pool_rows, disk_experts)`` for one layer, read and protected
        under one lock hold, so no victim pick can run between reading a row and blocking it."""
        E = self.num_experts
        base = layer * E
        with self._lock:
            rows = self.mirror[base:base + E].tolist()
            pooled = [e for e in range(E) if rows[e] >= 0]
            pool_rows = [rows[e] for e in pooled]
            self._prefill_rows[buffer] = pool_rows
            self._prefill_events[buffer] = None
        return pooled, pool_rows, [e for e in range(E) if rows[e] < 0]

    def prefill_gathered(self, buffer: int, event) -> None:
        with self._lock:
            self._prefill_events[buffer] = event

    def _prefill_blocked(self) -> set[int]:
        # caller holds the lock; a plan whose gather event completed is dropped here, lazily,
        # so nothing runs on the prefill stream to unblock rows
        rows: set[int] = set()
        for b in list(self._prefill_rows):
            ev = self._prefill_events.get(b)
            if ev is not None and ev.query():
                del self._prefill_rows[b]
                del self._prefill_events[b]
                continue
            rows.update(self._prefill_rows[b])
        return rows

    def touch(self, rows) -> None:
        """Bump the last-touch step of pool rows a step consumed (its RAM hits)."""
        with self._lock:
            idx = torch.tensor([r for r in rows if r >= 0], dtype=torch.int64)
            if idx.numel() == 0:
                return
            self.usage[idx] = self.step
            fids = self.owner[idx]
            fids = fids[fids >= 0]
            self.freq.index_add_(0, fids, torch.ones(fids.numel(), dtype=torch.int32))

    # ---------------------------------------------------------------- promotion
    #
    # Three steps, so no consumer ever reads a row whose bytes are moving. The coordinator
    # owns the map and changes it only at a ring, before releasing that layer's wait: the
    # device receives the change with that ring's map copy, so no later admission can pick
    # an unmapped row, and the ringing layer's own plan is protected. In between, the
    # promoter overwrites the unmapped rows off the critical path.

    def ingest_counts(self, counts: torch.Tensor) -> None:
        """Replace the pool's per-expert counts with the GPU policy's decayed snapshot."""
        with self._lock:
            self.freq.copy_(counts)

    def rank_candidates(self, counts: torch.Tensor, k: int) -> list[int]:
        """Up to ``k`` disk-only experts with a nonzero count, hottest first."""
        with self._lock:
            score = torch.where(self.mirror < 0, counts.to(torch.int64), torch.full((self.total,), -1, dtype=torch.int64))
            if self._queued:
                score[list(self._queued)] = -1
        vals, idx = torch.topk(score, min(k, self.total))
        return [fid for fid, v in zip(idx.tolist(), vals.tolist()) if v > 0]

    def plan_promotions(self, wanted: list[int], k: int, protect: set[int]) -> int:
        """Step one, at a ring: for up to ``k`` of ``wanted`` (hottest first) unmap the
        coldest row whose lrfu key the candidate beats by at least one count, and queue the
        pair for the promoter. Stops at the first candidate that loses."""
        with self._lock:
            cands = [f for f in wanted if int(self.mirror[f]) < 0 and f not in self._queued][:k]
            if not cands:
                return 0
            try:
                rows = self.victims(len(cands), protect)
            except RuntimeError:
                return 0
            planned = 0
            for fid, row in zip(cands, rows):
                old = int(self.owner[row])
                if old >= 0:
                    keep = int(self.usage[row]) + self.freq_weight * (int(self.freq[old]) + 1)
                    if keep >= self.step + self.freq_weight * int(self.freq[fid]):
                        break
                    self.mirror[old] = -1
                    self.owner[row] = -1
                self._pending.add(row)
                self._queued.add(fid)
                self._to_land.append((fid, row))
                planned += 1
            return planned

    def land_pending(self, store=None) -> int:
        """Step two, on the promoter: read every queued pair's bytes into its unmapped row."""
        with self._lock:
            batch = list(self._to_land)
            self._to_land.clear()
        if not batch:
            return 0
        try:
            self._land(batch, store)
        except BaseException:
            with self._lock:  # the rows are unmapped already: leave them as empty victims
                for fid, row in batch:
                    self._pending.discard(row)
                    self._queued.discard(fid)
            raise
        with self._lock:
            self.disk_bytes += len(batch) * self.bytes_per_row
            self._landed.extend(batch)
        return len(batch)

    def map_landed(self) -> int:
        """Step three, at a ring: map the landed pairs. A pair whose expert a demand read
        landed meanwhile is dropped; its row stays empty for the next victim pick."""
        with self._lock:
            n = 0
            while self._landed:
                fid, row = self._landed.popleft()
                self._pending.discard(row)
                self._queued.discard(fid)
                if int(self.mirror[fid]) < 0:
                    self._assign(fid, row)
                    n += 1
            self.promotions += n
            return n


@dataclass
class _LayerReport:
    """Pinned per-layer mailbox: the kernel's report copied down, the plan patched back up."""

    num_copy: torch.Tensor  # int64 [1]
    num_disk: torch.Tensor  # int64 [1]
    disk_ids: torch.Tensor  # int32 [plan]
    disk_pos: torch.Tensor  # int32 [plan]
    src: torch.Tensor  # int32 [plan]: src_indices, patched in place by the coordinator


_PREFETCH_ENV = "FREETOKEN_DISK_PREFETCH"


class DiskService:
    """Per-layer doorbell between a decode graph and the coordinator thread.

    ``ring(layer)`` enqueues, on the current stream, the report's device-to-host copies, a
    memop writing ``ready[layer] = 1``, a memop waiting for ``done[layer] >= 1`` (then
    resetting it), and the host-to-device copies of the patched plan and the pool map. All
    fixed shape, so the same sequence captures into a graph and replays. The coordinator
    thread spins on ``ready`` in layer order, serves disk misses through the pool, patches
    ``src``, applies the promotions the pool has planned or landed, and releases ``done``.
    The promoter thread turns ``tick``'s counter snapshots into a ranked list of disk-only
    experts and reads the ones the coordinator unmapped rows for (``FREETOKEN_DISK_PREFETCH=0``
    turns it off). Rings are served in whatever order they arrive, so a forward that raised
    between rings leaves nothing stuck. If the coordinator dies or a ring takes longer than
    ``hang_timeout`` to serve, a degraded loop keeps answering rings with a plan that cannot
    fault (row 0 in place of a missing row), so no wait hangs, and ``failed`` carries the error
    to the engine through ``check``."""

    def __init__(self, pool: ExpertPool, cache, num_layers: int, plan_slots: int, *,
                 promote: bool | None = None, promote_per_step: int = 8, snapshot_every: int = 8,
                 hang_timeout: float = 60.0) -> None:
        from freetoken.kernel.expert_store import open_expert_store
        from freetoken.kernel.pinned import alloc_pinned_tensor

        self.pool, self.cache, self.num_layers = pool, cache, num_layers
        self.ready = alloc_pinned_tensor(num_layers, dtype=torch.int64)
        self.done = alloc_pinned_tensor(num_layers, dtype=torch.int64)
        self.ready.zero_()
        self.done.zero_()
        self.reports = [
            _LayerReport(
                alloc_pinned_tensor(1, dtype=torch.int64), alloc_pinned_tensor(1, dtype=torch.int64),
                alloc_pinned_tensor(plan_slots, dtype=torch.int32), alloc_pinned_tensor(plan_slots, dtype=torch.int32),
                alloc_pinned_tensor(plan_slots, dtype=torch.int32),
            )
            for _ in range(num_layers)
        ]
        for r in self.reports:
            r.num_copy.zero_(); r.num_disk.zero_(); r.disk_ids.zero_(); r.disk_pos.zero_(); r.src.zero_()
        self.failed: BaseException | None = None
        self.promoter_failed: BaseException | None = None
        self._fail_lock = threading.Lock()  # orders failure against the ring in service
        self._stop = False
        self.rings = 0
        self.served = 0
        self.hang_timeout = hang_timeout
        self._serving_since: float | None = None
        self._serving_layer: int | None = None  # the ring in service, answered by whoever fails it
        # promotion: the engine thread snapshots the policy's counts every snapshot_every
        # batches, the promoter ranks and reads, the coordinator unmaps and maps at rings; at
        # most promote_per_step rows per decode step keeps the reads a fraction of the NVMe
        self.promote = (os.environ.get(_PREFETCH_ENV, "1") != "0") if promote is None else promote
        self.promote_per_step, self.snapshot_every = promote_per_step, snapshot_every
        self.steps = 0
        self._budget = 0
        self._wanted: list[int] = []
        self._snap = alloc_pinned_tensor(pool.total, dtype=torch.int32)
        self._snap.zero_()
        self._snap_new = False
        self._snap_event = torch.cuda.Event()
        self._wake = threading.Event()
        self._store = open_expert_store(pool.extents) if self.promote else None  # its own ring: the coordinator owns pool.store
        self._thread = threading.Thread(target=self._run, name="expert-disk-coordinator", daemon=True)
        self._promoter = threading.Thread(target=self._promote_loop, name="expert-disk-promoter", daemon=True) if self.promote else None
        self._watchdog = threading.Thread(target=self._watch, name="expert-disk-watchdog", daemon=True)
        self._thread.start()
        self._watchdog.start()
        if self._promoter is not None:
            self._promoter.start()

    def tick(self) -> None:
        """Engine thread, once per batch: every ``snapshot_every`` batches copy the policy's
        decayed counts down for the promoter (4 bytes per expert, on the current stream, so the
        scheduler's overlap is not broken by a synchronous read)."""
        if not self.promote:
            return
        self.steps += 1
        if self.steps % self.snapshot_every == 0 and not self._snap_new:
            self._snap.copy_(self.cache.expert_freq, non_blocking=True)
            self._snap_event.record()
            self._snap_new = True
            self._wake.set()

    # ---------------------------------------------------------------- graph side

    def ring(self, layer_id: int) -> None:
        """Enqueue the doorbell for ``layer_id`` on the current stream (capturable)."""
        from freetoken.kernel import _row_store

        cache, state, rep = self.cache, self.pool.state, self.reports[layer_id]
        stream = torch.cuda.current_stream(cache.device)
        rep.num_copy.copy_(cache.num_indices, non_blocking=True)
        rep.num_disk.copy_(state.num_disk, non_blocking=True)
        rep.disk_ids.copy_(state.disk_ids, non_blocking=True)
        rep.disk_pos.copy_(state.disk_pos, non_blocking=True)
        rep.src.copy_(cache.src_indices, non_blocking=True)
        if _row_store.memop_write(stream.cuda_stream, self.ready.data_ptr() + 8 * layer_id, 1) != 0:
            raise RuntimeError("stream memops unavailable: the NVMe expert tier needs cuStreamWriteValue64")
        _row_store.memop_wait_reset(stream.cuda_stream, self.done.data_ptr() + 8 * layer_id)
        cache.src_indices.copy_(rep.src, non_blocking=True)
        state.host_slot.copy_(self.pool.mirror, non_blocking=True)

    # ---------------------------------------------------------------- host side

    def _serve(self, layer_id: int) -> None:
        rep = self.reports[layer_id]
        if layer_id == 0:
            self.pool.advance()
        n = int(rep.num_copy[0])
        nd = int(rep.num_disk[0])
        if nd:
            ids = rep.disk_ids[:nd].tolist()
            pos = rep.disk_pos[:nd].tolist()
            protect = {r for r in rep.src[:n].tolist() if r >= 0}
            rows = self.pool.fetch(ids, protect)
            if self.failed is not None:
                return  # the watchdog answered this ring meanwhile; the mailbox is not ours
            for p, r in zip(pos, rows):
                rep.src[p] = r
            self.served += nd
        used = [r for r in rep.src[:n].tolist() if r >= 0]
        self.pool.touch(used)
        if self.promote:
            if layer_id == 0:
                self._budget = self.promote_per_step
            self.pool.map_landed()
            if self._budget > 0 and self._wanted:
                k = self.pool.plan_promotions(self._wanted, min(2, self._budget), set(used))
                if k:
                    self._budget -= k
                    self._wake.set()
                else:
                    self._wanted = []  # nothing left worth a row until the next snapshot

    def _promote_loop(self) -> None:
        try:
            with torch.inference_mode():  # see _run
                while not self._stop:
                    self._wake.wait(timeout=0.005)
                    self._wake.clear()
                    if self._snap_new:
                        self._snap_event.synchronize()
                        counts = self._snap.clone()
                        self._snap_new = False
                        self.pool.ingest_counts(counts)
                        self._wanted = self.pool.rank_candidates(counts, 4 * self.promote_per_step)
                    self.pool.land_pending(self._store)
        except BaseException as exc:  # noqa: BLE001 - the output stays valid without promotion
            self.promoter_failed = exc
            self.promote = False
            logger.error(f"expert disk promoter died: {exc!r}; promotion stops, serving continues")

    def _run(self) -> None:
        from freetoken.kernel import _row_store

        # the engine allocates these tensors under inference mode; in-place writes from this
        # thread are only legal under it too
        with torch.inference_mode():
            try:
                while not self._stop:
                    # wait in C with the GIL released (a Python spin starves the engine thread):
                    # a hard spin for 1 ms, then spaced checks; 20 ms slices keep quiesce
                    # responsive. The wait claims the flag, so a ring is taken exactly once.
                    layer = _row_store.wait_any_flag(self.ready.data_ptr(), self.num_layers, 1000, 20000)
                    if layer < 0:
                        continue
                    with self._fail_lock:
                        if self.failed is not None:
                            self._answer_safely(layer)  # claimed after a takeover: answer, then leave
                            return
                        self._serving_layer, self._serving_since = layer, time.monotonic()
                    self._serve(layer)
                    with self._fail_lock:
                        taken = self.failed is not None  # the watchdog claimed this ring
                        self._serving_layer = self._serving_since = None
                    if taken:
                        return
                    self.rings += 1
                    _row_store.signal_flag(self.done.data_ptr() + 8 * layer)
            except BaseException as exc:  # noqa: BLE001 - check() raises it on the engine thread
                mine, stuck = self._fail(exc)
                if mine:
                    self._degraded_loop(stuck)

    def _fail(self, exc: BaseException) -> tuple[bool, int | None]:
        """Record the first failure and claim the ring in service, in one critical section
        against the coordinator's own epilogue. Returns (this call recorded it, the claimed
        layer or None): the claimant answers that ring, the coordinator will not."""
        with self._fail_lock:
            if self.failed is not None:
                return False, None
            self.failed = exc
            stuck, self._serving_layer, self._serving_since = self._serving_layer, None, None
        logger.error(f"expert disk coordinator failed: {exc!r}; answering rings with a safe plan until the engine raises")
        return True, stuck

    def _answer_safely(self, layer: int) -> None:
        from freetoken.kernel import _row_store

        rep = self.reports[layer]
        rep.src[rep.src < 0] = 0  # row 0 keeps the gather in bounds, with wrong bytes
        _row_store.signal_flag(self.done.data_ptr() + 8 * layer)

    def _degraded_loop(self, first: int | None) -> None:
        """After a failure keep the protocol (claim a ring, patch, release) with a plan that
        cannot fault, so the GPU finishes its step and check() raises on the engine thread.
        ``first`` is the ring claimed with the failure, already taken off its flag; a pre-set
        release would let a later ring's fresh -1 rows through to the gather."""
        from freetoken.kernel import _row_store

        with torch.inference_mode():
            if first is not None:
                self._answer_safely(first)
            while not self._stop:
                layer = _row_store.wait_any_flag(self.ready.data_ptr(), self.num_layers, 200, 5000)
                if layer >= 0:
                    self._answer_safely(layer)

    def _watch(self) -> None:
        """A ring stuck in a serve (a hung read) becomes a failure instead of a hung GPU."""
        while not self._stop:
            time.sleep(0.05)
            since = self._serving_since
            if since is not None and time.monotonic() - since > self.hang_timeout:
                exc = TimeoutError(f"a doorbell ring took longer than {self.hang_timeout:.0f} s to serve")
                mine, stuck = self._fail(exc)
                if mine:
                    self._degraded_loop(stuck)  # the stuck coordinator is abandoned
                return

    def check(self) -> None:
        """Raise the coordinator's failure on the engine thread, on every call: the degraded
        loop answers later rings with wrong bytes too. A dead promoter only stops promotion
        (logged at the time), the output stays valid."""
        if self.failed is not None:
            raise RuntimeError("expert disk coordinator failed; the last step's output is invalid") from self.failed

    def quiesce(self) -> None:
        """Stop the threads (rebuild, shutdown). Rings after this hang by design; planned
        promotions stay queued in the pool for the next service."""
        self._stop = True
        self._wake.set()
        self._thread.join(timeout=5)
        self._watchdog.join(timeout=5)
        if self._promoter is not None:
            self._promoter.join(timeout=5)


class PrefillStager:
    """Disk-to-host staging one layer ahead of the prefill double buffer.

    Two pinned staging banks per role, each a full layer wide. ``submit(layer, buffer)`` hands
    the layer's disk-only experts to a reader thread, which lands them at their expert
    positions in ``staging[buffer]`` and release-stores ``ready[buffer]``; the copy stream
    waits on that flag with a memop (prefill is not captured, so this is a plain stream wait)
    before gathering the layer into the GPU buffer. Before overwriting a staging bank the
    reader waits on the event the cache records after the previous gather from it.
    ``plan(layer)`` splits the layer's experts into pool rows and staging rows for the two
    gathers. Staging rows never enter the pool: a long prompt touches every expert."""

    def __init__(self, pool: ExpertPool, device: torch.device) -> None:
        from freetoken.kernel.expert_store import open_expert_store
        from freetoken.kernel.pinned import alloc_pinned_tensor
        from freetoken.moe.host_banks import HostBank

        self.pool = pool
        self.device = device
        E = pool.num_experts
        self.staging: list[dict[str, HostBank]] = [
            {role: HostBank((E, *bank.tensor.shape[1:]), bank.tensor.dtype, backing="cuda") for role, bank in pool.banks.items()}
            for _ in range(2)
        ]
        self.store = open_expert_store(pool.extents)  # its own ring: the coordinator owns pool.store
        self.ready = alloc_pinned_tensor(2, dtype=torch.int64)
        self.ready.zero_()
        self.free_events: list[torch.cuda.Event | None] = [None, None]
        self._jobs: "list[tuple[int, int, list[int], object]]" = []
        self._cv = threading.Condition()
        self._stop = False
        self.failed: BaseException | None = None
        self._thread = threading.Thread(target=self._run, name="expert-prefill-stager", daemon=True)
        self._thread.start()

    def plan(self, layer: int, buffer: int) -> tuple[list[int], list[int], list[int]]:
        """``(pooled_experts, pool_rows, disk_experts)`` for one layer, read under the pool lock;
        the pool rows stay protected from eviction until the gather from ``buffer`` has run."""
        return self.pool.plan_prefill(layer, buffer)

    def submit(self, layer: int, buffer: int, disk_experts: list[int], wait_event=None) -> None:
        """Stage ``disk_experts`` into ``staging[buffer]`` once ``wait_event`` (the previous
        gather from that bank) has completed; captured here, before the caller records the
        next gather's event into the same slot."""
        if self.failed is not None or not self._thread.is_alive():
            raise RuntimeError("expert prefill stager is not running") from self.failed
        with self._cv:
            self._jobs.append((layer, buffer, disk_experts, wait_event))
            self._cv.notify()

    def _run(self) -> None:
        from freetoken.kernel import _row_store
        from freetoken.kernel.expert_store import stage_rows

        try:
            with torch.inference_mode():  # see DiskService._run
                while True:
                    with self._cv:
                        self._cv.wait_for(lambda: self._stop or self._jobs)
                        if self._stop:
                            return
                        layer, buffer, experts, ev = self._jobs.pop(0)
                    if ev is not None:
                        ev.synchronize()  # the previous gather from this staging bank has finished reading it
                    items = []
                    for e in experts:
                        for role in self.pool.extents.roles:
                            bank = self.staging[buffer][role]
                            items.append((role, layer, e, bank.addr + e * self.pool.row_bytes[role]))
                    stage_rows(self.store, self.pool.extents, items)
                    self.store.flush(0)
                    with self.pool._lock:
                        self.pool.staged_rows += len(experts)
                        self.pool.disk_bytes += len(experts) * self.pool.bytes_per_row
                    _row_store.signal_flag(self.ready.data_ptr() + 8 * buffer)
        except BaseException as exc:  # noqa: BLE001
            self.failed = exc
            logger.error(f"expert prefill stager died: {exc!r}")
            for b in range(2):
                _row_store.signal_flag(self.ready.data_ptr() + 8 * b)  # release a waiting stream; the engine checks failed

    def wait_addr(self, buffer: int) -> int:
        return self.ready.data_ptr() + 8 * buffer

    def check(self) -> None:
        if self.failed is not None:
            raise RuntimeError("expert prefill stager failed; this prefill's output is invalid") from self.failed

    def quiesce(self) -> None:
        with self._cv:
            self._stop = True
            self._cv.notify_all()
        self._thread.join(timeout=5)


def parse_host_pool(spec: str | None, total_bank_bytes: int) -> int | None:
    """``--moe-disk-pool`` to bytes: a number at or below 1.0 is a fraction of the expert set,
    otherwise bytes with an optional K/M/G/T suffix. None stays None (auto)."""
    if spec is None or spec == "":
        return None
    s = spec.strip().lower()
    mult = {"k": 1 << 10, "m": 1 << 20, "g": 1 << 30, "t": 1 << 40}
    if s[-1] in mult:
        return int(float(s[:-1]) * mult[s[-1]])
    v = float(s)
    if v <= 1.0:
        return int(v * total_bank_bytes)
    return int(v)


def host_pool_bytes(spec: str | None, *, total_bank_bytes: int, avail_bytes: int, staging_bytes: int,
                    pin_cap: int | None, headroom: float = 0.10) -> int:
    """Bytes the pinned pool may take: the request, else available RAM minus staging and
    ``headroom`` of it; both capped by the pin budget where the platform has one."""
    want = parse_host_pool(spec, total_bank_bytes)
    if want is None:
        want = int(avail_bytes * (1.0 - headroom)) - staging_bytes
    if pin_cap is not None:
        want = min(want, pin_cap - staging_bytes)
    return max(0, want)


def resolve_expert_source(source: str, total_bank_bytes: int, pool_bytes: int) -> bool:
    """True when experts are served from disk: forced by ``disk``, or ``auto`` with banks that
    do not fit the host budget. ``ram`` never."""
    if source == "disk":
        return True
    if source == "ram":
        return False
    return total_bank_bytes > pool_bytes


def mem_available_bytes() -> int:
    """MemAvailable from /proc/meminfo (the OOM-relevant figure); half of physical RAM elsewhere."""
    try:
        with open("/proc/meminfo") as f:
            for line in f:
                if line.startswith("MemAvailable:"):
                    return int(line.split()[1]) * 1024
    except OSError:
        pass
    return int(os.sysconf("SC_PHYS_PAGES") * os.sysconf("SC_PAGE_SIZE") * 0.5)


__all__ = ["PoolState", "alloc_pool_state", "ExpertPool", "DiskService", "PrefillStager",
           "parse_host_pool", "host_pool_bytes", "resolve_expert_source", "mem_available_bytes"]
