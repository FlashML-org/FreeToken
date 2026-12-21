from __future__ import annotations

import math
import os
from dataclasses import dataclass
from typing import TYPE_CHECKING, Iterator

import torch
from flashlib.kernels.slot_cache import N_STATS, Stat


def device_ptr_of(t: torch.Tensor) -> int:
    from freetoken.kernel.pinned import device_ptr

    return device_ptr(t)


def _canonical(name: str) -> str:
    from freetoken.moe.legacy_format import canonical_role

    return canonical_role(name)

# Fuse the per-bank expert copies into a single multi-bank launch (one per copy_missing
# instead of one per bank). Set FREETOKEN_FUSED_COPY=0 to force the legacy per-bank path
# (kept for A/B profiling). Falls back to per-bank automatically if a bank's row bytes or
# base address are not 16-byte aligned.
_FUSED_COPY = os.getenv("FREETOKEN_FUSED_COPY", "1").strip().lower() not in {"0", "false", "no", "off"}

# cudaMemcpyBatchAsync silently degrades to a SYNCHRONOUS copy when a batch mixes
# large entries with sub-~256KB entries on registered host memory (H100 + CUDA 13.0,
# empirically bisected: a single 5-22KB entry beside one large entry blocks the
# calling thread for the full transfer; >=253KB entries never do). A synchronous
# call still moves bytes at full PCIe rate but stalls the host, which un-hides the
# GEMM under the copy in transition-zone workloads (gpt-oss 2048tok: -22% e2e).
# Banks whose rows are smaller than this ship as ONE whole-layer entry (their
# whole layer is tiny) and are excluded from the hit gather, so every per-run
# entry the batch sees is >= this size.
_SMALL_BANK_FEAT_BYTES = 256 * 1024

from freetoken.kernel.fast_index_copy import default_blocks_per_bank
from freetoken.utils import init_logger

if TYPE_CHECKING:
    from freetoken.moe.offload_kernels import HybridRoutes

logger = init_logger(__name__)

# quant_format -> bank names, in registration order: the single place a format's bank
# layout is declared. The cache machinery (copy_missing, the prefill double buffers,
# bank_views) iterates banks in this order, the layers' kernel dispatch unpacks views
# in this order, and set_bank_sources validates against it.
_BANK_SCHEMAS: dict[str, tuple[str, ...]] = {
    # dense bf16 expert weights
    "bf16": ("gate_up", "down"),
    # DeepSeek-V3-style 128x128 block-fp8 experts (Qwen3.5-FP8): fp8-e4m3 weights +
    # bf16 per-block weight_scale_inv. gate_up [L*E, 2I, H] fp8 + gate_up_scale
    # [L*E, 2I//128, H//128] bf16; down [L*E, H, I] fp8 + down_scale [L*E, H//128, I//128].
    # Half the host/cache footprint of bf16; the grouped GEMM (kernel/triton/fp8_blockscale_moe)
    # reads the routed fp8 rows directly and dequantizes in the K-loop (no bf16 materialization).
    "fp8_block": ("gate_up", "gate_up_scale", "down", "down_scale"),
    # GGUF experts in their own ggml type per layer: gate_up [L*E, 2I, row_bytes] (gate rows, then up rows), down [L*E, H, row_bytes]; a whole-layer float layer loads and runs bf16
    "gguf": ("gate_up", "down"),
    # GGUF experts whose NVFP4 tensors carry per-expert scales: global [L*E, 4] fp32 (gate, up, down, 1) weight_scale_2
    "gguf_scaled": ("gate_up", "down", "global"),
    # gpt-oss GGUF files: the same layouts plus the per-expert bias rows gate_up_bias [L*E, 2I]
    # and down_bias [L*E, H] bf16, which follow each expert through the slot cache like its weights
    "gguf_bias": ("gate_up", "down", "gate_up_bias", "down_bias"),
    "gguf_scaled_bias": ("gate_up", "down", "global", "gate_up_bias", "down_bias"),
    # native ModelOpt rows for the Triton inline-dequant kernels: packed e2m1 codes +
    # fp8-e4m3 per-16 block scales + per-output-row fp32 globals (w1/w3 carry distinct
    # globals, and folding them into the e4m3 block scales would underflow)
    "nvfp4": (
        "gate_up_packed",
        "gate_up_scale",
        "gate_up_global",
        "down_packed",
        "down_scale",
        "down_global",
    ),
    # pre-tiled layouts for the borrowed kernels; the globals are folded into the
    # block scales at repack time and collapse to [L*E] GPU-resident alpha vectors
    # (set_alphas), so they are not banks
    "nvfp4_marlin": ("gate_up_packed", "gate_up_scale", "down_packed", "down_scale"),
    "nvfp4_b12x": ("gate_up_packed", "gate_up_scale", "down_packed", "down_scale"),
    # gpt-oss mxfp4, transposed split-K layout (N innermost): per-expert blocks_t
    # [K//2, N] (uint8), scales_t [K//32, N] (uint8 e8m0), bias [N]. No folded alphas
    # (scales are a bank); split-K GEMV decode + transposed _t grouped prefill.
    "mxfp4_triton": (
        "gate_up_blocks",
        "gate_up_scales",
        "gate_up_bias",
        "down_blocks",
        "down_scales",
        "down_bias",
    ),
    # DeepSeek-V4 FP4: packed e2m1 codes + e8m0 per-32 block scales, no global scale
    # (4 banks). Read by DeepSeek-V4's own DS-FP4 grouped GEMV kernels via pool_bank_views().
    "ds_fp4": ("gate_up_packed", "gate_up_scale", "down_packed", "down_scale"),
    # OCP MXFP8: fp8-e4m3 weights gate_up [L*E, 2I, H] and down [L*E, H, I], e8m0 codes per 32 inputs of a row
    "mxfp8": ("gate_up", "gate_up_scale", "down", "down_scale"),
}

def fp8_block_scale_pad(rows: int, cols: int) -> int:
    """Trailing scale-bank dim padded so per-expert row bytes are 16B-aligned (fused copy)."""
    while (rows * cols * 2) % 16:
        cols += 1
    return cols


# bytes per (expert, layer) as f(hidden, moe_intermediate), from the bank shapes above; keep in sync with _BANK_SCHEMAS
# keyed by the config-time format tag (expert_quant / moe_weight_format), not quant_format: "mxfp4" sizes the mxfp4_triton banks, "nvfp4" also covers its repacked variants
_BANK_BYTES_PER_EXPERT = {
    "bf16": lambda H, I: 3 * I * H * 2,
    "fp8_block": lambda H, I: 3 * I * H + (
        (2 * I // 128) * fp8_block_scale_pad(2 * I // 128, H // 128)
        + (H // 128) * fp8_block_scale_pad(H // 128, I // 128)
    ) * 2,
    "nvfp4": lambda H, I: 2 * I * (H // 2 + H // 16 + 4) + H * (I // 2 + I // 16 + 4),
    "mxfp4": lambda H, I: 2 * I * (H // 2 + H // 32 + 2) + H * (I // 2 + I // 32 + 2),
    "ds_fp4": lambda H, I: 2 * I * (H // 2 + H // 32) + H * (I // 2 + I // 32),
    "mxfp8": lambda H, I: 2 * I * (H + H // 32) + H * (I + I // 32),
}

# vLLM's marlin grouped-GEMM hands the full [cache_size] slot cache as its expert
# dimension; moe_align_block_size requires round_up(experts, 32) < 1024, i.e. <= 992.
MARLIN_MAX_CACHE_SIZE = 992

# The lrfu admission kernel scans the whole cache in registers (flashlib's sequential
# strategy); flashlib switches lru to a streaming scan past this size, lrfu has no such path.
LRFU_MAX_CACHE_SIZE = 32768


def placeholder_bank(num_experts: int) -> torch.Tensor:
    """The source of a bank whose role a layer's expert kernel does not read (experts of several formats): zero bytes per row."""
    return torch.empty((num_experts, 0), dtype=torch.uint8)


def bank_layouts(sources: dict[str, list[torch.Tensor]], layer_tags: list | None = None) -> list[tuple]:
    """Each layer's layout key: its quant tag and every bank's (dtype, row shape). A slot pool holds layers of one key."""
    num_layers = len(next(iter(sources.values())))
    tags = layer_tags if layer_tags is not None else [None] * num_layers
    assert len(tags) == num_layers, (len(tags), num_layers)
    return [(tags[l], tuple((t[l].dtype, tuple(t[l].shape[1:])) for t in sources.values())) for l in range(num_layers)]


@dataclass
class OffloadMoeCache:
    num_layers: int
    num_experts: int
    cache_size: int
    device: torch.device
    cache_policy: str = "lru"
    # lrfu only: calls per layer between halvings of expert_freq (bounds counters < 2^15)
    age_period: int = 128
    # lrfu only: recency steps one decayed activation count is worth in the victim key
    freq_weight: int = 32
    prefill_overlap: bool = False
    # Prefill hit/miss split: experts already resident in the slot cache (slots
    # >= 2 * num_experts) are gathered device-side into the double buffer instead
    # of re-crossing PCIe; only the misses are H2D'd (one CUDA/HIP batch memcpy of
    # coalesced runs). Requires prefill_overlap, cache_size > 2 * num_experts and
    # the fused copy plan; silently falls back to the full-layer copy otherwise.
    prefill_hit_d2d: bool = False
    # "bf16" (default, dense expert weights) or one of the NVFP4 bank layouts:
    # "nvfp4" (native ModelOpt rows, FreeToken Triton kernels), "nvfp4_marlin"
    # (Marlin-tiled, vLLM W4A16 GEMM, sm_80-99) or "nvfp4_b12x" (flashinfer SM12x
    # W4A16); or "mxfp4_triton" (gpt-oss transposed split-K GEMV decode + _t grouped
    # prefill). The format names its bank layout (_BANK_SCHEMAS) and which kernels
    # may read the banks; the cache machinery itself is layout-agnostic.
    quant_format: str = "bf16"
    # Decode mode + bank layout; per-layer CPU routing is cpu_layer_ids. "gpu":
    # GPU-tiled banks, all decode on GPU (stream misses over PCIe into the slot
    # cache, GEMM on GPU). "cpu": native (CPU-readable) banks + a CPU executor;
    # decode computes experts on the CPU (the slot cache only backs the prefill
    # double buffer). "hybrid": native banks + a CPU executor + a full slot cache;
    # each layer fetches a capped subset of its misses over PCIe (``hybrid_max_fetch``
    # / ``hybrid_fetch_fraction`` below; the GPU computes those plus the hits) and the
    # CPU absorbs the overflow misses, then the partials merge. The CPU executor is
    # attached (set_cpu_executor) for cpu/hybrid, set whenever >=1 layer decodes on the CPU.
    decode_target: str = "gpu"
    # hybrid only: max experts fetched over PCIe per (layer, decode step); the rest
    # of that step's misses are computed on the CPU. 0 -> never fetch (CPU does every
    # miss, the GPU cache stays cold); large -> behaves like pure offload.
    hybrid_max_fetch: int = 1
    # hybrid only, one per MoE layer: when > 0, replaces the fixed cap with a per-step fraction -- fetch
    # ~fraction * misses experts over PCIe (rounded to whichever integer balances the
    # overlap best), the CPU computes the rest. The engine sets it to the benched
    # pcie_bw / cpu_bw ratio so the PCIe fetch and the CPU overflow GEMV take equal
    # time (perfect overlap): fetched : cpu = pcie : cpu - pcie.
    hybrid_fetch_fraction: list[float] | None = None
    # bank layout from the expert kernel (a BankSpec per role); when given it replaces the _BANK_SCHEMAS lookup and the slot cap comes from max_slots
    layout: dict | None = None
    max_slots: int | None = None
    # Per-layer kernel layouts for experts of several formats (replaces ``layout``). The banks are the union of their roles;
    # a layer whose kernel reads no such role carries a zero-byte [num_experts, 0] uint8 placeholder (see placeholder_bank).
    layer_layouts: list[dict] | None = None
    # Each layer belongs to one pool: a contiguous slot range with its own LRU scope; pool p owns slots [sum(pool_sizes[:p]), +pool_sizes[p]). Slot ids in slot_for_id are local to the pool. None = one pool for all layers.
    pool_of_layer: list[int] | None = None
    pool_sizes: list[int] | None = None
    # The MoE layer of each prefill MoE call of one forward, when that is not 0..num_layers-1 once each (a looped
    # model runs some layers several times). The overlap prefill stages the next call's layer. None = ascending.
    layer_order: tuple[int, ...] | None = None

    def __post_init__(self) -> None:
        if self.layer_order is not None:
            self.layer_order = tuple(self.layer_order)
            assert self.layer_order and all(0 <= l < self.num_layers for l in self.layer_order), self.layer_order
            # the first call marks a new forward, so its layer runs once
            assert self.layer_order.count(self.layer_order[0]) == 1, self.layer_order
        self._prefill_step = 0
        policy_ids = {"lru": 0, "lrfu": 1}
        assert self.cache_policy in policy_ids
        assert self.decode_target in ("gpu", "cpu", "hybrid"), self.decode_target
        if self.layer_layouts is not None:
            assert self.layout is None, "pass layout or layer_layouts, not both"
            assert len(self.layer_layouts) == self.num_layers, (len(self.layer_layouts), self.num_layers)
            if any(spec.resident for layout in self.layer_layouts for spec in layout.values()):
                raise ValueError("experts of several formats cannot use a kernel with GPU-resident alphas (marlin, b12x)")
        elif self.layout is None:
            assert self.quant_format in _BANK_SCHEMAS, f"unknown quant_format {self.quant_format!r}"
        if self.pool_sizes is None:
            self.pool_of_layer = [0] * self.num_layers
            self.pool_sizes = [self.cache_size]
        self.pool_of_layer = list(self.pool_of_layer)
        self.pool_sizes = list(self.pool_sizes)
        assert len(self.pool_of_layer) == self.num_layers, (len(self.pool_of_layer), self.num_layers)
        assert sorted(set(self.pool_of_layer)) == list(range(len(self.pool_sizes))), self.pool_of_layer
        assert sum(self.pool_sizes) == self.cache_size and min(self.pool_sizes) > 0, (self.pool_sizes, self.cache_size)
        # Attached by the engine for decode_target == "cpu" (CpuMoeExecutor); None
        # for the GPU decode path.
        self.cpu_executor = None
        # True on a rank whose CPU-assigned routes another rank's pool computes (numa expert placement): it decodes
        # CPU layers as zero and hybrid layers as their GPU share only, with no executor of its own
        self.shares_cpu_pool = False
        # MoE layer ids whose decode runs on the CPU executor; the rest use the GPU
        # offload/PCIe path. Set by the engine after construction (empty = all-GPU,
        # all layers = the plain --moe-strategy cpu case).
        self.cpu_layer_ids: frozenset = frozenset()
        # hybrid: locked (unpinned) layers that keep slots of their own pools and fetch part of their misses through locked_fetch's pinned staging
        self.locked_hybrid: frozenset = frozenset()
        self.locked_fetch = None  # moe.locked_fetch.LockedLayerFetch, set by the engine with locked_hybrid
        # Bank row layouts, set by set_bank_sources: layouts[g][k] is (dtype, row shape) of bank k (layouts of two quant tags may be equal), layer_layout[l] is layer l's g.
        # With one (dtype, row shape) per bank a bank cache is typed [cache_size, *row]; with several, or with pads, it is a byte segment each pool views with its own layout.
        self.layouts: list[tuple[tuple[torch.dtype, tuple[int, ...]], ...]] = []
        self.layer_layout: list[int] = [0] * self.num_layers
        # _pad_bytes[g][k]: zeroed bytes after the last row of every pool and staging buffer of layout g in bank k, for kernels that read past it (16-aligned)
        self._pad_bytes: list[list[int]] = []
        self._raw_banks = False
        # per bank, the ByteRuns of the GPU shard inside a wider source row (set_bank_sources); None = sources are the slot rows
        self.source_runs: dict | None = None
        # num_experts floor + nvfp4_marlin slot cap, shared with the runtime-rebuild path.
        self.validate_rebuild(self.cache_size, self.pool_sizes)
        assert not self.prefill_overlap or self.cache_size >= 2 * self.num_experts, (
            "Prefill overlap borrows two full expert-layer buffers from the unified MoE "
            "cache, so cache_size must be at least 2 * num_experts "
            "(raise moe_cache_size or disable moe_prefill_overlap)"
        )
        self.cache_policy_id = policy_ids[self.cache_policy]
        if self.cache_policy == "lrfu":
            if not 1 <= self.age_period <= 16384:
                raise ValueError(f"lrfu age_period must be in [1, 16384], got {self.age_period}")
            if not 0 <= self.freq_weight <= 65536:
                raise ValueError(f"lrfu freq_weight must be in [0, 65536], got {self.freq_weight}")
            # decayed per-expert activation counts in the flat id space, and the per-layer
            # call clock that schedules their halving; both live for the cache's lifetime
            self.expert_freq = torch.zeros(
                (self.num_layers * self.num_experts,), dtype=torch.int32, device=self.device
            )
            self.layer_calls = torch.zeros((self.num_layers,), dtype=torch.int32, device=self.device)
        self.slot_for_id = torch.full(
            (self.num_layers, self.num_experts),
            -1,
            dtype=torch.int32,
            device=self.device,
        )
        # Reverse map, in the flat id space flashlib's slot_cache works in:
        # id == layer_id * num_experts + expert, so one array replaces the (layer,
        # expert) pair and evicting a slot needs no decode.
        self.id_of_slot = torch.full(
            (self.cache_size,),
            -1,
            dtype=torch.int32,
            device=self.device,
        )
        self.usage = torch.zeros((self.cache_size,), dtype=torch.int64, device=self.device)
        self.step = torch.zeros((), dtype=torch.int64, device=self.device)
        self.active_mask = torch.zeros((self.num_experts,), dtype=torch.int32, device=self.device)
        # lru_ensure validates these against plan = min(batch * top_k, cache_size), so num_experts elements would under-size them
        plan_slots = max(self.num_experts, self.cache_size)
        self.evict_slots = torch.empty((plan_slots,), dtype=torch.int32, device=self.device)
        self.src_indices = torch.empty((plan_slots,), dtype=torch.int32, device=self.device)
        self.num_indices = torch.zeros((1,), dtype=torch.int64, device=self.device)
        # hybrid only: full missing count BEFORE the per-step fetch cap (num_indices holds
        # the capped count that copy_missing actually fetches). The difference is what the
        # CPU computes this step. Written by the hybrid ensure kernel.
        self.num_missing_full = torch.zeros((1,), dtype=torch.int64, device=self.device)
        # hybrid only: per-(layer, expert) last-active decode step (LRU on the expert), -1
        # if never active. The hybrid ensure kernel reads it to pick which capped misses to
        # fetch (most-recently active first) and bumps it for every active expert.
        self.expert_recency = torch.full(
            (self.num_layers, self.num_experts), -1, dtype=torch.int64, device=self.device
        )
        # Host source banks (one [num_experts, ...] tensor per layer, so layers can
        # carry independent host attributes -- see layer_residency) and their GPU
        # slot caches, keyed by the format's bank schema (attached by
        # set_bank_sources). The GPU slot cache stays one unified pool per bank.
        if self.layer_layouts is not None:
            self.bank_schema = tuple(dict.fromkeys(
                role for layout in self.layer_layouts for role, spec in layout.items() if not spec.resident
            ))
        elif self.layout is not None:
            self.bank_schema = tuple(role for role, spec in self.layout.items() if not spec.resident)
        else:
            self.bank_schema = _BANK_SCHEMAS[self.quant_format]
        self.bank_sources: dict[str, list[torch.Tensor]] = {}
        self.bank_caches: dict[str, torch.Tensor] = {}
        # NVMe tier (set_pool): the pinned host pool replaces the per-layer bank sources as the
        # copy source, pool_state is what the admission kernel reads, disk_service rings the
        # per-layer doorbell. All None under the per-layer RAM source.
        self.pool = None
        self.pool_state = None
        self.disk_service = None
        self.prefill_stager = None
        self.prefetcher = None  # RouterPrefetcher under --moe-prefetch router
        # int32 [num_layers * num_experts] recency bonus per expert from a routing forecaster
        # (added to the lrfu victim key); None = no forecaster
        self.forecast = None
        self.forecaster = None  # ExpertForecaster under --moe-forecaster
        self._copy_src_pool: torch.Tensor | None = None
        # per-layer host residency: the GPU movement paths require "pinned"; LOCKED/PAGEABLE layers decode on the CPU executor and prefill via copy_missing's pageable branch
        # per-layer host residency: the GPU movement paths require "pinned"; LOCKED/PAGEABLE layers decode on the CPU executor (locked_hybrid ones also from their slots) and prefill via copy_missing's pageable branch
        # _unpinned_layers is the derived id set the hot paths test against
        self.layer_residency: list[str] = []
        self._unpinned_layers: frozenset = frozenset()
        # marlin/b12x per-expert global scales ([L*E], GPU resident, see set_alphas).
        self.gate_up_alpha: torch.Tensor | None = None
        self.down_alpha: torch.Tensor | None = None
        # Opt-in decode miss-rate instrumentation. Accumulated on-device (no per-step host
        # sync); read via ``decode_miss_stats``. Graph-safe: the ``+=`` is captured into the
        # decode graph and re-executes with each replay's REAL routing (record_decode_stats
        # must be enabled before capture — see engine graph setup). The only graph artifact
        # is a one-off warm-up increment at capture time (<0.1% over a session).
        self.collect_stats = False
        self._last_log_rows: list[list[int]] | None = None
        # [num_layers, N_STATS] -- ensure_experts passes lru_stats[layer_id] straight to
        # the kernel, which accumulates in the same launch. The stat_* tensors below are
        # the hybrid path's: views of one buffer its kernel accumulates into the same way.
        self.lru_stats = torch.zeros(
            (self.num_layers, N_STATS), dtype=torch.int64, device=self.device
        )
        # (missing, fetched, active, calls), then the same per layer
        stat_buf = torch.zeros(4 * (self.num_layers + 1), dtype=torch.int64, device=self.device)
        self.hybrid_stats = (stat_buf[:4], stat_buf[4:])
        # hybrid only: stat_fetched counts the experts actually fetched over PCIe (<= stat_missing).
        # The CPU computes stat_missing - stat_fetched of them.
        self.stat_missing, self.stat_fetched, self.stat_active, self.stat_calls = stat_buf[:4].unbind()
        # Per-layer counterparts of the scalars above (indexed by MoE-layer id). Same
        # device-side accumulation (graph-safe: layer_id is a static index per graph node),
        # so one req's per-layer miss rate is readable via decode_miss_stats_per_layer().
        per_layer = stat_buf[4:].view(self.num_layers, 4)
        self.stat_missing_layer, self.stat_fetched_layer = per_layer[:, 0], per_layer[:, 1]
        self.stat_active_layer, self.stat_steps_layer = per_layer[:, 2], per_layer[:, 3]
        # Opt-in decode routing histogram (per layer, per expert) for cache-skew
        # analysis. Accumulated in ``ensure_experts`` from the raw expert ids before the
        # kernel rewrites them to slots. Only accurate with CUDA graphs disabled (the
        # captured graph would not re-run this host-side scatter on replay).
        self.collect_decode_freq = False
        self.decode_freq = torch.zeros(
            (self.num_layers, self.num_experts), dtype=torch.int64, device=self.device
        )
        # (per-layer sources, cache) per bank, in schema order. Every piece of cache
        # machinery that moves bank bytes (copy_missing, the prefill double buffers,
        # the pool and staging views) iterates this list, so the slot cache is bank-count agnostic.
        self.banks: list[tuple[list[torch.Tensor], torch.Tensor]] = []
        # Fused multi-bank copy descriptor (built by set_bank_sources/_build_copy_plan).
        # Source pointers are per layer (_copy_src_ptrs[layer_id] -> [num_banks] device
        # tensor); dst pointers are per pool and row bytes per layout.
        self._copy_fused_ok = False
        self._copy_blocks_per_bank = 8
        self._copy_dst_ptrs: torch.Tensor | None = None
        self._copy_dst_ptrs_pool: list[torch.Tensor] | None = None
        self._copy_src_ptrs: list[torch.Tensor] | None = None
        self._copy_feat_bytes: list[torch.Tensor] | None = None
        # The layer whose misses ensure_experts/materialize_layer staged last; consumed
        # by copy_missing to pick the per-layer source (part of the same pending-copy
        # state as evict_slots/src_indices/num_indices).
        # _pending_whole_layer records WHICH staged it: the pageable branch is only sound after materialize_layer
        self._pending_src_layer: int | None = None
        self._pending_whole_layer = False
        self._pending_fetch_cap: int | None = None  # the last hybrid ensure's cap on its fetch count
        # The two prefill staging buffers are the first 2 * _stage_bytes[k] bytes of every bank, on top of the first pools.
        # _stage_views[g][b] are buffer b's per-bank [num_experts, ...] views for layout g; _inval[b] are the global slots it overwrites.
        self._stage_bytes: list[int] = []
        self._stage_views: list[list[tuple[torch.Tensor, ...] | None]] = []
        # _stage_tails[g][b]: the pad after buffer b's rows in layout g
        self._stage_tails: list[list[list[torch.Tensor]]] = []
        self._inval: list[slice | torch.Tensor] = []
        self.prefill_copy_stream: torch.cuda.Stream | None = None
        self.prefill_begin_event: torch.cuda.Event | None = None
        self.prefill_ready_events: list[torch.cuda.Event] = []
        self.prefill_release_events: list[torch.cuda.Event] = []
        self._prefill_buffer_layer: list[int | None] = [None, None]
        self._prefill_buffer_released: list[bool] = [True, True]
        self._prefill_buffer_has_release_event: list[bool] = [False, False]
        # hit-D2D split state: pinned begin-of-chunk snapshot of slot_for_id (the
        # classification input; frozen for the chunk -- no decode runs inside one,
        # and buffer invalidation only clears slots under the staging buffers, which classify as
        # miss regardless), the lazily resolved batch-memcpy entry point (False =
        # unavailable), and row counters for cache reports.
        self._prefill_slot_snapshot: torch.Tensor | None = None
        self._prefill_snapshot_np = None
        self._prefill_hit_d2d_active = False
        self._hit_d2d_fallback_logged = False
        self._batch_memcpy = None
        self.prefill_hit_rows = 0
        self.prefill_total_rows = 0
        # --moe-expert-codec: CodedBanks whose rows replace the raw host bytes of the coded banks
        # (their bank_sources entries are storage-free placeholders), None for plain copies
        self.codec = None
        self._coded_names: frozenset = frozenset()
        self._codec_tables = None
        # decode-copy grid caps for the copies that overlap compute: the router prefetch runs
        # beside the current layer's expert GEMM and the prefill stream beside prefill GEMMs, so
        # they take a slice of the SMs; the demand copy runs alone and takes them all (0). A
        # decode block on every SM keeps the GEMM's blocks off them and serializes the two.
        # set_bank_sources sizes both from the SM count when a codec is attached.
        self.codec_prefetch_blocks = None
        self.codec_prefill_blocks = None
        self._slice_pools()

    def _pool_layout(self, pool: int) -> int:
        return self.layer_layout[self.pool_of_layer.index(pool)]

    def _bank_rows(self, k: int, layout: int, offset: int, nrows: int) -> torch.Tensor:
        """``nrows`` rows of bank ``k`` in ``layout``, starting ``offset`` bytes into the bank cache."""
        cache = self.banks[k][1]
        row = self._row_bytes[layout][k]
        if not self._raw_banks:
            first = offset // row
            return cache if first == 0 and nrows == cache.shape[0] else cache[first : first + nrows]
        dtype, shape = self.layouts[layout][k]
        return cache[offset : offset + nrows * row].view(dtype).view(nrows, *shape)

    def _bank_bytes(self, k: int, pool_sizes: list[int]) -> int:
        """Bytes of raw bank ``k``: each pool's slots and pad, plus the largest pad, so two staging buffers fit wherever two layers of slots do."""
        layouts = [self._pool_layout(p) for p in range(len(pool_sizes))]
        slots = sum(s * self._row_bytes[g][k] + self._pad_bytes[g][k] for g, s in zip(layouts, pool_sizes))
        return slots + max(pads[k] for pads in self._pad_bytes)

    def _stage_fits(self, buffers: int) -> bool:
        return all(c.numel() * c.element_size() >= buffers * s for (_, c), s in zip(self.banks, self._stage_bytes))

    def _slice_pools(self) -> None:
        E = self.num_experts
        bases = [0]
        for size in self.pool_sizes[:-1]:
            bases.append(bases[-1] + size)
        self.pool_bases = bases
        spans = list(zip(bases, self.pool_sizes))

        def cut(t: torch.Tensor, b: int, s: int) -> torch.Tensor:
            return t if s == t.shape[0] else t[b : b + s]

        self._pool_id_of_slot = [cut(self.id_of_slot, b, s) for b, s in spans]
        self._pool_usage = [cut(self.usage, b, s) for b, s in spans]
        # rows[k][p]: bytes of one slot of pool p in bank k; before the banks exist, one unit per slot with a stage of E
        if self.banks:
            rows = [[self._row_bytes[self._pool_layout(p)][k] for p in range(len(spans))] for k in range(len(self.banks))]
            pads = [[self._pad_bytes[self._pool_layout(p)][k] for p in range(len(spans))] for k in range(len(self.banks))]
            stage = self._stage_bytes
        else:
            rows, pads, stage = [[1] * len(spans)], [[0] * len(spans)], [E]
        offsets = []
        for row, pad in zip(rows, pads):
            offsets.append([0])
            for s, r, d in zip(self.pool_sizes[:-1], row, pad):
                offsets[-1].append(offsets[-1][-1] + s * r + d)
        self._pool_offsets = offsets
        # local slots below this index overlap the prefill staging area in some bank; a pool's zero-byte rows (a role its kernel does not read) overlap nothing
        self._pool_stable_from = [
            max((min(max(-(-(2 * stage[k] - offsets[k][p]) // rows[k][p]), 0), s) for k in range(len(rows)) if rows[k][p]), default=0)
            for p, s in enumerate(self.pool_sizes)
        ]
        self._inval = []
        for b in range(2):
            mask = torch.zeros(self.cache_size, dtype=torch.bool)
            for k in range(len(rows)):
                lo, hi = b * stage[k], (b + 1) * stage[k]
                for p, (base, s) in enumerate(spans):
                    if not rows[k][p]:
                        continue
                    first = max((lo - offsets[k][p]) // rows[k][p], 0)
                    end = min(-(-(hi - offsets[k][p]) // rows[k][p]), s)
                    mask[base + first : base + max(first, end)] = True
            idx = mask.nonzero().flatten()
            if idx.numel() == 0 or int(idx[-1] - idx[0]) + 1 == idx.numel():
                self._inval.append(slice(int(idx[0]), int(idx[-1]) + 1) if idx.numel() else slice(0, 0))
            else:
                self._inval.append(idx.to(self.device))
        self._stage_dirty = [False, False]
        if not self.banks:
            self._pool_bank_views, self._stage_views, self._stage_tails = [], [], []
            return
        self._pool_bank_views = [
            tuple(self._bank_rows(k, self._pool_layout(p), offsets[k][p], s) for k in range(len(self.banks)))
            for p, s in enumerate(self.pool_sizes)
        ]
        self._stage_views = [
            [
                tuple(self._bank_rows(k, g, b * stage[k], E) for k in range(len(self.banks))) if self._stage_fits(b + 1) else None
                for b in range(2)
            ]
            for g in range(len(self.layouts))
        ]
        self._stage_tails = [
            [[self.banks[k][1][b * stage[k] + E * row[k] :][: pad[k]] for k in range(len(self.banks)) if pad[k] and self._stage_fits(b + 1)] for b in range(2)]
            for row, pad in zip(self._row_bytes, self._pad_bytes)
        ]

    def stage_views(self, layer_id: int, buffer_id: int) -> tuple[torch.Tensor, ...]:
        """Per-bank ``[num_experts, ...]`` views of prefill staging buffer ``buffer_id`` in ``layer_id``'s layout; row == expert id."""
        views = self._stage_views[self.layer_layout[layer_id]][buffer_id]
        assert views is not None, f"the slot cache is too small for staging buffer {buffer_id}"
        return views

    def slot_pool_state(self, layer_id: int) -> tuple[torch.Tensor, torch.Tensor]:
        """``(id_of_slot, usage)`` views of the pool that serves ``layer_id``."""
        p = self.pool_of_layer[layer_id]
        return self._pool_id_of_slot[p], self._pool_usage[p]

    def pool_slots(self, layer_id: int) -> int:
        return self.pool_sizes[self.pool_of_layer[layer_id]]

    def pool_bank_views(self, layer_id: int) -> tuple[torch.Tensor, ...]:
        """Per-bank slot views of the pool that serves ``layer_id``, indexed by its local slot ids."""
        assert self.banks, "set_bank_sources must register the banks first"
        return self._pool_bank_views[self.pool_of_layer[layer_id]]

    def set_bank_sources(
        self,
        sources: dict[str, list[torch.Tensor]],
        layer_residency: list[str] | None = None,
        layer_tags: list | None = None,
        row_tail_bytes: dict[str, list[int]] | None = None,
        source_runs: dict | None = None,
        codec=None,
    ) -> None:
        """Attach the host (CPU pinned) expert source banks and allocate a GPU slot
        cache per bank, following the format's bank schema.

        Every bank is a list of ``num_layers`` tensors, one ``[num_experts, ...]``
        per layer (independent allocations, so each layer can carry its own host
        attributes); each slot cache mirrors the bank's row shape and dtype as one
        unified GPU pool. The row layouts are produced by the weight loaders /
        repackers (see ``_BANK_SCHEMAS`` and :mod:`freetoken.layers.quantization.moe.nvfp4`)
        -- the cache machinery is layout-agnostic and just moves rows.

        ``layer_residency`` labels each layer with a ``HostResidency`` value (default: all pinned).
        Non-pinned (LOCKED/PAGEABLE) layers have no device address: they must be in ``cpu_layer_ids`` (set BEFORE this call) and the copy plan skips their rows. Prefill moves them with ``copy_missing``'s whole-layer pageable branch, so prefill overlap is incompatible with them; ``locked_hybrid`` layers also fetch decode misses through ``locked_fetch``.

        ``layer_tags`` names each layer's quant (see :func:`bank_layouts`); layers of different tags never share a pool.

        ``row_tail_bytes`` gives, per bank and layer, how many bytes past the last row the kernel reads; every pool and staging buffer is then followed by that many zero bytes.

        ``source_runs`` (one ``ByteRuns`` per bank) marks sources that hold a wider slice of each
        expert's intermediate dim than this GPU computes: the slot rows follow ``layout`` and every
        copy gathers the rows' byte runs out of the wide source rows (``kernel/triton/shard_copy.py``).

        ``codec`` (a :class:`~freetoken.moe.expert_codec.CodedBanks`) holds the coded rows of some banks;
        ``sources`` then carries placeholders of the raw shape for them, and every host-to-device copy
        of those banks decodes on the GPU (:meth:`copy_rows`).
        """
        from freetoken.moe.legacy_format import canonical_role
        from freetoken.moe.host_banks import HostResidency

        # loaders and FTW files may still name the banks the old way (gate_up_packed, ...)
        by_role = {canonical_role(name): per_layer for name, per_layer in sources.items()}
        if set(by_role) != {canonical_role(n) for n in self.bank_schema}:
            raise AssertionError(
                f"banks {sorted(sources)} do not match the {self.quant_format!r} schema {self.bank_schema}"
            )
        sources = {name: by_role[canonical_role(name)] for name in self.bank_schema}
        residency = layer_residency or [HostResidency.PINNED.value] * self.num_layers
        assert len(residency) == self.num_layers, (len(residency), self.num_layers)
        unpinned = frozenset(
            i for i, r in enumerate(residency) if r != HostResidency.PINNED.value
        )
        if unpinned:
            if not unpinned <= self.cpu_layer_ids:
                raise ValueError(
                    f"non-pinned layers {sorted(unpinned - self.cpu_layer_ids)} are not in "
                    f"cpu_layer_ids: a layer without a device address can only decode on "
                    f"the CPU executor (set cache.cpu_layer_ids before set_bank_sources)"
                )
            if self.prefill_overlap:
                raise ValueError(
                    "prefill overlap DMAs from registered banks; it must be disabled "
                    "when any layer is LOCKED/PAGEABLE (the engine does this)"
                )
        self._unpinned_layers = unpinned
        self.layer_residency = list(residency)
        self.codec = None
        self._coded_names = frozenset()
        self._codec_tables = None
        if codec is not None:
            if len(self.pool_sizes) != 1 or source_runs is not None or self.layer_layouts is not None or self.pool is not None:
                raise ValueError("--moe-expert-codec needs one homogeneous slot pool of unsharded RAM banks")
            self._coded_names = self._check_codec(codec, sources)
            self.codec = codec
            # 3/4 and 1/2 of the SMs were the tuned caps, 60 and 40 blocks on the 80-SM A10G
            sms = torch.cuda.get_device_properties(self.device).multi_processor_count
            self.codec_prefetch_blocks = max(1, sms * 3 // 4)
            self.codec_prefill_blocks = max(1, sms // 2)
        self.source_runs = None
        if source_runs is not None:
            runs = {canonical_role(name): r for name, r in source_runs.items()}
            if self.layout is None or self.layer_layouts is not None or row_tail_bytes is not None or self.device.type != "cuda":
                raise ValueError("expert banks wider than the GPU shard need one expert kernel layout on a CUDA device")
            if unpinned or self.locked_hybrid or self.prefill_hit_d2d:
                raise ValueError("expert banks wider than the GPU shard are always pinned and fetched by row; no locked layers or prefill hit-D2D")
            self.source_runs = {name: runs[canonical_role(name)] for name in self.bank_schema}
        for name in self.bank_schema:
            per_layer = sources[name]
            assert len(per_layer) == self.num_layers, (name, len(per_layer))
            for layer_id, source in enumerate(per_layer):
                assert source.is_contiguous(), f"bank {name!r} layer {layer_id} must be contiguous"
                assert source.size(0) == self.num_experts, (name, layer_id, source.shape)
                spec = self.layout[name] if self.layout is not None else None
                if self.layer_layouts is not None:
                    spec = self.layer_layouts[layer_id].get(name)
                    if spec is None and source.numel() != 0:
                        raise ValueError(f"layer {layer_id}'s expert kernel reads no {name!r} bank, so it takes a zero-byte placeholder")
                if spec is not None and self.source_runs is not None:
                    r, row = self.source_runs[name], source[0].numel() * source.element_size()
                    if source.dtype != spec.dtype or r.nbytes != math.prod(spec.shape) * spec.dtype.itemsize or (
                        not r.zero and r.offset + (r.count - 1) * r.stride + r.length > row
                    ):
                        raise ValueError(f"bank {name!r}: {r} does not cut the expert kernel's {tuple(spec.shape)} rows out of {row}-byte source rows")
                elif spec is not None:
                    if tuple(source.shape[1:]) != tuple(spec.shape) or source.dtype != spec.dtype:
                        raise ValueError(
                            f"bank {name!r} rows are {tuple(source.shape[1:])} {source.dtype} but the expert kernel's layout "
                            f"wants {tuple(spec.shape)} {spec.dtype}; the banks were packed for another kernel"
                        )
            self.bank_sources[name] = list(per_layer)
        if self.source_runs is not None:  # the slots hold the GPU shard's rows, not the source's
            sources = {
                name: [torch.empty((self.num_experts, *self.layout[name].shape), dtype=self.layout[name].dtype, device="meta")] * self.num_layers
                for name in self.bank_schema
            }
        keys = bank_layouts(sources, layer_tags)
        unique = list(dict.fromkeys(keys))
        self.layouts = [banks for _, banks in unique]
        self.layer_layout = [unique.index(key) for key in keys]
        for p in range(len(self.pool_sizes)):
            mixed = {self.layer_layout[l] for l, q in enumerate(self.pool_of_layer) if q == p}
            assert len(mixed) == 1, f"slot pool {p} holds layers of {len(mixed)} layouts; a pool needs one"
        self._pad_bytes = [[0] * len(self.bank_schema) for _ in self.layouts]
        if row_tail_bytes is not None:
            tails = {canonical_role(name): per_layer for name, per_layer in row_tail_bytes.items()}
            for k, name in enumerate(self.bank_schema):
                for layer_id, tail in enumerate(tails[canonical_role(name)]):
                    g = self.layer_layout[layer_id]
                    self._pad_bytes[g][k] = max(self._pad_bytes[g][k], -(-tail // 16) * 16)
        self._raw_banks = len(set(self.layouts)) > 1 or any(map(any, self._pad_bytes))
        self._row_bytes = [[math.prod(shape) * dtype.itemsize for dtype, shape in layout] for layout in self.layouts]
        if self._raw_banks and self.codec is not None:
            raise ValueError("--moe-expert-codec cannot serve padded bank rows")
        if self._raw_banks:
            # every pool view and staging buffer starts on a row boundary of its own layout
            assert all(r % 16 == 0 for rows in self._row_bytes for r in rows), self._row_bytes
        self._stage_bytes = [
            self.num_experts * max(rows[k] for rows in self._row_bytes) + max(pads[k] for pads in self._pad_bytes)
            for k in range(len(self.bank_schema))
        ]
        self._alloc_banks()
        if not self._stage_fits(1):
            raise ValueError(f"MoE cache of {self.cache_size} slots cannot stage one whole layer of experts")
        if self.prefill_overlap and not self._stage_fits(2):
            logger.warning("Disabling MoE prefill overlap: the slot cache cannot hold two whole layers of experts")
            self.prefill_overlap = False
        self._slice_pools()
        self._build_copy_plan()
        if self.prefill_overlap:
            self._init_prefill_overlap_buffers()

    def _check_codec(self, codec, sources: dict[str, list[torch.Tensor]]) -> frozenset:
        """Refuse a codec this cache cannot serve; returns the schema names it codes."""
        problems = []
        if self.device.type != "cuda" or getattr(torch.version, "hip", None) is not None:
            problems.append("a CUDA GPU (the decode-copy kernel is CUDA only)")
        if self.decode_target != "gpu" or self.cpu_layer_ids:
            problems.append("GPU offload decode (--moe-strategy offload without --moe-cpu-layers)")
        if self._unpinned_layers:
            problems.append("every layer's banks pinned")
        if not _FUSED_COPY:
            problems.append("the fused copy (unset FREETOKEN_FUSED_COPY=0)")
        coded = {name for name in self.bank_schema if _canonical(name) in {_canonical(r) for r in codec.banks}}
        if len(coded) != len(codec.banks):
            problems.append(f"coded banks {sorted(codec.banks)} that the {self.quant_format!r} schema {self.bank_schema} names")
        for name in sorted(coded):
            per_layer = next(v for r, v in codec.banks.items() if _canonical(r) == _canonical(name))
            head = sources[name][0]
            if len(per_layer) != self.num_layers or any(
                b.num_experts != self.num_experts or tuple(b.row_shape) != tuple(head.shape[1:]) or b.dtype != head.dtype
                for b in per_layer
            ):
                problems.append(f"coded {name!r} rows matching its bank's {tuple(head.shape)} {head.dtype} per layer")
        if problems:
            raise ValueError("--moe-expert-codec needs " + "; ".join(problems))
        return frozenset(coded)

    def _coded(self, name: str) -> list:
        return next(v for r, v in self.codec.banks.items() if _canonical(r) == _canonical(name))

    def set_pool(self, pool, *, service: bool = True) -> None:
        """Attach the NVMe tier: the pool's pinned banks are the copy source for every layer
        (rows addressed by pool row, resolved through ``pool.state.host_slot``), a GPU slot cache
        is allocated per role, and the fused gather gets one layer-invariant source base per
        role. Requires lrfu (the admission kernel does the lookup; flashlib's cannot) and the
        pinned residency for every layer. ``service=False`` skips the doorbell thread (tests)."""
        from freetoken.moe.legacy_format import canonical_role
        from freetoken.moe.host_banks import HostResidency

        if self.codec is not None:
            raise ValueError("the NVMe expert tier lands raw FTW rows; it cannot serve --moe-expert-codec")
        if len(self.pool_sizes) != 1 or self.layer_layouts is not None or self.source_runs is not None:
            raise ValueError("the NVMe expert tier needs one homogeneous slot pool of unsharded rows")
        if self.cache_policy != "lrfu":
            raise ValueError("the NVMe expert tier needs --moe-cache-policy lrfu")
        if self.decode_target != "gpu" or self.cpu_layer_ids:
            raise ValueError("the NVMe expert tier serves GPU offload decode only; drop --moe-cpu-layers and the cpu/hybrid strategies")
        if not _FUSED_COPY and self.device.type == "cuda":
            raise ValueError("the NVMe expert tier gathers through the fused copy; unset FREETOKEN_FUSED_COPY=0")
        roles = {canonical_role(n) for n in self.bank_schema}
        if set(pool.banks) != roles:
            raise AssertionError(f"pool roles {sorted(pool.banks)} do not match the {self.quant_format!r} schema {sorted(roles)}")
        if (pool.num_layers, pool.num_experts) != (self.num_layers, self.num_experts):
            raise ValueError(f"pool covers {pool.num_layers} x {pool.num_experts} experts, the cache {self.num_layers} x {self.num_experts}")
        self.layer_residency = [HostResidency.PINNED.value] * self.num_layers
        self._unpinned_layers = frozenset()
        self.pool = pool
        # the report is plan-shaped (max(num_experts, cache_size)), which the pool cannot know
        pool.resize_plan(self.src_indices.numel())
        self.pool_state = pool.state
        self.bank_sources = {}
        for name in self.bank_schema:
            head = pool.banks[canonical_role(name)].tensor
            if self.layout is not None:
                spec = self.layout[name]
                if tuple(head.shape[1:]) != tuple(spec.shape) or head.dtype != spec.dtype:
                    raise ValueError(f"pool bank {name!r} rows are {tuple(head.shape[1:])} {head.dtype} but the expert kernel wants {tuple(spec.shape)} {spec.dtype}")
            self.bank_sources[name] = [head] * self.num_layers
        self.layouts = [bank_layouts(self.bank_sources)[0][1]]
        self.layer_layout = [0] * self.num_layers
        self._pad_bytes = [[0] * len(self.bank_schema)]
        self._row_bytes = [[math.prod(shape) * dtype.itemsize for dtype, shape in self.layouts[0]]]
        self._stage_bytes = [self.num_experts * r for r in self._row_bytes[0]]
        self._raw_banks = False
        self._alloc_banks()
        self._slice_pools()
        self._build_pool_copy_plan()
        if self.prefill_overlap:
            self._init_prefill_overlap_buffers()
        self.prefill_stager = None
        if service and self.device.type == "cuda":
            from freetoken.moe.expert_pool import DiskService, PrefillStager

            self.disk_service = DiskService(pool, self, self.num_layers, self.src_indices.numel())
            if self.prefill_overlap:
                from freetoken.kernel.pinned import alloc_pinned_tensor

                self.prefill_stager = PrefillStager(pool, self.device)
                E = self.num_experts
                # per double-buffer slot: pinned host indices the plan fills, device copies the
                # gathers read, so the host never rewrites what a pending copy or gather reads
                self._stage_host = [[alloc_pinned_tensor(E, dtype=torch.int32) for _ in range(4)] for _b in range(2)]
                self._stage_dev = [[torch.empty((E,), dtype=torch.int32, device=self.device) for _ in range(4)] for _b in range(2)]
                self._stage_num = [[torch.zeros((1,), dtype=torch.int64, device=self.device) for _ in range(2)] for _b in range(2)]
                self._staging_src_ptrs = [
                    torch.tensor([device_ptr_of(self.prefill_stager.staging[b][_canonical(n)].tensor) for n in self.bank_schema], dtype=torch.int64, device=self.device)
                    for b in range(2)
                ]

    def _build_pool_copy_plan(self) -> None:
        """The fused gather's descriptor for the pool: one source base per role, valid for every
        layer, since ``src_indices`` already hold pool rows."""
        from freetoken.kernel.pinned import device_ptr

        self._copy_fused_ok = False
        self._copy_src_pool = None
        if not _FUSED_COPY or self.device.type != "cuda":
            return
        dst_ptrs, feats, src_ptrs = [], [], []
        for name in self.bank_schema:
            cache = self.bank_caches[name]
            bank = self.pool.banks[name if name in self.pool.banks else _canonical(name)].tensor
            feat = math.prod(bank.shape[1:]) * bank.element_size()
            if feat % 16 or cache.data_ptr() % 16 or device_ptr(bank) % 16:
                raise RuntimeError(f"pool bank {name!r}: the fused gather needs 16-byte aligned rows and bases")
            dst_ptrs.append(cache.data_ptr())
            feats.append(feat)
            src_ptrs.append(device_ptr(bank))
        self._copy_dst_ptrs = torch.tensor(dst_ptrs, dtype=torch.int64, device=self.device)
        self._copy_feat_bytes = torch.tensor(feats, dtype=torch.int64, device=self.device)
        self._copy_src_pool = torch.tensor(src_ptrs, dtype=torch.int64, device=self.device)
        self._copy_dst_ptrs_host, self._copy_feat_bytes_host = dst_ptrs, feats
        self._copy_src_ptrs = [self._copy_src_pool] * self.num_layers
        self._copy_src_ptrs_host = [src_ptrs] * self.num_layers
        self._gather_bank_ids = [i for i, f in enumerate(feats) if f >= _SMALL_BANK_FEAT_BYTES]
        if len(self._gather_bank_ids) == len(feats):
            self._gather_dst_ptrs, self._gather_feat_bytes = self._copy_dst_ptrs, self._copy_feat_bytes
        elif self._gather_bank_ids:
            self._gather_dst_ptrs = self._copy_dst_ptrs[self._gather_bank_ids].contiguous()
            self._gather_feat_bytes = self._copy_feat_bytes[self._gather_bank_ids].contiguous()
        self._copy_fused_ok = True

    def _alloc_banks(self) -> None:
        for k, name in enumerate(self.bank_schema):
            if self._raw_banks:
                self.bank_caches[name] = torch.zeros(self._bank_bytes(k, self.pool_sizes), dtype=torch.uint8, device=self.device)
            else:
                dtype, shape = self.layouts[0][k]
                self.bank_caches[name] = torch.zeros((self.cache_size, *shape), dtype=dtype, device=self.device)
        self.banks = [(self.bank_sources[n], self.bank_caches[n]) for n in self.bank_schema]

    def _build_copy_plan(self) -> None:
        if self.source_runs is not None:
            self._build_shard_copy_plan()
            return
        if self.pool is not None:
            self._build_pool_copy_plan()
            return
        self._build_fused_copy_plan()
        if self.codec is not None:
            if not self._copy_fused_ok:
                raise RuntimeError("--moe-expert-codec: the raw banks' copy plan could not be built (16-byte alignment)")
            self._build_codec_plan()
        if self._copy_fused_ok or self.device.type != "cuda" or not self.banks:
            return
        for k, name in enumerate(self.bank_schema):
            for rows in self._row_bytes:
                if rows[k] % 128:
                    raise RuntimeError(
                        f"MoE bank {name!r} rows are {rows[k]} bytes (not a multiple of 128): "
                        f"only the fused multi-bank copy can move them, but it is disabled"
                    )

    def _build_fused_copy_plan(self) -> None:
        """Precompute the fused multi-bank copy descriptor (base addrs + per-row bytes).

        Built once here (and on :meth:`rebuild`, which reallocates the slot caches);
        the addresses are fixed for the cache's lifetime so the descriptor tensors are
        CUDA-graph safe. Disabled (-> per-bank fallback) if any bank's row bytes or base
        address is not 16-byte aligned, or via FREETOKEN_FUSED_COPY=0.
        """
        self._copy_fused_ok = False
        self._copy_dst_ptrs = None
        self._copy_dst_ptrs_pool = None
        self._copy_src_ptrs = None
        self._copy_feat_bytes = None
        self._copy_dst_ptrs_host: list[int] = []
        self._copy_src_ptrs_host: list[list[int]] = []
        self._gather_bank_ids: list[list[int]] = []
        self._gather_feat_bytes: list[torch.Tensor | None] = []
        self._gather_stage_ptrs: list[list[torch.Tensor] | None] = []
        self._gather_pool_ptrs: list[torch.Tensor | None] = []
        if not _FUSED_COPY or self.device.type != "cuda" or not self.banks:
            return
        from freetoken.kernel.pinned import device_ptr

        aligned = [self._stage_bytes] + self._row_bytes + self._pool_offsets
        if any(n % 16 for ns in aligned for n in ns) or any(c.data_ptr() % 16 for _, c in self.banks):
            return  # leave fused disabled; copy_missing uses the per-bank path
        dst_ptrs = [cache.data_ptr() for _, cache in self.banks]
        layer_src_ptrs = [[] for _ in range(self.num_layers)]
        for name, (per_layer, _) in zip(self.bank_schema, self.banks):
            if name in self._coded_names:
                for values in layer_src_ptrs:
                    values.append(0)
                continue
            for layer_id, source in enumerate(per_layer):
                if layer_id in self._unpinned_layers:
                    # unregistered layer: no device alias exists, and the row is never consumed (CPU decode; pageable prefill)
                    # a 0 placeholder keeps the descriptor shape
                    layer_src_ptrs[layer_id].append(0)
                    continue
                if source.numel() == 0:
                    layer_src_ptrs[layer_id].append(0)  # placeholder bank: zero bytes per row, never dereferenced
                    continue
                # The kernel dereferences these on the GPU, so store each host bank's
                # device alias (== data_ptr() under UVA identity; differs on
                # Windows/WDDM).
                src_dev = device_ptr(source)
                if src_dev % 16 != 0:
                    return
                layer_src_ptrs[layer_id].append(src_dev)

        def ptrs(values: list[int]) -> torch.Tensor:
            return torch.tensor(values, dtype=torch.int64, device=self.device)

        self._copy_dst_ptrs = ptrs(dst_ptrs)
        self._copy_dst_ptrs_pool = [
            self._copy_dst_ptrs if all(o[p] == 0 for o in self._pool_offsets)
            else ptrs([d + o[p] for d, o in zip(dst_ptrs, self._pool_offsets)])
            for p in range(len(self.pool_sizes))
        ]
        self._copy_src_ptrs = [ptrs(values) for values in layer_src_ptrs]
        self._copy_feat_bytes = [ptrs(rows) for rows in self._row_bytes]
        self._copy_dst_ptrs_host = dst_ptrs
        self._copy_src_ptrs_host = layer_src_ptrs
        # hit-D2D gather serves only the big banks; small banks are whole-layer
        # H2D entries (see _SMALL_BANK_FEAT_BYTES), so their rows never need D2D.
        # The gather copies cache rows of the layer's pool into its staging buffer, row == expert id.
        self._gather_bank_ids = [[k for k, r in enumerate(rows) if r >= _SMALL_BANK_FEAT_BYTES or self.bank_schema[k] in self._coded_names] for rows in self._row_bytes]
        for g, ids in enumerate(self._gather_bank_ids):
            self._gather_feat_bytes.append(ptrs([self._row_bytes[g][k] for k in ids]) if ids else None)
            self._gather_stage_ptrs.append(
                [ptrs([dst_ptrs[k] + b * self._stage_bytes[k] for k in ids]) for b in range(2)] if ids else None
            )
        for p in range(len(self.pool_sizes)):
            ids = self._gather_bank_ids[self._pool_layout(p)]
            self._gather_pool_ptrs.append(ptrs([dst_ptrs[k] + self._pool_offsets[k][p] for k in ids]) if ids else None)
        self._copy_blocks_per_bank = default_blocks_per_bank(self.device)
        self._copy_fused_ok = True

    def _build_codec_plan(self) -> None:
        """Per-layer decode-copy descriptors (see :mod:`freetoken.kernel.expert_decode`): one row
        per bank in schema order, coded banks pointing at their coded host rows, device chunk
        tables and decode tables, raw banks at their host rows. The slot caches move on
        :meth:`rebuild`, so the descriptors are rebuilt with the copy plan; the device tables
        are built once per codec."""
        from freetoken.kernel.expert_decode import KIND_CODED, KIND_RAW, desc_row
        from freetoken.kernel.pinned import device_ptr

        if self._codec_tables is None:
            self._codec_tables = {
                name: [
                    (torch.from_numpy(b.offsets).to(self.device), torch.from_numpy(b.lut).to(self.device))
                    for b in self._coded(name)
                ]
                for name in self._coded_names
            }
        rows_all = [[] for _ in range(self.num_layers)]
        rows_coded = [[] for _ in range(self.num_layers)]
        for name, (per_layer, cache) in zip(self.bank_schema, self.banks):
            row = math.prod(cache.shape[1:]) * cache.element_size()
            for layer in range(self.num_layers):
                if name in self._coded_names:
                    b = self._coded(name)[layer]
                    offsets, lut = self._codec_tables[name][layer]
                    desc = desc_row(dst=cache.data_ptr(), src=device_ptr(b.data), src_stride=b.stride, dst_row=row,
                                    items=b.nchunks, offsets=offsets.data_ptr(), lut=lut.data_ptr(), kind=KIND_CODED)
                    rows_coded[layer].append(desc)
                else:
                    desc = desc_row(dst=cache.data_ptr(), src=device_ptr(per_layer[layer]), src_stride=row, dst_row=row,
                                    items=1, kind=KIND_RAW)
                rows_all[layer].append(desc)
        # host tensors: the launcher reads them on the CPU, so a captured graph bakes in the
        # pointers of its layer and no descriptor lives on the device
        self._codec_desc = [torch.tensor(r, dtype=torch.int64) for r in rows_all]
        self._codec_desc_coded = [torch.tensor(r, dtype=torch.int64) for r in rows_coded]
        E = self.num_experts
        self._codec_full_src = torch.arange(E, dtype=torch.int32, device=self.device)
        self._codec_full_dst = [torch.arange(b * E, (b + 1) * E, dtype=torch.int32, device=self.device) for b in range(2)]
        self._codec_full_num = torch.tensor([E], dtype=torch.int64, device=self.device)

    def copy_rows(self, layer_id: int, dst: torch.Tensor, src: torch.Tensor, num: torch.Tensor | None, *,
                  blocks_per_bank: int = 8, max_blocks: int = 0, coded_only: bool = False) -> None:
        """Copy host rows ``src[i]`` of layer ``layer_id`` into slots ``dst[i]`` for ``i < num``, every
        bank, on the current stream: one decode-copy launch under a codec (``max_blocks`` caps its
        grid, ``coded_only`` skips the raw banks), else the fused multi-bank copy. Graph capturable."""
        if self.codec is not None:
            from freetoken.kernel.expert_decode import expert_decode_copy_jit

            desc = self._codec_desc_coded[layer_id] if coded_only else self._codec_desc[layer_id]
            expert_decode_copy_jit(desc, dst, src, num, max_blocks=max_blocks)
            return
        from freetoken.kernel.fast_index_copy import fast_index_copy_multi_jit

        fast_index_copy_multi_jit(
            self._copy_dst_ptrs if self.pool is not None else self._copy_dst_ptrs_pool[self.pool_of_layer[layer_id]],
            self._copy_src_ptrs[layer_id],
            self._copy_feat_bytes if self.pool is not None else self._copy_feat_bytes[self.layer_layout[layer_id]],
            dst, src, num,
            blocks_per_bank=blocks_per_bank,
        )

    def _build_shard_copy_plan(self) -> None:
        """Device descriptors of the narrow-from-wide copy: slot and staging bases, per-layer source bases, the byte runs."""
        from freetoken.kernel.pinned import device_ptr
        from freetoken.kernel.triton.shard_copy import copy_word

        self._copy_fused_ok = False
        dst = [cache.data_ptr() for _, cache in self.banks]
        src = [[device_ptr(per_layer[layer]) for per_layer, _ in self.banks] for layer in range(self.num_layers)]
        runs = [self.source_runs[name] for name in self.bank_schema]
        wide = [per_layer[0][0].numel() * per_layer[0].element_size() for per_layer, _ in self.banks]
        narrow = self._row_bytes[0]
        stage = [[d + b * s for d, s in zip(dst, self._stage_bytes)] for b in range(2)]
        pools = [[d + o[p] for d, o in zip(dst, self._pool_offsets)] for p in range(len(self.pool_sizes))]
        word = copy_word(
            *narrow, *wide, *(v for r in runs for v in (r.offset, r.length, r.stride)),
            *(a for addrs in (*src, *stage, *pools) for a in addrs),
        )

        def ptrs(values: list[int]) -> torch.Tensor:
            return torch.tensor(values, dtype=torch.int64, device=self.device)

        self._shard_word = word
        self._shard_runs = ptrs([v // word for v in narrow] + [v // word for v in wide] + [r.offset // word for r in runs]
                                + [r.length // word for r in runs] + [r.stride // word for r in runs] + [int(r.zero) for r in runs]).view(6, -1)
        self._shard_src = [ptrs(addrs) for addrs in src]
        self._shard_dst_pool = [ptrs(addrs) for addrs in pools]
        # whole layers (prefill) as one 2D copy per bank: a wide row is exactly count runs of stride bytes
        E = self.num_experts
        hosts = [[t.data_ptr() for t in per_layer] for per_layer, _ in self.banks]
        self._shard_layer_desc = [
            [
                torch.tensor([
                    [stage[b][k], E * narrow[k], 0, 0, E * narrow[k], 1] if r.zero
                    else [stage[b][k], r.length, hosts[k][layer] + r.offset, r.stride, r.length, E * r.count]
                    for k, r in enumerate(runs)
                ], dtype=torch.int64)
                for layer in range(self.num_layers)
            ]
            for b in range(2)
        ]
        assert all(r.zero or w == r.count * r.stride for r, w in zip(runs, wide)), (runs, wide)

    def _shard_copy(self, dst: torch.Tensor, layer_id: int, dst_ids: torch.Tensor, src_ids: torch.Tensor, num: torch.Tensor) -> None:
        from freetoken.kernel.triton.shard_copy import shard_copy

        shard_copy(dst, self._shard_src[layer_id], self._shard_runs, dst_ids, src_ids, num, word=self._shard_word)

    def validate_rebuild(self, cache_size: int, pool_sizes: list[int] | None = None) -> None:
        """Pure geometry validation of a rebuild target (no GPU side effects).

        Raises ``ValueError`` if ``cache_size`` is below the ``num_experts`` floor or
        a pool is above the expert kernel's slot cap, or the bank byte segments cannot stage one layer. Called by :meth:`rebuild` and by the engine's
        pre-teardown check, so an invalid target rejects with the old cache intact
        (no destructive free first).
        """
        if cache_size < self.num_experts:
            raise ValueError(f"cache_size {cache_size} < num_experts {self.num_experts}")
        # decode kernels see one pool's slots, so the cap applies per pool
        largest = cache_size if pool_sizes is None else max(pool_sizes)
        what = f"moe_cache_size={cache_size}" if largest == cache_size else f"a MoE slot pool of {largest} slots"
        if getattr(self, "pool", None) is not None and cache_size < 2 * self.num_experts:  # __post_init__ validates before set_pool
            raise ValueError(
                f"cache_size {cache_size} < 2 x num_experts {2 * self.num_experts}: under the NVMe expert tier "
                "prefill runs through the overlap double buffer, which needs that many slots"
            )
        if self.cache_policy == "lrfu" and largest > LRFU_MAX_CACHE_SIZE:
            raise ValueError(
                f"{what} exceeds the lrfu policy's slot limit of "
                f"{LRFU_MAX_CACHE_SIZE} (its admission kernel scans the cache in registers); "
                "reduce moe_cache_size or use --moe-cache-policy lru"
            )
        if self.max_slots is not None and largest > self.max_slots:
            raise ValueError(
                f"{what} exceeds the expert kernel's slot limit of {self.max_slots}; "
                f"pass --moe-cache-size {self.max_slots} or less, or let the default kernel serve the experts"
            )
        if self.layout is None and self.quant_format == "nvfp4_marlin" and largest > MARLIN_MAX_CACHE_SIZE:
            raise ValueError(
                f"{what} exceeds the marlin backend's slot limit of "
                f"{MARLIN_MAX_CACHE_SIZE} (vLLM moe_align_block_size caps padded experts at "
                "1024); reduce moe_cache_size or force --quant-backend moe.nvfp4=triton"
            )
        if self._raw_banks and pool_sizes is not None:
            for k, stage in enumerate(self._stage_bytes):
                if self._bank_bytes(k, pool_sizes) < stage:
                    raise ValueError(f"moe_cache_size={cache_size} cannot stage one whole layer of experts")

    def rebuild(self, cache_size: int, pool_sizes: list[int] | None = None) -> None:
        """Resize the GPU slot cache + bookkeeping to ``cache_size`` IN PLACE.

        Keeps the CPU/pinned ``bank_sources`` and the GPU-resident alphas; never
        reloads banks. Tears down prefill-overlap buffers first (their views alias
        the old ``bank_caches``), frees the old GPU tensors, then reallocates. Slots
        cold-start after rebuild. Object identity is preserved so attached layers and
        ``Engine.moe_offload_cache`` stay valid.
        """
        assert self.bank_sources or self.pool is not None, "set_bank_sources or set_pool must run before rebuild"
        sizes = [cache_size] if pool_sizes is None else list(pool_sizes)
        assert len(sizes) == len(self.pool_sizes) and sum(sizes) == cache_size and min(sizes) > 0, (sizes, cache_size)
        self.validate_rebuild(cache_size, sizes)
        # 1. Tear down prefill-overlap (its buffer views alias the old bank_caches).
        self.prefill_copy_stream = None
        self.prefill_begin_event = None
        self.prefill_ready_events = []
        self.prefill_release_events = []
        self._prefill_buffer_layer = [None, None]
        self._prefill_buffer_released = [True, True]
        self._prefill_buffer_has_release_event = [False, False]
        # 2. Drop old GPU tensors (free-before-alloc).
        self.banks = []
        self.bank_caches = {}
        self._pool_bank_views = []
        self._stage_views = []
        self._stage_tails = []
        self.cache_size = cache_size
        self.pool_sizes = sizes
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
            torch.cuda.empty_cache()
        # 3. Reallocate the slot cache from the retained host sources.
        self._alloc_banks()
        if self.pool is not None:
            plan_slots = max(self.num_experts, cache_size)
            # plan-shaped report and mailboxes follow the new slot count; the coordinator restarts
            self.pool.resize_plan(plan_slots)
            self.pool_state = self.pool.state
            if self.disk_service is not None:
                from freetoken.moe.expert_pool import DiskService

                self.disk_service.quiesce()
                self.disk_service = DiskService(self.pool, self, self.num_layers, plan_slots)
        # 4. Reallocate cache_size-shaped bookkeeping; reset the slot map (cold start).
        self.slot_for_id.fill_(-1)
        self.id_of_slot = torch.full((cache_size,), -1, dtype=torch.int32, device=self.device)
        self.usage = torch.zeros((cache_size,), dtype=torch.int64, device=self.device)
        self._slice_pools()
        self._build_copy_plan()  # slot caches were reallocated -> refresh fused-copy addrs
        plan_slots = max(self.num_experts, cache_size)
        self.evict_slots = torch.empty((plan_slots,), dtype=torch.int32, device=self.device)
        self.src_indices = torch.empty((plan_slots,), dtype=torch.int32, device=self.device)
        self.step.zero_()
        self.active_mask.zero_()
        self.num_indices.zero_()
        self.num_missing_full.zero_()
        self.expert_recency.fill_(-1)
        # lrfu counters (expert_freq, layer_calls) are workload knowledge, not slot state: kept
        self.stat_missing.zero_()
        self.stat_active.zero_()
        self.stat_calls.zero_()
        self.stat_fetched.zero_()
        self.stat_missing_layer.zero_()
        # a rebuild is a cold start for the cache; carrying pre-rebuild hit/miss counts over would skew every post-rebuild stats report
        self._last_log_rows = None
        self.lru_stats.zero_()
        if self.pool is not None:
            self.pool.reset_stats()
        self.stat_active_layer.zero_()
        self.stat_fetched_layer.zero_()
        self.stat_steps_layer.zero_()
        self.decode_freq.zero_()
        self.prefill_hit_rows = 0
        self.prefill_total_rows = 0
        self._hit_d2d_fallback_logged = False  # geometry changed; re-log if still unusable
        # 5. Re-evaluate prefill overlap against the new size.
        if self.prefill_overlap and not self._stage_fits(2):
            logger.warning(
                f"Disabling MoE prefill overlap on rebuild: cache_size {cache_size} "
                f"cannot hold two whole layers of experts (2*num_experts {2 * self.num_experts} slots of one layout)."
            )
            self.prefill_overlap = False
        if self.prefill_overlap:
            self._init_prefill_overlap_buffers()

    def set_alphas(
        self, gate_up_alpha: torch.Tensor | None, down_alpha: torch.Tensor | None
    ) -> None:
        """Attach the marlin/b12x per-expert global scales (``[L*E]``, GPU resident).

        These are kernel-preprocessed scalars, far too small to bother offloading;
        the forward path looks them up per slot with :meth:`alphas_for_slots` /
        :meth:`alphas_for_layer` (pure device-side lookups, CUDA-graph safe).
        ``(None, None)`` is a no-op so callers can pass a format's (possibly
        absent) alphas through unconditionally.
        """
        if gate_up_alpha is None and down_alpha is None:
            return
        assert gate_up_alpha is not None and down_alpha is not None
        total = self.num_layers * self.num_experts
        assert gate_up_alpha.shape == down_alpha.shape == (total,)
        self.gate_up_alpha = gate_up_alpha.to(self.device)
        self.down_alpha = down_alpha.to(self.device)

    def set_cpu_executor(self, executor) -> None:
        """Attach the CPU MoE executor (``decode_target`` in {"cpu", "hybrid"}).

        The executor owns the persistent worker pool, the pinned activation/result
        IO buffers, and the ``cudaLaunchHostFunc`` submit/sync plumbing. It reads
        experts straight from this cache's host ``bank_sources`` (no extra copy).
        """
        assert self.decode_target in ("cpu", "hybrid"), (
            "set_cpu_executor requires decode_target in {'cpu','hybrid'}"
        )
        self.cpu_executor = executor

    def is_cpu_layer(self, layer_id: int) -> bool:
        """Whether ``layer_id`` decodes on the CPU executor (vs the GPU offload path)."""
        return layer_id in self.cpu_layer_ids and layer_id not in self.locked_hybrid

    def is_unpinned_layer(self, layer_id: int) -> bool:
        """Whether ``layer_id``'s host banks have no device address (LOCKED/PAGEABLE): the GPU slot-gather paths cannot serve it.
        ``copy_missing`` takes the whole-layer pageable branch, which presumes materialize's position == expert id; a locked_hybrid layer's decode fetches go through ``locked_fetch`` instead."""
        return layer_id in self._unpinned_layers

    def alphas_for_slots(self, layer_id: int) -> tuple[torch.Tensor, torch.Tensor] | None:
        """Per-slot global scales for a decode call, or ``None`` when the format
        keeps no GPU-resident alphas (bf16 / triton-nvfp4). Slots of other layers
        yield garbage values, but only slots routed to -- and those belong to
        ``layer_id`` -- are ever read by the grouped GEMM."""
        if self.gate_up_alpha is None:
            return None
        id_of_slot, _ = self.slot_pool_state(layer_id)
        idx = layer_id * self.num_experts + (
            id_of_slot.clamp(min=0).long() % self.num_experts
        )
        return self.gate_up_alpha[idx], self.down_alpha[idx]

    def alphas_for_layer(self, layer_id: int) -> tuple[torch.Tensor, torch.Tensor] | None:
        """Global scales for a full-layer prefill (overlap or materialize), where
        position == expert id (contiguous slices, no gather); ``None`` when the
        format keeps no GPU-resident alphas."""
        if self.gate_up_alpha is None:
            return None
        lo = layer_id * self.num_experts
        hi = lo + self.num_experts
        return self.gate_up_alpha[lo:hi], self.down_alpha[lo:hi]

    def _init_prefill_overlap_buffers(self) -> None:
        assert self.banks, "set_bank_sources must register the banks first"
        self._prefill_buffer_layer = [None, None]
        self._prefill_buffer_released = [True, True]
        self._prefill_buffer_has_release_event = [False, False]
        # the double buffers are the staging views (_slice_pools), on top of the first pools' slots
        if self.device.type == "cuda":
            self.prefill_copy_stream = torch.cuda.Stream(device=self.device)
            self.prefill_ready_events = [torch.cuda.Event() for _ in range(2)]
            self.prefill_release_events = [torch.cuda.Event() for _ in range(2)]
            self.prefill_begin_event = torch.cuda.Event()
        if self.prefill_hit_d2d and self.device.type == "cuda":
            self._prefill_slot_snapshot = torch.empty(
                (self.num_layers, self.num_experts), dtype=torch.int32, pin_memory=True
            )
            self._prefill_snapshot_np = self._prefill_slot_snapshot.numpy()
            self._prefill_hit_dst = torch.empty(
                (self.num_experts,), dtype=torch.int32, device=self.device
            )
            self._prefill_hit_src = torch.empty(
                (self.num_experts,), dtype=torch.int32, device=self.device
            )
            self._prefill_hit_num = torch.zeros((1,), dtype=torch.int64, device=self.device)

    def _invalidate_prefill_buffer(self, buffer_id: int, layer_id: int) -> None:
        """Take buffer ``buffer_id``'s slots for staging ``layer_id``."""
        slots = self._inval[buffer_id]
        old_ids = self.id_of_slot[slots]
        self.slot_for_id.view(-1)[old_ids[old_ids >= 0].long()] = -1
        self.id_of_slot[slots] = -1
        # usage=0 makes these slots the oldest, so the argmin(usage) victim selection in
        # ensure_experts evicts them first.
        self.usage[slots] = 0
        self._stage_dirty[buffer_id] = True
        # the pad may hold rows of a wider layout or of a pool
        for tail in self._stage_tails[self.layer_layout[layer_id]][buffer_id]:
            tail.zero_()

    def prefill_step(self, layer_id: int) -> int:
        """Start a prefill MoE call of ``layer_id`` and return its step in the forward (its index in ``layer_order``,
        else the layer id); the forward's first call begins the prefill."""
        if self.layer_order is None:
            step = layer_id
        else:
            if layer_id == self.layer_order[0]:
                self._prefill_step = 0
            step = self._prefill_step
            assert self.layer_order[step] == layer_id, f"MoE layer {layer_id} ran out of its order at step {step}"
        if step == 0:
            self.begin_prefill()
        return step

    def next_prefill_layer(self, step: int) -> int:
        """The MoE layer of the call after ``step`` (``num_layers`` after the forward's last)."""
        if self.layer_order is None:
            return step + 1
        return self.layer_order[step + 1] if step + 1 < len(self.layer_order) else self.num_layers

    def begin_prefill(self) -> None:
        if not self.prefill_overlap:
            return
        self._prefill_buffer_layer = [None, None]
        self._prefill_buffer_released = [True, True]
        if self.prefill_copy_stream is not None:
            # Fence this prefill's copy-stream work behind everything already enqueued
            # on the compute stream. The release/ready events only order against the
            # *previous prefill*; under overlap scheduling a new prefill can be enqueued
            # while the preceding decode batch is still running, and that decode may
            # have loaded experts into the slots the buffers borrow -- without this
            # fence the first prefetch would stomp bytes a running GEMM is reading.
            self.prefill_begin_event.record(torch.cuda.current_stream(self.device))
            self.prefill_copy_stream.wait_event(self.prefill_begin_event)
        self._prefill_hit_d2d_active = self.prefill_hit_d2d and self._hit_d2d_usable()
        if self._prefill_hit_d2d_active:
            # The copy stream is fenced behind the previous decode, so the snapshot
            # observes its final slot map; one host sync per chunk, then per-layer
            # classification is pure host math.
            with torch.cuda.stream(self.prefill_copy_stream):
                self._prefill_slot_snapshot.copy_(self.slot_for_id, non_blocking=True)
            self.prefill_copy_stream.synchronize()

    def prefetch_prefill_layer(self, layer_id: int, step: int | None = None) -> None:
        """Stage ``layer_id`` in the overlap buffer of ``step`` (``prefill_step``; the layer id by default)."""
        if not self.prefill_overlap or layer_id >= self.num_layers:
            return
        if layer_id < 0:
            raise ValueError(f"Invalid prefill layer id: {layer_id}")

        assert self.banks and self._stage_views

        buffer_id = (layer_id if step is None else step) % 2
        if self._prefill_buffer_layer[buffer_id] == layer_id:
            return
        if self._prefill_buffer_layer[buffer_id] is not None:
            assert self._prefill_buffer_released[buffer_id], (
                "Prefill overlap buffer is being reused before release"
            )

        def copy() -> None:
            self._invalidate_prefill_buffer(buffer_id, layer_id)
            if self.codec is not None:
                # decoded on SMs beside the prefill GEMMs, where the plain copy used the DMA engine
                self.copy_rows(layer_id, self._codec_full_dst[buffer_id], self._codec_full_src,
                               self._codec_full_num, max_blocks=self.codec_prefill_blocks)
                return
            if self.source_runs is not None:
                from freetoken.kernel.triton.shard_copy import memcpy2d

                memcpy2d(self._shard_layer_desc[buffer_id][layer_id], torch.cuda.current_stream(self.device).cuda_stream)
                return
            for (per_layer, _), view in zip(self.banks, self.stage_views(layer_id, buffer_id)):
                view.copy_(per_layer[layer_id], non_blocking=True)

        if self.pool is not None:
            self._prefetch_from_pool(layer_id, buffer_id)
        elif self._prefill_hit_d2d_active:
            self._prefetch_split(layer_id, buffer_id)
        elif self.prefill_copy_stream is None:
            copy()
        else:
            with torch.cuda.stream(self.prefill_copy_stream):
                if self._prefill_buffer_has_release_event[buffer_id]:
                    self.prefill_copy_stream.wait_event(self.prefill_release_events[buffer_id])
                copy()
                self.prefill_ready_events[buffer_id].record(self.prefill_copy_stream)

        self._prefill_buffer_layer[buffer_id] = layer_id
        self._prefill_buffer_released[buffer_id] = False

    def _hit_d2d_usable(self) -> bool:
        """Whether the hit-D2D split can serve this prefill; logs the first fallback.

        The flag is an auto-fallback optional: any unusable condition must degrade
        to the legacy full-layer copy AND say so once in the server log, so a
        configuration that silently runs the legacy path is visible.
        """
        from freetoken.kernel.fast_index_copy import _skip_fast_index_copy_enabled

        if self.pool is not None:
            reason = "the NVMe expert tier gathers prefill layers from the pool and staging"
        elif self._prefill_slot_snapshot is None or self.prefill_copy_stream is None:
            reason = "prefill overlap buffers are not initialized for this device"
        elif _skip_fast_index_copy_enabled():
            reason = "FREETOKEN_SKIP_FAST_INDEX_COPY is set (the hit gather would be a no-op)"
        elif not self._copy_fused_ok:
            reason = "the fused copy plan is unavailable (bank alignment or FREETOKEN_FUSED_COPY=0)"
        elif all(stable >= s for stable, s in zip(self._pool_stable_from, self.pool_sizes)):
            reason = (
                f"cache_size {self.cache_size} leaves no hit region "
                f"(every slot lies under the prefill staging buffers of {2 * self.num_experts} experts)"
            )
        elif not self._resolve_batch_memcpy():
            reason = "batch memcpy is unavailable"  # resolve logged the specifics
        else:
            return True
        if not self._hit_d2d_fallback_logged:
            logger.warning(
                f"MoE prefill hit-D2D requested but unavailable ({reason}); "
                "falling back to full-layer copies"
            )
            self._hit_d2d_fallback_logged = True
        return False

    def _resolve_batch_memcpy(self) -> bool:
        if self._batch_memcpy is None:
            try:
                from freetoken.kernel.batch_memcpy import load_batch_memcpy

                self._batch_memcpy = load_batch_memcpy()
            except Exception as exc:  # noqa: BLE001 -- any build/runtime gap => legacy path
                logger.warning(f"MoE prefill hit-D2D disabled ({exc}); using full-layer copies")
                self._batch_memcpy = False
        return self._batch_memcpy is not False

    def _prefetch_split(self, layer_id: int, buffer_id: int) -> None:
        """Hit/miss-split prefetch of one expert layer into the double buffer.

        Resident experts are gathered cache -> buffer on the CURRENT stream, fully
        device-side: a one-launch compaction reads the LIVE slot_for_id row into
        fixed-shape gather indices (no host round trip), then fast_index_copy_multi
        moves the rows. Serializing the gather before this layer's GEMMs costs its
        plain duration instead of nondeterministic SM contention. Misses cross
        PCIe as ONE batch memcpy of coalesced expert-id runs on the copy
        stream, under the existing release/ready event discipline; its host-built
        run list comes from the begin-of-chunk snapshot because the batch API
        takes HOST pointer arrays. Live-vs-snapshot cannot disagree: the only
        chunk-internal writer (buffer invalidation) rewrites slots already below
        the pool's staging threshold, and those slots (and -1) are misses on both sides
        -- the buffers own those slots, so their bytes are volatile within the
        chunk. Hit and miss row sets are disjoint, so the streams need no
        ordering against each other.
        """
        import numpy as np

        from freetoken.kernel.fast_index_copy import fast_index_copy_multi_jit
        from freetoken.moe.offload_kernels import prefill_hit_compact

        E = self.num_experts
        layout = self.layer_layout[layer_id]
        pool = self.pool_of_layer[layer_id]
        snap = self._prefill_snapshot_np[layer_id]
        hit_mask = snap >= self._pool_stable_from[pool]
        self.prefill_hit_rows += int(hit_mask.sum())
        self.prefill_total_rows += E
        if self._gather_feat_bytes[layout] is not None:
            prefill_hit_compact(self, layer_id)
            # blocks_per_bank=64 vs the PCIe-tuned default of 8: HBM D2D needs the
            # wider grid (~22 GB/s per 1024-thread block on H100).
            fast_index_copy_multi_jit(
                self._gather_stage_ptrs[layout][buffer_id],
                self._gather_pool_ptrs[pool],
                self._gather_feat_bytes[layout],
                self._prefill_hit_dst,
                self._prefill_hit_src,
                self._prefill_hit_num,
                blocks_per_bank=64,
            )
        miss = np.nonzero(~hit_mask)[0]
        with torch.cuda.stream(self.prefill_copy_stream):
            if self._prefill_buffer_has_release_event[buffer_id]:
                self.prefill_copy_stream.wait_event(self.prefill_release_events[buffer_id])
            self._invalidate_prefill_buffer(buffer_id, layer_id)
            if miss.size:
                run_starts = np.concatenate(([0], np.nonzero(np.diff(miss) != 1)[0] + 1))
                starts = miss[run_starts]
                lengths = np.diff(np.concatenate((run_starts, [miss.size])))
            dst, src, nbytes = [], [], []
            for b, feat in enumerate(self._row_bytes[layout]):
                stage = self._copy_dst_ptrs_host[b] + buffer_id * self._stage_bytes[b]
                if feat == 0 or self.bank_schema[b] in self._coded_names:
                    continue
                if feat < _SMALL_BANK_FEAT_BYTES:
                    # Whole layer as one entry, EVEN with zero misses: it keeps every
                    # batch entry above the driver's async floor and covers the hit
                    # rows the gather skips for these banks.
                    dst.append(stage)
                    src.append(self._copy_src_ptrs_host[layer_id][b])
                    nbytes.append(E * feat)
                elif miss.size:
                    dst.extend(stage + starts * feat)
                    src.extend(self._copy_src_ptrs_host[layer_id][b] + starts * feat)
                    nbytes.extend(lengths * feat)
            if dst:
                self._batch_memcpy(
                    torch.tensor(dst, dtype=torch.int64),
                    torch.tensor(src, dtype=torch.int64),
                    torch.tensor(nbytes, dtype=torch.int64),
                    torch.cuda.current_stream(self.device).cuda_stream,
                )
            if self.codec is not None and miss.size:
                # the batch above carried the raw banks; the coded banks' misses decode here. The
                # caching host allocator keeps each pinned index buffer until its copy has run.
                idx = [torch.from_numpy(a).pin_memory().to(self.device, non_blocking=True) for a in (
                    (buffer_id * E + miss).astype(np.int32), miss.astype(np.int32), np.array([miss.size], dtype=np.int64))]
                self.copy_rows(layer_id, *idx, max_blocks=self.codec_prefill_blocks, coded_only=True)
            self.prefill_ready_events[buffer_id].record(self.prefill_copy_stream)

    def _prefetch_from_pool(self, layer_id: int, buffer_id: int) -> None:
        """NVMe tier prefill: the layer's pooled experts gather from their pool rows, the rest
        from the staging bank the stager fills one layer ahead. Both are fused gathers from
        pinned host memory on the copy stream; the staging gather waits on the stager's flag
        with a stream memop first. Prefill is not captured, so the index tensors are built on
        the host per layer."""
        from freetoken.kernel import _row_store
        from freetoken.kernel.fast_index_copy import fast_index_copy_multi_jit

        stager = self.prefill_stager
        stager.check()
        E = self.num_experts
        prev = stager.free_events[buffer_id]
        if prev is not None:
            prev.synchronize()  # this slot's previous gather has read its indices and staging bank
        pooled, pool_rows, disk = stager.plan(layer_id, buffer_id)
        stager.submit(layer_id, buffer_id, disk, prev)
        hdst, hsrc, hdst2, hsrc2 = self._stage_host[buffer_id]
        ddst, dsrc, ddst2, dsrc2 = self._stage_dev[buffer_id]
        dnum, dnum2 = self._stage_num[buffer_id]
        with torch.cuda.stream(self.prefill_copy_stream):
            if self._prefill_buffer_has_release_event[buffer_id]:
                self.prefill_copy_stream.wait_event(self.prefill_release_events[buffer_id])
            self._invalidate_prefill_buffer(buffer_id, layer_id)
            stream = self.prefill_copy_stream.cuda_stream
            if pooled:
                n = len(pooled)
                hdst[:n].copy_(torch.tensor([buffer_id * E + e for e in pooled], dtype=torch.int32))
                hsrc[:n].copy_(torch.tensor(pool_rows, dtype=torch.int32))
                ddst[:n].copy_(hdst[:n], non_blocking=True)
                dsrc[:n].copy_(hsrc[:n], non_blocking=True)
                dnum.fill_(n)
                fast_index_copy_multi_jit(self._copy_dst_ptrs, self._copy_src_pool, self._copy_feat_bytes, ddst, dsrc, dnum)
            # the stager lands disk rows at their expert positions in staging[buffer]
            _row_store.memop_wait_reset(stream, stager.wait_addr(buffer_id))
            if disk:
                n = len(disk)
                hdst2[:n].copy_(torch.tensor([buffer_id * E + e for e in disk], dtype=torch.int32))
                hsrc2[:n].copy_(torch.tensor(disk, dtype=torch.int32))
                ddst2[:n].copy_(hdst2[:n], non_blocking=True)
                dsrc2[:n].copy_(hsrc2[:n], non_blocking=True)
                dnum2.fill_(n)
                fast_index_copy_multi_jit(self._copy_dst_ptrs, self._staging_src_ptrs[buffer_id], self._copy_feat_bytes, ddst2, dsrc2, dnum2)
            ev = torch.cuda.Event()
            ev.record(self.prefill_copy_stream)
            stager.free_events[buffer_id] = ev  # the stager must not refill this bank before the gather read it
            self.pool.prefill_gathered(buffer_id, ev)  # and the coordinator must not reuse its pool rows
            self.prefill_ready_events[buffer_id].record(self.prefill_copy_stream)
        self.prefill_total_rows += E

    def wait_prefill_layer(self, layer_id: int, step: int | None = None) -> tuple[torch.Tensor, ...]:
        """Full-layer ``[num_experts, ...]`` bank views for ``layer_id``, one per
        registered bank in registration order: bf16 ``(gate_up, down)``; nvfp4
        marlin/b12x ``(gate_up_packed, gate_up_scale, down_packed, down_scale)``;
        nvfp4 native adds the two global banks after each scale bank."""
        assert self.prefill_overlap
        assert self._stage_views
        self.prefetch_prefill_layer(layer_id, step)
        buffer_id = (layer_id if step is None else step) % 2
        assert self._prefill_buffer_layer[buffer_id] == layer_id
        if self.prefill_ready_events:
            torch.cuda.current_stream(self.device).wait_event(self.prefill_ready_events[buffer_id])
        return self.stage_views(layer_id, buffer_id)

    def release_prefill_layer(self, layer_id: int, step: int | None = None) -> None:
        if step is None:
            step = layer_id
        last = step == (len(self.layer_order) if self.layer_order is not None else self.num_layers) - 1
        if self.layer_order is not None:
            self._prefill_step = 0 if last else step + 1
        if last:
            # the staged slots were invalidated and nothing registers them within the forward, so their bytes are free to clear
            for b in range(2):
                if self._stage_dirty[b]:
                    # staged rows left there may be shifted or of another quant, and kernels still read them: MMQ past a slot's last row, weight-0 routes on slot 0
                    for (_, cache), stage in zip(self.banks, self._stage_bytes):
                        cache.view(-1).view(torch.uint8)[b * stage : (b + 1) * stage].zero_()
                    self._stage_dirty[b] = False
        if not self.prefill_overlap:
            return
        buffer_id = step % 2
        if self._prefill_buffer_layer[buffer_id] != layer_id:
            return
        if self.prefill_release_events:
            self.prefill_release_events[buffer_id].record(torch.cuda.current_stream(self.device))
            self._prefill_buffer_has_release_event[buffer_id] = True
        self._prefill_buffer_released[buffer_id] = True

    def ensure_experts(self, layer_id: int, expert_ids: torch.Tensor) -> None:
        from freetoken.moe.offload_kernels import ensure_experts

        if self.collect_decode_freq:
            # ``expert_ids`` still holds raw expert ids here (the kernel rewrites them to
            # slot ids in place), so snapshot the routing histogram before that happens.
            ids = expert_ids.reshape(-1).long()
            self.decode_freq[layer_id].scatter_add_(0, ids, torch.ones_like(ids))
        self._pending_src_layer = layer_id
        self._pending_whole_layer = False
        ensure_experts(self, layer_id, expert_ids)

    def ensure_experts_hybrid(
        self, layer_id: int, expert_ids: torch.Tensor, weights: torch.Tensor | None = None, clamp: bool = False
    ) -> HybridRoutes | None:
        """Capped-fetch LRU for the hybrid backend.

        Like :meth:`ensure_experts` but assigns slots to (and schedules copies for) at
        most ``hybrid_max_fetch`` -- or ``~hybrid_fetch_fraction * misses`` when the
        fraction is set -- of this step's missing experts; the overflow misses are
        left non-resident and ``expert_ids`` is rewritten to their cache slot (hit or
        freshly fetched) or ``-1`` (overflow -> compute on the CPU). ``num_indices`` holds
        the capped fetch count (for ``copy_missing``); ``num_missing_full`` the pre-cap
        miss count (for stats). All device-side / fixed-shape, so it is CUDA-graph safe.
        Returns the routes split between GPU and CPU (:class:`freetoken.moe.offload_kernels.HybridRoutes`)."""
        from freetoken.moe.offload_kernels import ensure_experts_hybrid

        if self.collect_decode_freq:
            ids = expert_ids.reshape(-1).long()
            self.decode_freq[layer_id].scatter_add_(0, ids, torch.ones_like(ids))
        self._pending_src_layer = layer_id
        self._pending_whole_layer = False
        fraction = self.hybrid_fetch_fraction[layer_id] if self.hybrid_fetch_fraction is not None else 0.0
        max_fetch, cap = self.hybrid_max_fetch, None
        if layer_id in self.locked_hybrid:
            # a locked layer fetches through the staging, so at most its rows per step
            (max_fetch, fraction), cap = self.locked_fetch.plan[layer_id], self.locked_fetch.max_fetch
        self._pending_fetch_cap = cap
        if weights is None and not expert_ids.is_cuda:
            from freetoken.moe.offload_kernels import _ensure_experts_hybrid_cpu

            _ensure_experts_hybrid_cpu(self, layer_id, expert_ids, max_fetch, round(fraction * (1 << 16)))
            return None
        assert weights is not None
        return ensure_experts_hybrid(self, layer_id, expert_ids, weights, max_fetch, fraction, clamp, cap)

    def materialize_layer(self, layer_id: int) -> None:
        from freetoken.moe.offload_kernels import materialize_layer

        self._pending_src_layer = layer_id
        self._pending_whole_layer = True
        materialize_layer(self, layer_id)

    def reset(self) -> None:
        from freetoken.moe.offload_kernels import reset_cache

        reset_cache(self)
        if self.prefetcher is not None:
            self.prefetcher.reset_stats()  # warm-up and capture forwards are not decode traffic
        if self.forecaster is not None:
            self.forecaster.reset()  # capture dummies and warm-up prompts are no request's history
        # Per-expert recency is not cache_size-shaped, so reset_cache leaves it alone; wipe
        # it here so a new sequence starts with cold hybrid fetch priorities.
        self.expert_recency.fill_(-1)
        if self.cache_policy == "lrfu":
            self.expert_freq.zero_()
            self.layer_calls.zero_()

    def reset_stats(self) -> None:
        self.prefill_hit_rows = 0
        self.prefill_total_rows = 0
        self._last_log_rows = None
        self.lru_stats.zero_()
        if self.pool is not None:
            self.pool.reset_stats()
        self.stat_missing.zero_()
        self.stat_active.zero_()
        self.stat_calls.zero_()
        self.stat_fetched.zero_()
        self.stat_missing_layer.zero_()
        self.stat_active_layer.zero_()
        self.stat_fetched_layer.zero_()
        self.stat_steps_layer.zero_()

    def record_decode_stats(self, layer_id: int) -> None:
        """No-op: ``ensure_experts`` accumulates into ``lru_stats`` inside its own launch.

        Kept so the hybrid and non-hybrid call sites stay symmetric. The previous version
        was eight torch ops per layer per step, all captured into the decode graph.
        """

    def record_decode_stats_hybrid(self, layer_id: int) -> None:
        """Hybrid stats: full miss count (pre-cap), the PCIe-fetched count (capped), and
        the active count. The CPU computes (missing - fetched) experts. Device-side;
        accumulates both the scalar totals and the per-layer breakdown."""
        assert 0 <= layer_id < self.num_layers, f"layer_id {layer_id} out of range [0, {self.num_layers})"
        if self.device.type == "cuda":  # stats already fused into the GPU kernel
            return
        missing = self.num_missing_full.sum()
        fetched = self.num_indices.sum()
        active = self.active_mask.sum()
        self.stat_missing += missing
        self.stat_fetched += fetched
        self.stat_active += active
        self.stat_calls += 1
        self.stat_missing_layer[layer_id] += missing
        self.stat_fetched_layer[layer_id] += fetched
        self.stat_active_layer[layer_id] += active
        self.stat_steps_layer[layer_id] += 1

    def decode_stat_totals(self) -> tuple[int, int, int]:
        """Cumulative ``(calls, active, missing)`` since the last ``reset_stats``, as ints.

        One device read, meant for the end of a request rather than the per-step loop. The
        two decode targets keep their counters in different tensors: the GPU-target admission
        kernel (flashlib's lru_ensure or the lrfu kernel) accumulates ``lru_stats``, the hybrid
        kernel the ``stat_*`` scalars."""
        if self.decode_target == "hybrid":
            missing, _, active, calls = self.hybrid_stats[0].tolist()
            return calls, active, missing
        totals = self.lru_stats.sum(0).tolist()
        return totals[Stat.CALLS], totals[Stat.ACTIVE], totals[Stat.MISS]

    def decode_miss_stats(self) -> dict:
        calls, active, missing = self.decode_stat_totals()
        fetched = int(self.stat_fetched.item())
        return {
            "layer_calls": calls,
            "active_per_layer": (active / calls) if calls else 0.0,
            "missing_per_layer": (missing / calls) if calls else 0.0,
            "miss_rate": (missing / active) if active else 0.0,
            # hybrid: how the misses split between PCIe fetch (GPU) and CPU compute.
            "fetched_per_layer": (fetched / calls) if calls else 0.0,
            "cpu_per_layer": ((missing - fetched) / calls) if calls else 0.0,
            "fetch_rate": (fetched / missing) if missing else 0.0,
            # prefill hit-D2D split: expert rows served from the cache (D2D) vs all
            # rows prefetched into the double buffer since the last reset.
            "prefill_hit_rows": self.prefill_hit_rows,
            "prefill_rows": self.prefill_total_rows,
        }

    def decode_stats_line(self) -> str | None:
        """Decode stats since the last call by layer group (pinned, locked with slots, CPU-only), as one log line."""
        if self.decode_target == "hybrid":
            rows = torch.stack([self.stat_steps_layer, self.stat_active_layer, self.stat_missing_layer, self.stat_fetched_layer], 1).tolist()
        else:
            # offload copies every miss
            cols = self.lru_stats.t()
            rows = torch.stack([cols[Stat.CALLS], cols[Stat.ACTIVE], cols[Stat.MISS], cols[Stat.MISS]], 1).tolist()
        # Completion messages carry cumulative totals. Log only the new activity
        # without resetting those totals or the independently sampled disk tier.
        previous = self._last_log_rows
        self._last_log_rows = rows
        if previous is not None:
            rows = [[value - old for value, old in zip(now, then)] for now, then in zip(rows, previous)]
        groups = (("pinned", [l for l in range(self.num_layers) if l not in self.cpu_layer_ids]), ("locked", sorted(self.locked_hybrid)))
        parts = []
        for name, layers in groups:
            steps, active, missing, fetched = (sum(rows[l][k] for l in layers) for k in range(4))
            if steps and active:
                parts.append(
                    f"{name} {_layers(len(layers))}: hit {1 - missing / active:.1%}, per layer-step "
                    f"miss {missing / steps:.2f} fetch {fetched / steps:.2f} cpu {(missing - fetched) / steps:.2f}"
                )
        cpu_only = self.cpu_layer_ids - self.locked_hybrid
        if cpu_only:
            parts.append(f"cpu-only {_layers(len(cpu_only))}")
        return "MoE decode, " + "; ".join(parts) if parts else None

    def decode_miss_stats_per_layer(self) -> dict:
        """Per-MoE-layer realized decode stats for one (reset_stats-delimited) window.

        Requires ``collect_stats`` and the call sites passing ``layer_id``. Returns python
        lists indexed by MoE-layer id: missing/active experts per step and the realized
        miss_rate (missing/active) -- i.e. how cacheable each layer's routing actually was
        under the running LRU. Reads device tensors once (no per-step host sync)."""
        if self.decode_target == "hybrid":
            steps = self.stat_steps_layer.tolist()
            missing = self.stat_missing_layer.tolist()
            active = self.stat_active_layer.tolist()
        else:
            cols = self.lru_stats.t().tolist()
            active, missing, steps = cols[Stat.ACTIVE], cols[Stat.MISS], cols[Stat.CALLS]
        fetched = self.stat_fetched_layer.tolist()
        per_layer = []
        for L in range(self.num_layers):
            s, m, a, f = steps[L], missing[L], active[L], fetched[L]
            per_layer.append({
                "layer": L,
                "pool": self.pool_of_layer[L],
                "pool_slots": self.pool_slots(L),
                "steps": s,
                "active_per_step": (a / s) if s else 0.0,
                "missing_per_step": (m / s) if s else 0.0,
                "miss_rate": (m / a) if a else 0.0,
                "fetched_per_step": (f / s) if s else 0.0,
            })
        return {"per_layer": per_layer}

    def decode_routing_stats(self) -> dict:
        """Per-layer decode routing concentration, for cache-skew analysis.

        Uses the histogram from ``collect_decode_freq``. The ``oracle_hit`` is the best a
        per-layer LRU holding ``cache_size/num_layers`` slots could achieve on the observed
        (stationary) routing distribution -- i.e. an upper bound on hit rate that depends
        purely on how skewed routing is, independent of any LRU/LFU dynamics.
        """
        freq = self.decode_freq.float()
        total = freq.sum(dim=1)
        valid = total > 0
        if int(valid.sum()) == 0:
            return {}
        slots_per_layer = self.cache_size / self.num_layers
        C = max(1, int(round(slots_per_layer)))
        sorted_f, _ = torch.sort(freq, dim=1, descending=True)
        oracle_hit = (sorted_f[:, :C].sum(dim=1)[valid] / total[valid]).mean().item()
        ws = (freq > 0).sum(dim=1).float()
        cdf = torch.cumsum(sorted_f, dim=1) / total.clamp(min=1).unsqueeze(1)
        cover90 = ((cdf < 0.9).sum(dim=1).float() + 1)[valid]
        p = freq / total.clamp(min=1).unsqueeze(1)
        ent = -(p * p.clamp(min=1e-12).log()).sum(dim=1)[valid]
        norm_ent = (ent / torch.log(torch.tensor(float(self.num_experts)))).mean().item()
        return {
            "slots_per_layer": slots_per_layer,
            "working_set_mean": ws[valid].mean().item(),
            "working_set_max": int(ws[valid].max().item()),
            "experts_for_90pct": cover90.mean().item(),
            "oracle_hit_at_slots": oracle_hit,
            "norm_entropy": norm_ent,
        }

    def copy_missing(self) -> None:
        assert self.banks, "set_bank_sources must register the banks first"
        layer_id = self._pending_src_layer
        assert layer_id is not None, "no staged misses (ensure_experts/materialize_layer first)"
        if self.source_runs is not None:
            if self._pending_whole_layer:  # materialize: the whole layer into staging buffer 0, row == expert id
                from freetoken.kernel.triton.shard_copy import memcpy2d

                memcpy2d(self._shard_layer_desc[0][layer_id], torch.cuda.current_stream(self.device).cuda_stream)
                return
            self._shard_copy(self._shard_dst_pool[self.pool_of_layer[layer_id]], layer_id, self.evict_slots, self.src_indices, self.num_indices)
            return
        if layer_id in self._unpinned_layers:
            if not self._pending_whole_layer:
                if layer_id in self.locked_hybrid:
                    self.locked_fetch.copy(self, layer_id)
                    return
                raise RuntimeError(
                    f"layer {layer_id} is unpinned: its only copy is the whole-layer "
                    f"pageable materialize (position == expert id); ensure_experts's "
                    f"LRU slot remap cannot be honored without a device alias"
                )
            # the only copy a non-pinned layer ever needs is the non-overlap prefill materialize, which schedules the whole layer into staging buffer 0 with position == expert id -- a plain synchronous pageable H2D copy
            # never CUDA-graph captured: prefill is not captured, and decode of an unpinned layer routes to the CPU executor or, locked_hybrid, to the staged fetch above
            for (per_layer, _), view in zip(self.banks, self.stage_views(layer_id, 0)):
                view.copy_(per_layer[layer_id])
            return
        # materialize stages rows of staging buffer 0; ensure stages slots local to the layer's pool
        whole = self._pending_whole_layer
        if self._copy_fused_ok:
            # One launch copies the missing rows for every bank (instead of one launch per
            # bank). evict_slots/src_indices/num_indices are shared across banks;
            # src_indices holds layer-local expert rows, resolved against this layer's
            # source pointers (layer_id is a static int per captured graph node).
            if self.codec is not None or self.pool is not None:
                self.copy_rows(layer_id, self.evict_slots, self.src_indices, self.num_indices, blocks_per_bank=self._copy_blocks_per_bank)
                return
            from freetoken.kernel.fast_index_copy import fast_index_copy_multi_jit

            fast_index_copy_multi_jit(
                self._copy_dst_ptrs if whole else self._copy_dst_ptrs_pool[self.pool_of_layer[layer_id]],
                self._copy_src_ptrs[layer_id],
                self._copy_feat_bytes[self.layer_layout[layer_id]],
                self.evict_slots,
                self.src_indices,
                self.num_indices,
                blocks_per_bank=self._copy_blocks_per_bank,
            )
            return

        from freetoken.kernel import fast_index_copy_jit

        views = self.stage_views(layer_id, 0) if whole else self.pool_bank_views(layer_id)
        for (per_layer, _), cache in zip(self.banks, views):
            if cache.numel() == 0:
                continue
            fast_index_copy_jit(
                cache,
                self.evict_slots,
                per_layer[layer_id],
                self.src_indices,
                self.num_indices,
            )


def _layers(n: int) -> str:
    return f"{n} layer" if n == 1 else f"{n} layers"


def iter_offload_moe_layers(model) -> Iterator:
    from freetoken.layers import OffloadMoELayer, iter_moe_layers

    return (layer for layer in iter_moe_layers(model) if isinstance(layer, OffloadMoELayer))


def attach_offload_moe_cache(model, cache: OffloadMoeCache) -> list:
    layers = list(iter_offload_moe_layers(model))
    for layer in layers:
        layer.offload_cache = cache
    return layers
