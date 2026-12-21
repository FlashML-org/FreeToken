import os
from typing import TYPE_CHECKING, Iterator, Tuple

import torch
from freetoken.core import get_global_ctx
from freetoken.moe.trace import recorder as routing_trace_recorder
from freetoken.distributed import (
    SINGLE_GROUP,
    ParallelGroup,
    TorchDistributedImpl,
    get_tp_info,
    try_get_parallel,
)
from freetoken.moe import is_offload_moe_strategy
from freetoken.moe.fused import fused_topk
from freetoken.moe import split_check
from freetoken.moe.offload_cache import OffloadMoeCache

from .base import BaseOP
from .quantization import ExpertView, LayerKind, QuantConfig, quant_method_for

if TYPE_CHECKING:
    from freetoken.layers.quantization.moe.shard import Interval
    from freetoken.models.config import ModelConfig

# Router decision (topk_weights[float32], topk_ids[int32]) for models whose router
# is computed outside the MoE layer. Such models call ``routed_forward`` with a
# precomputed routing instead of going through the generic softmax+top-k path.
TopK = Tuple[torch.Tensor, torch.Tensor]

# Hybrid decode overlaps the CPU overflow GEMV behind the GPU PCIe fetch + GEMM by
# default. Set FREETOKEN_HYBRID_OVERLAP=0 to force the serial path (CPU sync before the
# GPU work) -- a measurement-only escape hatch to A/B the overlap benefit.
_HYBRID_OVERLAP = os.getenv("FREETOKEN_HYBRID_OVERLAP", "1") != "0"


class MoELayer(BaseOP):
    """Resident routed experts.

    The expert format comes from ``quant_method`` (declared by ``create_weights``, run by
    ``apply``); without a ``quant_config`` the experts are plain bf16. The gated activation is
    ``act(clamp(g, limit) * alpha) * (clamp(u) + beta)`` with ``interleaved`` gate|up rows
    for gpt-oss."""

    quant_layer_kind = LayerKind.MOE

    def __init__(
        self,
        num_experts: int,
        top_k: int,
        hidden_size: int,
        intermediate_size: int,
        renormalize: bool = True,
        activation: str = "silu",
        apply_router_weight_on_input: bool = False,
        allocate_experts: bool = True,
        *,
        alpha: float = 1.0,
        beta: float = 0.0,
        limit: float | None = None,
        interleaved: bool = False,
        has_bias: bool = False,
        layer_id: int | None = None,
        strategy: str = "resident",
        decode_target: str = "gpu",
        expert_shard: "Interval | tuple[int, int] | None" = None,
        group: "ParallelGroup | None" = None,
        quant_config: QuantConfig | None = None,
        prefix: str = "",
    ):
        super().__init__()

        self.num_experts = num_experts
        self.top_k = top_k
        self.hidden_size = hidden_size
        self.intermediate_size = intermediate_size

        state = try_get_parallel()
        if group is None:
            if state is not None:
                group = state.tp
            else:
                # Legacy fallback for standalone tests that monkeypatch layers.moe.get_tp_info directly.
                tp_info = get_tp_info()
                group = SINGLE_GROUP if tp_info.size == 1 else ParallelGroup(tp_info.rank, tp_info.size, impl=TorchDistributedImpl())
        self._group = group
        if expert_shard is None and state is not None:
            expert_shard = state.expert_shard
        # expert tensor parallelism: this rank computes expert_shard of every expert and the group sums them; the shard
        # is the kernels' whole local geometry, so they see a TP 1 layer of that width
        self.expert_shard: tuple[int, int] | None = None
        if expert_shard is not None:
            start, stop = expert_shard if isinstance(expert_shard, tuple) else (expert_shard.start, expert_shard.stop)
            if not 0 <= start < stop <= intermediate_size:
                raise ValueError(f"expert shard [{start}, {stop}) is outside [0, {intermediate_size})")
            self.expert_shard = (start, stop)
            self.tp_rank, self.tp_size = 0, 1
        else:
            self.tp_rank, self.tp_size = group.rank, group.size
        self.renormalize = renormalize
        self.activation = activation
        self.apply_router_weight_on_input = apply_router_weight_on_input
        self.alpha = alpha
        self.beta = beta
        self.limit = limit
        self.interleaved = interleaved
        self.has_bias = has_bias
        self.layer_id = layer_id
        self.strategy = strategy
        self.decode_target = decode_target
        self.prefix = prefix
        self.quant_method = quant_method_for(quant_config, self, prefix)
        if allocate_experts:
            self.quant_method.create_weights(self)

    def finalize(self) -> None:
        self.quant_method.finalize(self)

    def _check_routes(self, topk_ids: torch.Tensor, topk_weights: torch.Tensor) -> None:
        """FREETOKEN_CHECK_SPLIT_EXPERTS: ranks that split the experts must route alike (moe/split_check.py). Called where
        the routes enter the layer, so a subclass's own data path is covered too."""
        if self.expert_shard is not None:
            split_check.check_routes(self.layer_id, topk_ids, topk_weights)

    def _maybe_all_reduce(self, hidden_states: torch.Tensor) -> torch.Tensor:
        return self._group.all_reduce(hidden_states)

    def _resident_gemm(
        self,
        hidden_states: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
    ) -> torch.Tensor:
        return self.quant_method.apply(
            hidden_states, topk_weights, topk_ids, self.quant_method.resident_view(self),
            layer=self, is_prefill=get_global_ctx().batch.is_prefill,
        )

    def routed_forward(
        self,
        hidden_states: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
        *,
        reduce: bool = True,
    ) -> torch.Tensor:
        """Expert compute for an externally computed routing decision (``TopK``).

        Same name and shape as ``OffloadMoELayer.routed_forward`` so a model with
        its own router calls ``experts.routed_forward(...)`` without knowing whether
        the experts are resident or offloaded. The shared contract is the offload
        one: ``topk_ids`` must be safe to mutate in place (the offload decode
        rewrites expert ids into cache slot ids); pass a fresh tensor or a clone.
        The resident path does not mutate it today, but callers must not rely on
        that.

        ``hidden_states`` may also be overwritten by the expert kernel. Compute
        shared branches that need the original input before calling this method.
        ``reduce=False`` returns this rank's partial sum, as on ``OffloadMoELayer``.
        """
        self._check_routes(topk_ids, topk_weights)
        out = self._resident_gemm(hidden_states, topk_weights, topk_ids)
        return self._maybe_all_reduce(out) if reduce else out

    def forward(
        self,
        hidden_states: torch.Tensor,
        router_logits: torch.Tensor | None = None,
    ):
        topk_weights, topk_ids = fused_topk(
            hidden_states=hidden_states,
            gating_output=router_logits,
            topk=self.top_k,
            renormalize=self.renormalize,
        )
        self._check_routes(topk_ids, topk_weights)
        return self._maybe_all_reduce(self._resident_gemm(hidden_states, topk_weights, topk_ids))


class OffloadMoELayer(MoELayer):
    def __init__(
        self,
        layer_id: int,
        num_experts: int,
        top_k: int,
        hidden_size: int,
        intermediate_size: int,
        renormalize: bool = True,
        activation: str = "silu",
        apply_router_weight_on_input: bool = False,
        *,
        alpha: float = 1.0,
        beta: float = 0.0,
        limit: float | None = None,
        interleaved: bool = False,
        has_bias: bool = False,
        strategy: str = "offload",
        decode_target: str = "gpu",
        expert_shard: "Interval | tuple[int, int] | None" = None,
        group: "ParallelGroup | None" = None,
        quant_config: QuantConfig | None = None,
        prefix: str = "",
    ):
        super().__init__(
            num_experts=num_experts,
            top_k=top_k,
            hidden_size=hidden_size,
            intermediate_size=intermediate_size,
            renormalize=renormalize,
            activation=activation,
            apply_router_weight_on_input=apply_router_weight_on_input,
            allocate_experts=False,
            alpha=alpha,
            beta=beta,
            limit=limit,
            interleaved=interleaved,
            has_bias=has_bias,
            layer_id=layer_id,
            strategy=strategy,
            decode_target=decode_target,
            expert_shard=expert_shard,
            group=group,
            quant_config=quant_config,
            prefix=prefix,
        )
        self.offload_cache: OffloadMoeCache | None = None
        # this call's router logits for the forecaster and trace hooks, which pop them
        self._router_logits: torch.Tensor | None = None

    @property
    def skips_inactive_slots(self) -> bool:
        return self.quant_method.kernel.supports_inactive_slots

    def forward(
        self,
        hidden_states: torch.Tensor,
        router_logits: torch.Tensor | None = None,
    ):
        topk_weights, topk_ids = fused_topk(
            hidden_states=hidden_states,
            gating_output=router_logits,
            topk=self.top_k,
            renormalize=self.renormalize,
        )
        return self.routed_forward(hidden_states, topk_weights, topk_ids)

    def routed_forward(
        self,
        hidden_states: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
        router_logits: torch.Tensor | None = None,
        *,
        reduce: bool = True,
    ) -> torch.Tensor:
        """Expert compute for an externally computed routing decision (``TopK``).

        The entry point for models whose router does not fit ``fused_topk`` (sigmoid
        scores, selection bias, group-limited top-k, ...); identical to ``forward``
        past the router. ``topk_ids`` must be safe to mutate in place (decode
        rewrites expert ids into cache slot ids); pass a fresh tensor or a clone.

        ``hidden_states`` may also be overwritten by the expert kernel. Compute
        shared branches that need the original input before calling this method.

        ``router_logits`` are optional plain ``[n, num_experts]`` router logits for the
        routing forecaster and the trace recorder; without them a hidden or hybrid
        forecaster is refused.

        ``reduce=False`` returns this rank's partial sum, for a caller that adds a shared
        expert's partial before one all-reduce.
        """
        self._check_routes(topk_ids, topk_weights)
        self._stash_router_logits(router_logits)
        ctx = get_global_ctx()
        if ctx.batch.is_prefill:
            out = self._prefill_routed(hidden_states, topk_weights, topk_ids)
        else:
            out = self._decode_routed(hidden_states, topk_weights, topk_ids)
        return self._maybe_all_reduce(out) if reduce else out

    def decode_forward(
        self,
        hidden_states: torch.Tensor,
        router_logits: torch.Tensor | None = None,
    ):
        topk_weights, topk_ids = fused_topk(
            hidden_states=hidden_states,
            gating_output=router_logits,
            topk=self.top_k,
            renormalize=self.renormalize,
        )
        self._stash_router_logits(router_logits)
        self._check_routes(topk_ids, topk_weights)
        return self._decode_routed(hidden_states, topk_weights, topk_ids)

    def prefill_forward(
        self,
        hidden_states: torch.Tensor,
        router_logits: torch.Tensor | None = None,
    ):
        topk_weights, topk_ids = fused_topk(
            hidden_states=hidden_states,
            gating_output=router_logits,
            topk=self.top_k,
            renormalize=self.renormalize,
        )
        self._stash_router_logits(router_logits)
        self._check_routes(topk_ids, topk_weights)
        return self._prefill_routed(hidden_states, topk_weights, topk_ids)

    def _stash_router_logits(self, router_logits: torch.Tensor | None) -> None:
        # kept only while a hook reads them, and popped by it: a captured forward's logits live
        # in the graph pool and must not outlive the forward
        cache = self.offload_cache
        rec = routing_trace_recorder()
        wanted = (cache is not None and cache.forecaster is not None) or (rec is not None and rec.logits)
        self._router_logits = router_logits if wanted else None

    # ------------------------------------------------------------------
    # Data movement -- one decision tree for every quant format (the banks
    # registry makes the cache machinery bank-count agnostic). Decode loads
    # on demand; prefill streams whole layers, double-buffered when overlap
    # is enabled. The kernels only ever see bank views plus row indices;
    # which kernel runs is decided afterwards, in ``_expert_gemm``.
    # ------------------------------------------------------------------

    def _decode_routed(
        self,
        hidden_states: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
    ) -> torch.Tensor:
        """On-demand load: ``ensure_experts`` rewrites ``topk_ids`` into cache slot
        ids in place (loading missing experts), then the GEMM reads the full slot
        cache. All device-side with fixed shapes, so the decode call is CUDA-graph
        capturable.

        For ``decode_target == "cpu"`` the experts are instead computed on the CPU
        (high RAM bandwidth) straight from the host banks: ship hidden/routing to
        pinned host memory, run the GEMV on the worker pool via host nodes, ship the
        result back. The GPU slot cache is untouched (topk_ids keep their raw expert
        ids), so no ``ensure_experts``/``copy_missing`` here."""
        router_logits, self._router_logits = self._router_logits, None
        rec = routing_trace_recorder()
        if rec is not None:  # FREETOKEN_TRACE_DIR: routing traces for a forecaster (moe/trace.py)
            rec.record("decode", self.layer_id, self.offload_cache.num_layers if self.offload_cache is not None else 0,
                       get_global_ctx().batch.input_ids, hidden_states, topk_weights, topk_ids,
                       router_logits=router_logits)
        cache = self.offload_cache
        assert cache is not None
        if cache.is_cpu_layer(self.layer_id):
            executor = cache.cpu_executor
            if executor is None:
                # a rank sharing another rank's CPU pool: the pool owner adds this layer's whole slice
                assert cache.shares_cpu_pool, "CPU MoE executor was not initialized"
                return torch.zeros_like(hidden_states)
            return executor.decode(self.layer_id, hidden_states, topk_weights, topk_ids)
        if cache.decode_target == "hybrid":
            return self._decode_hybrid(cache, hidden_states, topk_weights, topk_ids)
        forecaster = cache.forecaster
        if forecaster is not None:
            if self.layer_id == 0:
                forecaster.step(get_global_ctx().batch.input_ids)  # before the first admission
            forecaster.record(self.layer_id, hidden_states, router_logits, topk_ids)
        cache.ensure_experts(self.layer_id, topk_ids)
        prefetcher = cache.prefetcher
        if cache.disk_service is not None:
            if prefetcher is not None:
                # the coordinator serving this ring may reuse pool rows, including the ones the
                # prefetch copy into this layer's slots reads: land that copy first
                prefetcher.wait(self.layer_id)
            cache.disk_service.ring(self.layer_id)  # disk misses land in the pool before the copy
        cache.copy_missing()
        if prefetcher is not None:
            # next layer's likely experts copy on a side stream behind this GEMM; this
            # layer's own prefetched slots (issued one layer ago) must land before it reads them
            prefetcher.issue(self.layer_id, hidden_states)
            prefetcher.wait(self.layer_id)
        return self._expert_gemm(
            cache,
            hidden_states,
            topk_weights,
            topk_ids,
            views=cache.pool_bank_views(self.layer_id),
            n=None,
            alphas=cache.alphas_for_slots(self.layer_id),
            is_prefill=False,
        )

    def _decode_hybrid(
        self,
        cache: OffloadMoeCache,
        hidden_states: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
    ) -> torch.Tensor:
        """Hybrid decode: GPU computes cache hits + <=K freshly-fetched experts, the CPU
        computes the overflow misses, overlapped, then the partials merge.

        The CPU pool is kicked off (``decode_submit``) before the GPU PCIe fetch + GEMM so
        the CPU overflow GEMV runs concurrently with the GPU work. Capture-safe: the
        routing split runs inside the hybrid ensure kernel and the CPU submit/sync are host nodes.
        Each route is computed exactly once -- CPU-assigned routes reach the GPU as slot -1 with
        weight 0 (a kernel with ``supports_inactive_slots`` skips them without a read; any other reads
        slot 0, whose storage is a payload or the bank's zero fill) and the CPU ids are -1 for
        GPU-assigned routes (the C++ kernel skips id<0).
        """
        executor = cache.cpu_executor
        assert executor is not None or cache.shares_cpu_pool, "CPU MoE executor was not initialized"
        # the kernel reads every route's slot: give the inactive ones slot 0, which holds a
        # complete payload or the bank's zero fill (never uninitialized storage), times weight 0
        # with several quants this holds only because the cache zeroes its staging area after prefill
        clamp = not self.skips_inactive_slots
        gpu_slots, gpu_w, cpu_ids = cache.ensure_experts_hybrid(self.layer_id, topk_ids, topk_weights, clamp=clamp)
        if self.expert_shard is not None:
            split_check.check_split(self.layer_id, cpu_ids)
        if executor is None:
            # the routes split the same way on every rank; another rank's pool computes the CPU share for this one
            cache.copy_missing()
            return self._expert_gemm(
                cache, hidden_states, gpu_w, gpu_slots, views=cache.pool_bank_views(self.layer_id), n=None,
                alphas=cache.alphas_for_slots(self.layer_id), is_prefill=False,
            )
        pending = executor.decode_submit(self.layer_id, hidden_states, topk_weights, cpu_ids)

        # Measurement knob: FREETOKEN_HYBRID_OVERLAP=0 syncs the CPU pool *before* the
        # PCIe fetch + GPU GEMM, serializing the two so an A/B isolates the overlap win.
        cpu_routed_early = (
            executor.decode_sync(pending) if not _HYBRID_OVERLAP else None
        )

        cache.copy_missing()
        gpu_routed = self._expert_gemm(
            cache,
            hidden_states,
            gpu_w,
            gpu_slots,
            views=cache.pool_bank_views(self.layer_id),
            n=None,
            alphas=cache.alphas_for_slots(self.layer_id),
            is_prefill=False,
        )
        if not _HYBRID_OVERLAP:
            return gpu_routed + cpu_routed_early
        return executor.decode_sync(pending, add_to=gpu_routed)

    def _prefill_routed(
        self,
        hidden_states: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
    ) -> torch.Tensor:
        self._observe_prefill(hidden_states, topk_weights, topk_ids)
        return self._stream_prefill(hidden_states, topk_weights, topk_ids)

    def _observe_prefill(
        self,
        hidden_states: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
    ) -> None:
        """Hand this prefill call's routing to the trace recorder and the routing forecaster,
        once per layer and before any path rewrites the ids into slot ids."""
        router_logits, self._router_logits = self._router_logits, None
        cache = self.offload_cache
        rec = routing_trace_recorder()
        if rec is not None:  # FREETOKEN_TRACE_DIR: routing traces for a forecaster (moe/trace.py)
            rec.record("prefill", self.layer_id, cache.num_layers if cache is not None else 0,
                       get_global_ctx().batch.input_ids, hidden_states, topk_weights, topk_ids,
                       router_logits=router_logits)
        if cache is not None and cache.forecaster is not None:
            # batch 1: the prompt tail seeds the first decode step's routing history
            cache.forecaster.record_prefill(self.layer_id, get_global_ctx().batch.reqs[0].uid,
                                            hidden_states, router_logits, topk_ids)

    def _stream_prefill(
        self,
        hidden_states: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
    ) -> torch.Tensor:
        """Prefill movement: stream whole layers -- double-buffered behind the
        previous layer's GEMMs when ``prefill_overlap`` is on, else a synchronous
        ``materialize_layer``. In both, position == expert id, so the routing ids
        pass through unmapped."""
        cache = self.offload_cache
        assert cache is not None
        step = cache.prefill_step(self.layer_id)
        if cache.prefill_overlap:
            views = self._wait_prefill_overlap(cache, step)
            out = self._expert_gemm(
                cache,
                hidden_states,
                topk_weights,
                topk_ids,
                views=views,
                n=self.num_experts,
                alphas=cache.alphas_for_layer(self.layer_id),
                is_prefill=True,
            )
            cache.release_prefill_layer(self.layer_id, step)
            return out
        cache.materialize_layer(self.layer_id)
        cache.copy_missing()
        out = self._expert_gemm(
            cache,
            hidden_states,
            topk_weights,
            topk_ids,
            views=cache.stage_views(self.layer_id, 0),
            n=self.num_experts,
            alphas=cache.alphas_for_layer(self.layer_id),
            is_prefill=True,
        )
        cache.release_prefill_layer(self.layer_id, step)
        return out

    def _wait_prefill_overlap(self, cache: OffloadMoeCache, step: int) -> tuple[torch.Tensor, ...]:
        """Double-buffer choreography for this layer's overlap prefill: kick off the
        next layer's full-layer H2D copy, then return this layer's bank views (in
        bank registration order; buffer position == expert id, so routing ids pass
        through unmapped). The caller runs ``release_prefill_layer`` after its GEMMs.
        """
        cache.prefetch_prefill_layer(self.layer_id, step)
        cache.prefetch_prefill_layer(cache.next_prefill_layer(step), step + 1)
        return cache.wait_prefill_layer(self.layer_id, step)

    # ------------------------------------------------------------------
    # Kernel dispatch: ``views`` are the bank tensors the movement step produced (in bank registration order) and ``topk_ids`` already index their rows.
    # ------------------------------------------------------------------

    def _expert_gemm(
        self,
        cache: OffloadMoeCache,
        hidden_states: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
        *,
        views: tuple[torch.Tensor, ...],
        n: int | None,
        alphas: tuple[torch.Tensor, torch.Tensor] | None,
        is_prefill: bool,
    ) -> torch.Tensor:
        from freetoken.moe.legacy_format import canonical_role  # legacy_format imports this package

        view = ExpertView(
            {canonical_role(name): t for name, t in zip(cache.bank_schema, views)},
            slots=None if n is not None else topk_ids, n=n, alphas=alphas,
        )
        return self.quant_method.apply(
            hidden_states, topk_weights, topk_ids, view, layer=self, is_prefill=is_prefill
        )


def iter_moe_layers(model) -> Iterator[MoELayer]:
    if isinstance(model, MoELayer):
        yield model
    if not isinstance(model, BaseOP):
        return
    for value in model.__dict__.values():
        if isinstance(value, BaseOP):
            yield from iter_moe_layers(value)
        elif isinstance(value, (list, tuple)):
            for item in value:
                yield from iter_moe_layers(item)


def make_moe_layer(
    config: "ModelConfig",
    *,
    layer_id: int | None = None,
    activation: str = "silu",
    renormalize: bool | None = None,
    apply_router_weight_on_input: bool = False,
    num_experts: int | None = None,
    top_k: int | None = None,
    hidden_size: int | None = None,
    intermediate_size: int | None = None,
    resident_cls: type[MoELayer] | None = None,
    offload_cls: "type[OffloadMoELayer] | None" = None,
    alpha: float = 1.0,
    beta: float = 0.0,
    limit: float | None = None,
    interleaved: bool = False,
    has_bias: bool = False,
    quant_config: QuantConfig | None = None,
    prefix: str = "",
    expert_shard: "Interval | tuple[int, int] | None" = None,
    group: "ParallelGroup | None" = None,
) -> MoELayer:
    """Build the experts layer for ``config.moe_strategy`` -- the one construction
    seam between a model and the MoE strategy. ``expert_shard`` overrides
    ``get_parallel().expert_shard`` when given (None reads the active parallel state).

    Picks ``OffloadMoELayer`` for the offload family (offload/cpu/hybrid) and
    ``MoELayer`` otherwise. Geometry defaults come from ``config``; pass overrides
    for models whose fields deviate. ``resident_cls``/``offload_cls`` keep model-specific
    subclasses constructible through the same seam.
    """
    offload = is_offload_moe_strategy(config.moe_strategy)
    layer_cls = (offload_cls or OffloadMoELayer) if offload else (resident_cls or MoELayer)
    kwargs = dict(
        num_experts=num_experts if num_experts is not None else config.num_experts,
        top_k=top_k if top_k is not None else config.num_experts_per_tok,
        hidden_size=hidden_size if hidden_size is not None else config.hidden_size,
        intermediate_size=(
            intermediate_size if intermediate_size is not None else config.moe_intermediate_size
        ),
        renormalize=renormalize if renormalize is not None else config.norm_topk_prob,
        activation=activation,
        apply_router_weight_on_input=apply_router_weight_on_input,
        alpha=alpha,
        beta=beta,
        limit=limit,
        interleaved=interleaved,
        has_bias=has_bias,
        quant_config=quant_config,
        prefix=prefix,
        layer_id=layer_id,
    )
    if offload:
        assert layer_id is not None, "offload MoE backends need the layer_id"
        kwargs["strategy"] = config.moe_strategy
        kwargs["decode_target"] = config.decode_target
    if expert_shard is not None:
        kwargs["expert_shard"] = expert_shard
    if group is not None:
        kwargs["group"] = group
    return layer_cls(**kwargs)
