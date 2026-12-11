"""Device-side tiers of a host-placed QSA pool (``--kv-placement host``).

The K/V slabs (and their scales) live in pinned host memory behind a CUDA alias and are the only
copy: every store writes them in place, so everything here is a disposable copy or scratch.

- hot cache: per sparse layer, ``C`` pages direct-mapped by ``physical page % C``. ``tagword``
  names the page a slot holds and the step it was filled in (``(step << 32) | (page + 1)``, 0 =
  empty); ``used`` is the step of its last hit and ``claimcnt`` elects one filler per slot and step.
- prefill window: ``S`` pages a prefill stages one layer's selected pages into, one layer at a time.
- fold workspace: float32 output ``fold_total`` and log2-sum-exp rows ``fold_lse`` (``[0]`` the
  running total, ``[1]`` the pass) a prefill wider than one window folds its passes into.
- bank descriptors for ``fast_index_copy_multi_jit``, which moves whole pages: per layer the host
  base of each bank (K, V, then K and V scales on quantized formats), the hot cache's and the
  window's bases, and each bank's bytes per page.

The layout is one table (``_layout``) that both the allocation and ``device_bytes`` (the cost
model's fixed term) read, so the budget cannot miss a buffer.
"""

from __future__ import annotations

import math

import torch

from .format import KVFormat

# step starts at 2 so the zeroed used/tagword never read as this step or the previous one
FIRST_STEP = 2

_HOT = ("hot_k", "hot_v", "hot_k_scale", "hot_v_scale", "hot_dst_ptrs")
_STAGE = ("stage_k", "stage_v", "stage_k_scale", "stage_v_scale", "stage_dst_ptrs", "fold_total", "fold_lse")


def pages_for(tokens: int, page_size: int) -> int:
    """Whole pages holding ``tokens`` (rounded up)."""
    return -(-tokens // page_size)


def _layout(
    *, num_layers: int, hot_pages: int, stage_pages: int, page_size: int, kv_heads: int, head_dim: int,
    kv_format: KVFormat, dtype: torch.dtype, num_qo_heads: int, max_forward_rows: int,
) -> dict[str, tuple[tuple[int, ...], torch.dtype]]:
    """``name -> (shape, dtype)`` of every device tensor the tier holds."""
    L, C, S, page, H = num_layers, hot_pages, stage_pages, page_size, kv_heads
    elem = (kv_format.elem_dim(head_dim), kv_format.elem_tensor_dtype(dtype))
    quantized = kv_format.scale_dtype is not None
    scale = (kv_format.scale_dim(head_dim), kv_format.scale_store_dtype)
    banks = 4 if quantized else 2
    out: dict[str, tuple[tuple[int, ...], torch.dtype]] = {
        "tagword": ((L, C), torch.int64),
        "used": ((L, C), torch.int32),
        "claimcnt": ((L, C), torch.int32),
        "step": ((), torch.int32),
        "count": ((L,), torch.int64),
        "stats": ((L, 3), torch.int64),
        "host_src_ptrs": ((L, banks), torch.int64),
        "feat_bytes": ((banks,), torch.int64),
    }
    if C:
        out["hot_k"] = out["hot_v"] = ((L, C, page, H, elem[0]), elem[1])
        if quantized:
            out["hot_k_scale"] = out["hot_v_scale"] = ((L, C * page, H, scale[0]), scale[1])
        out["hot_dst_ptrs"] = ((L, banks), torch.int64)
    if S:
        out["stage_k"] = out["stage_v"] = ((S, page, H, elem[0]), elem[1])
        if quantized:
            out["stage_k_scale"] = out["stage_v_scale"] = ((S * page, H, scale[0]), scale[1])
        out["stage_dst_ptrs"] = ((banks,), torch.int64)
        out["fold_total"] = ((max_forward_rows, num_qo_heads, head_dim), torch.float32)
        out["fold_lse"] = ((2, max_forward_rows, num_qo_heads), torch.float32)
    return out


class QSAHostTier:
    """Hot cache, prefill window, fold workspace and copy descriptors of a host-placed QSA pool.

    Owned by ``QSAKVCache``; ``attach`` re-points the host descriptors at new slabs after a
    rebuild, and ``reset`` empties the hot cache. ``C == 0`` leaves the hot tensors ``None``
    (decode reads in place); ``S == 0`` leaves the window and fold tensors ``None``.
    """

    hot_k: torch.Tensor | None
    hot_v: torch.Tensor | None
    hot_k_scale: torch.Tensor | None
    hot_v_scale: torch.Tensor | None
    hot_dst_ptrs: torch.Tensor | None
    stage_k: torch.Tensor | None
    stage_v: torch.Tensor | None
    stage_k_scale: torch.Tensor | None
    stage_v_scale: torch.Tensor | None
    stage_dst_ptrs: torch.Tensor | None
    fold_total: torch.Tensor | None
    fold_lse: torch.Tensor | None
    tagword: torch.Tensor
    used: torch.Tensor
    claimcnt: torch.Tensor
    step: torch.Tensor
    count: torch.Tensor
    stats: torch.Tensor
    host_src_ptrs: torch.Tensor
    feat_bytes: torch.Tensor

    def __init__(
        self,
        kv_buffer: torch.Tensor,
        scale_buffer: torch.Tensor | None,
        kv_format: KVFormat,
        *,
        head_dim: int,
        hot_pages: int,
        stage_pages: int,
        num_qo_heads: int,
        max_forward_rows: int,
        dtype: torch.dtype,
        device: torch.device,
    ) -> None:
        """``kv_buffer`` is the pool's ``[2, layers, pages, page_size, kv_heads, elem_dim]`` host
        alias and ``scale_buffer`` its ``[2, layers, pages * page_size, kv_heads, scale_dim]``
        scales (None when not quantized)."""
        if hot_pages < 0 or stage_pages < 0:
            raise ValueError(f"hot ({hot_pages}) and window ({stage_pages}) pages must be >= 0")
        if stage_pages and (num_qo_heads < 1 or max_forward_rows < 1):
            raise ValueError("a prefill window needs num_qo_heads and max_forward_rows for its fold workspace")
        _, num_layers, _, page_size, kv_heads, _ = kv_buffer.shape
        self.num_layers = int(num_layers)
        self.page_size = int(page_size)
        self.hot_pages = hot_pages
        self.stage_pages = stage_pages
        self.kv_format = kv_format
        self.device = device
        layout = _layout(
            num_layers=self.num_layers, hot_pages=hot_pages, stage_pages=stage_pages, page_size=self.page_size,
            kv_heads=int(kv_heads), head_dim=head_dim, kv_format=kv_format, dtype=dtype,
            num_qo_heads=num_qo_heads, max_forward_rows=max_forward_rows,
        )
        for name in _HOT + _STAGE:
            setattr(self, name, None)
        for name, (shape, tensor_dtype) in layout.items():
            setattr(self, name, torch.zeros(shape, dtype=tensor_dtype, device=device))

        quantized = scale_buffer is not None
        page_bytes = [kv_buffer[0, 0, 0].nbytes] * 2
        if quantized:
            page_bytes += [scale_buffer[0, 0, : self.page_size].nbytes] * 2
        self.feat_bytes.copy_(torch.tensor(page_bytes, dtype=torch.int64))
        assert all(b % 16 == 0 for b in page_bytes), f"page bytes {page_bytes} must be 16-byte multiples"
        if hot_pages:
            hot = [self.hot_k, self.hot_v] + ([self.hot_k_scale, self.hot_v_scale] if quantized else [])
            self.hot_dst_ptrs.copy_(
                torch.tensor([[bank[layer].data_ptr() for bank in hot] for layer in range(self.num_layers)])
            )
        if stage_pages:
            stage = [self.stage_k, self.stage_v] + ([self.stage_k_scale, self.stage_v_scale] if quantized else [])
            self.stage_dst_ptrs.copy_(torch.tensor([bank.data_ptr() for bank in stage]))
        self.attach(kv_buffer, scale_buffer)
        self.reset()

    @staticmethod
    def device_bytes(
        *, num_layers: int, hot_pages: int, stage_pages: int, page_size: int, kv_heads: int, head_dim: int,
        kv_format: KVFormat, dtype: torch.dtype, num_qo_heads: int, max_forward_rows: int,
    ) -> int:
        """Device bytes the tier allocates for this geometry (``QSAKVCache.kv_cost``'s fixed term)."""
        layout = _layout(
            num_layers=num_layers, hot_pages=hot_pages, stage_pages=stage_pages, page_size=page_size,
            kv_heads=kv_heads, head_dim=head_dim, kv_format=kv_format, dtype=dtype,
            num_qo_heads=num_qo_heads, max_forward_rows=max_forward_rows,
        )
        return sum(math.prod(shape) * tensor_dtype.itemsize for shape, tensor_dtype in layout.values())

    def attach(self, kv_buffer: torch.Tensor, scale_buffer: torch.Tensor | None) -> None:
        """Point the host descriptors at the pool's (re)allocated slabs; ``data_ptr`` of the CUDA
        alias is the address the GPU dereferences."""
        banks = [kv_buffer[0], kv_buffer[1]] + ([scale_buffer[0], scale_buffer[1]] if scale_buffer is not None else [])
        self.num_pool_pages = int(kv_buffer.shape[2])
        self.host_src_ptrs.copy_(
            torch.tensor([[bank[layer].data_ptr() for bank in banks] for layer in range(self.num_layers)])
        )

    def reset(self) -> None:
        """Empty the hot cache (every slot unfilled) and restart the step count and the stats."""
        for table in (self.tagword, self.used, self.claimcnt, self.count, self.stats):
            table.zero_()
        self.step.fill_(FIRST_STEP)


__all__ = ["FIRST_STEP", "QSAHostTier", "pages_for"]
