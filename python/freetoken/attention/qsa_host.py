"""QSA sparse attention over a host-placed pool (``--kv-placement host``).

The pool's K/V slabs live in pinned host memory behind a CUDA alias (``kvcache/qsa_pool.py``),
so the base backend's ``qsa_prepare`` stores K/V in place over PCIe; selection and the index
tiers are the base backend's, unchanged. This backend only reroutes where the attend reads the
selected pages from, through the pool's device tiers (``kvcache/qsa_host_tier.py``):

- decode and verify (``qsa_host_decode.decode_attend``): pages the per-layer hot cache holds are
  read from the device, the rest in place from the host, and the missed pages are copied in for
  the next step. Without a hot cache (``--kv-hot-tokens 0``) every page is read in place.
- prefill (``qsa_host_prefill.prefill_attend``): the pages a chunk selects are copied into the
  prefill window first, in several passes when they do not fit; a final chunk then warms the hot
  cache with the pages its last rows selected (``warm_from_prefill``).
"""

from __future__ import annotations

from typing import TYPE_CHECKING, List

import torch

from .qsa_sparse import QSASparseAttnBackend, QSASparseMetadata

if TYPE_CHECKING:
    from freetoken.core import Batch
    from freetoken.models import ModelConfig


class QSAHostAttnBackend(QSASparseAttnBackend):
    def __init__(self, config: ModelConfig) -> None:
        super().__init__(config)
        assert self.kvcache.placement == "host" and self.kvcache.host_tier is not None, (
            "qsa_sparse_host needs a QSA pool built with placement='host'"
        )
        self.tier = self.kvcache.host_tier
        # decode's per-step hot-cache buffers, static under a captured graph
        self._hot_graph: dict[str, torch.Tensor] | None = None

    def qsa_attend(self, q: torch.Tensor, indices: torch.Tensor, layer_id: int, batch: Batch) -> torch.Tensor:
        """Attend over the selected tokens; ``qsa_prepare`` already stored this forward's K/V through the host alias."""
        from .qsa_host_decode import decode_attend, hot_begin_forward, warm_from_prefill
        from .qsa_host_prefill import prefill_attend

        md = batch.attn_metadata
        tier = self.tier
        if tier.hot_pages and self._idx_slot[layer_id] == 0:
            # once per forward, prefill included, before any hot read: drop the slots of the pages this forward writes
            hot_begin_forward(tier, batch.out_loc)
        # verify batches are not md.is_decode, but they read like decode
        if batch.is_prefill:
            out = prefill_attend(self, tier, q, indices, layer_id, md, batch)
            warm_from_prefill(self, tier, indices, layer_id, md, batch)
            return out
        return decode_attend(self, tier, q, indices, layer_id, md, batch, self._decode_buffers(md))

    def _decode_buffers(self, md: QSASparseMetadata) -> dict[str, torch.Tensor] | None:
        """The static buffers when this step fits them (a replay, or an eager step under the capture size), else None."""
        if self._hot_graph is None:
            return None
        bs, pages = md.block_table.shape
        xlat = self._hot_graph["xlat"]
        return self._hot_graph if bs <= xlat.shape[0] and pages <= xlat.shape[1] else None

    def init_capture_graph(self, max_seq_len: int, bs_list: List[int], rows_per_req: int = 1) -> None:
        from .qsa_host_decode import hot_buffers

        super().init_capture_graph(max_seq_len, bs_list, rows_per_req)
        self._hot_graph = None
        if self.tier.hot_pages:
            pages = self._graph["block_table"].shape[1]
            self._hot_graph = hot_buffers(self.tier, max(bs_list), pages, self.device)

    def reset_capture(self) -> None:
        super().reset_capture()
        self._hot_graph = None


__all__ = ["QSAHostAttnBackend"]
