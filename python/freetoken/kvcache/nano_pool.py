"""Single-stream Nano cache. Logical position is also the storage offset."""
import torch

from freetoken.distributed import get_tp_info

from .mha_pool import MHAKVCache


class NanoKVCache(MHAKVCache):
    # Verification can cross the boundary, then roll back into the local prefix.
    prefix = 8192
    overlap = 3
    row_bytes = (256 + 256 + 128) * 2

    @classmethod
    def kv_cost(cls, config):
        local = 8 // config.tp_info.size
        replicas = (8 - local) * (cls.prefix + cls.overlap)
        return local * cls.row_bytes * config.page_size, replicas * cls.row_bytes, config.page_size, 0

    def _alloc(self, num_storage_layers, num_pages, page_size, local_kv_heads):
        tp = get_tp_info()
        assert num_storage_layers == 8 and local_kv_heads == 1 and self._dtype == torch.bfloat16
        length = num_pages * page_size
        self.positions = torch.arange(length, device=self.device, dtype=torch.int32)[None]
        self.layers = []
        for slot in range(8):
            n = length if slot % tp.size == tp.rank else min(length, self.prefix + self.overlap)
            self.layers.append(tuple(torch.empty(n, width, device=self.device, dtype=self.dtype)
                                     for width in (256, 256, 128)))

    def distributed(self, start, end, phase):
        return start >= self.prefix or (phase == "prefill" and end > self.prefix)

    def unit_bytes(self):
        return self.row_bytes * (8 // get_tp_info().size), 0

    def rebuild_from_config(self, config, num_pages, *, num_swa_pages=None):
        self.layers.clear()
        self._alloc(8, num_pages + 1, config.page_size, 1)

    def k_cache(self, index):
        return self.layers[index][0].view(-1, 1, 1, 256)

    def v_cache(self, index):
        return self.layers[index][1].view(-1, 1, 1, 256)

    def store_kv(self, k, v, out_loc, layer_id):
        raise RuntimeError("Nano writes its single-stream KV by logical position")
