"""Fixed-stride BF16 expert rows. Only the correction tables stay on the GPU across evictions."""

from functools import cache

import torch

from freetoken.kernel import jit
from freetoken.kernel.pinned import alloc_pinned_tensor


@cache
def _kernels(n: int, k: int, down: bool):
    pack, expand, gemv = jit.load("bf16_rows.cu", [
        f"pack_rows<{n},{k}>", f"expand_rows<{n},{k}>", f"row_gemv<{n},{k},{str(down).lower()}>",
    ])
    host = jit.host()
    return host.pack_rows_bind(pack, n, k), host.expand_rows_bind(expand, n, k), host.row_gemv_bind(gemv, n, k, down)


def _encode(x: torch.Tensor, pack):
    e, n, k = x.shape
    rows = x.new_empty((e, n * k // 256 * 97), dtype=torch.int32)
    extra = rows.new_empty(e * n * k // 8)
    used = rows.new_zeros(1)
    pack(x, rows, extra, used)
    return rows, extra[:used.item()].clone()


class PackedExperts:
    def __init__(self, sources, device):
        self.workspace = {}
        self.tables = {}
        for role in ("gate_up", "down"):
            bank = sources[role]
            e, n, k = bank[0].shape
            pack, expand, gemv = _kernels(n, k, role == "down")
            self.workspace[role] = torch.empty((e, n, k), dtype=torch.bfloat16, device=device)
            self.tables[role] = []
            for i, source in enumerate(bank):
                rows, extra = _encode(source.to(device), pack)
                bank[i] = alloc_pinned_tensor(*rows.shape, dtype=rows.dtype).copy_(rows)
                self.tables[role].append((extra, expand, gemv))

    @property
    def fixed_bytes(self):
        workspace = sum(t.nbytes for t in self.workspace.values())
        return workspace + sum(t.nbytes for bank in self.tables.values() for t, _, _ in bank)

    def prefill(self, layer_id, tensors):
        for role, out in self.workspace.items():
            extra, expand, _ = self.tables[role][layer_id]
            expand(tensors[role], extra, out)
        return self.workspace

    def decode(self, layer, x, weights, slots, tensors):
        from freetoken.kernel import moe_sum_reduce_triton
        from freetoken.layers import gated_act_and_mul
        from freetoken.layers.quantization.moe.base import limit_or_inf

        def project(role, a):
            extra, _, gemv = self.tables[role][layer.layer_id]
            n = self.workspace[role].shape[1]
            out = x.new_empty((*slots.shape, n))
            gemv(tensors[role], extra, a, slots, weights, out)
            return out

        proj = project("gate_up", x.contiguous())
        width = proj.shape[-1] // 2
        mid = x.new_empty((slots.numel(), width))
        gated_act_and_mul(layer.activation, proj.view(-1, 2 * width), mid,
                          alpha=float(layer.alpha), limit=limit_or_inf(layer))
        out = torch.empty_like(x)
        moe_sum_reduce_triton(project("down", mid), out)
        return out


def pack_experts(banks, device):
    if (banks.quant_format != "bf16" or banks.layer_formats is not None or banks.row_tail_bytes
            or set(banks.sources) != {"gate_up", "down"} or torch.version.hip or device.type != "cuda"
            or torch.cuda.get_device_capability(device)[0] < 8):
        return None
    for bank in banks.sources.values():
        if any(w.dtype != torch.bfloat16 or w.shape != bank[0].shape or not w.is_contiguous() for w in bank):
            return None
        e, n, k = bank[0].shape
        if n % 16 or k % 64 or e > 65535 or n * k >= 2**31 or e * n * k // 8 >= 2**31:
            return None
    return PackedExperts(banks.sources, device)
