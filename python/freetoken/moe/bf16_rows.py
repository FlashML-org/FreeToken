"""Fixed-stride BF16 expert rows. Only the correction tables stay on the GPU across evictions."""

from functools import cache

import torch

from freetoken.kernel import jit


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
        self.workspace = {role: torch.empty_like(bank[0], device=device) for role, bank in sources.items()}
        self.tables = {role: [] for role in sources}
        self.fixed_bytes = sum(t.nbytes for t in self.workspace.values())

    def pack(self, sources, budget):
        # HostBank keeps registered mmaps alive. Reuse their storage instead of pinning a second model.
        changed = []
        for role, bank in sources.items():
            buf = self.workspace[role]
            _, n, k = buf.shape
            pack, expand, gemv = _kernels(n, k, role == "down")
            for i, source in enumerate(bank):
                rows, extra = _encode(buf.copy_(source), pack)
                self.fixed_bytes += extra.nbytes
                if self.fixed_bytes >= budget:
                    # Too many exceptions. Restore every overwritten bank before the regular loader resumes.
                    for name, j, original in changed:
                        table, restore, _ = self.tables[name][j]
                        tmp = self.workspace[name]
                        restore(sources[name][j].to(tmp.device), table, tmp)
                        sources[name][j] = original.copy_(tmp)
                    return False
                changed.append((role, i, source))
                dest = source.view(torch.int32).flatten()[:rows.numel()].view_as(rows)
                bank[i] = dest.copy_(rows)
                del rows
                self.tables[role].append((extra, expand, gemv))
        return True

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

        # The GEMV reads uint4 vectors. A contiguous slice can still have a misaligned offset.
        if not x.is_contiguous() or x.data_ptr() % 16:
            x = x.clone(memory_format=torch.contiguous_format)
        proj = project("gate_up", x)
        width = proj.shape[-1] // 2
        mid = x.new_empty((slots.numel(), width))
        gated_act_and_mul(layer.activation, proj.view(-1, 2 * width), mid,
                          alpha=float(layer.alpha), limit=limit_or_inf(layer))
        out = torch.empty_like(x)
        moe_sum_reduce_triton(project("down", mid), out)
        return out


def pack_experts(banks, device, slots):
    if (banks.quant_format != "bf16" or banks.layer_formats is not None or banks.row_tail_bytes
            or set(banks.sources) != {"gate_up", "down"} or torch.version.hip or device.type != "cuda"
            or torch.cuda.get_device_capability(device)[0] < 8):
        return None
    for bank in banks.sources.values():
        if any(w.dtype != torch.bfloat16 or w.device.type != "cpu" or not w.is_pinned() or w.shape != bank[0].shape
               or not w.is_contiguous() or w.storage_offset() % 2 or w.data_ptr() % 4 for w in bank):
            return None
        e, n, k = bank[0].shape
        if n % 16 or k % 64 or e > 65535 or n * k >= 2**31 or e * n * k // 8 >= 2**31:
            return None
    # Every 256 BF16 values shrink from 128 to 97 words. Keep the original slot count affordable.
    saved = slots * sum(bank[0][0].numel() // 256 * 31 * 4 for bank in banks.sources.values())
    if saved <= sum(bank[0].nbytes for bank in banks.sources.values()):
        return None
    packed = PackedExperts(banks.sources, device)
    return packed if packed.pack(banks.sources, saved) else None
