"""Lossless BF16 expert rows shared by the pinned bank, the GPU slots and decode."""

from ctypes import c_void_p

import torch

from freetoken.kernel import jit


def _kernels(n, k, down):
    return jit.load("bf16_rows.cu", [
        f"pack_rows<{n},{k}>", f"expand_rows<{n},{k}>", f"row_gemv<{n},{k},{str(down).lower()}>",
    ])


def _launch(kernel, grid, *tensors):
    from cuda.bindings import driver

    # All arguments are device pointers. Use the caller's stream, including during graph capture.
    stream = torch.cuda.current_stream(tensors[0].device)
    if any(t.device != stream.device or not t.is_contiguous() for t in tensors):
        raise ValueError("packed expert kernels need contiguous tensors on one CUDA device")
    args = tuple(t.data_ptr() for t in tensors), (c_void_p,) * len(tensors)
    status, = driver.cuLaunchKernel(kernel, *grid, 128, 1, 1, 0, stream.cuda_stream, args, 0)
    if status != driver.CUresult.CUDA_SUCCESS:
        raise RuntimeError(f"packed expert kernel launch failed: {status}")


def _encode(x, pack):
    e, n, k = x.shape
    rows = x.new_empty((e, n * k // 256 * 97), dtype=torch.int32)
    extra = rows.new_empty(e * n * k // 8)
    used = rows.new_zeros(1)
    _launch(pack, (n * k // 1024, e, 1), x, rows, extra, used)
    return rows, extra[:used.item()].clone()


def _expand(rows, extra, out, expand):
    e, n, k = out.shape
    if rows.shape != (e, n * k // 256 * 97) or rows.dtype != torch.int32 or rows.data_ptr() % 8:
        raise ValueError("invalid packed expert rows")
    _launch(expand, (n * k // 1024, e, 1), rows, extra, out)


class PackedExperts:
    def __init__(self, sources, device):
        self.workspace = {role: torch.empty_like(bank[0], device=device) for role, bank in sources.items()}
        self.tables = {role: [] for role in sources}
        self.fixed_bytes = sum(t.nbytes for t in self.workspace.values())

    def pack(self, sources, budget):
        # Reuse the pinned bank. Keep its original views so partial packing can be undone.
        changed = []
        for role, bank in sources.items():
            buf = self.workspace[role]
            pack, expand, gemv = _kernels(*buf.shape[1:], role == "down")
            for i, source in enumerate(bank):
                rows, extra = _encode(buf.copy_(source), pack)
                self.fixed_bytes += extra.nbytes
                if self.fixed_bytes >= budget:
                    for name, j, original in changed:
                        extra, restore, _ = self.tables[name][j]
                        tmp = self.workspace[name]
                        _expand(sources[name][j].to(tmp.device), extra, tmp, restore)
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
            _expand(tensors[role], extra, out, expand)
        return self.workspace

    def decode(self, layer, x, weights, slots, tensors):
        from freetoken.kernel import moe_sum_reduce_triton
        from freetoken.layers import gated_act_and_mul
        from freetoken.layers.quantization.moe.base import limit_or_inf

        if (x.dtype != torch.bfloat16 or slots.dtype != torch.int32 or weights.dtype != torch.float32
                or slots.ndim != 2 or weights.shape != slots.shape or max(slots.shape) > 65535):
            raise ValueError("invalid packed expert inputs")

        def project(role, a):
            _, n, k = self.workspace[role].shape
            extra, _, gemv = self.tables[role][layer.layer_id]
            rows = tensors[role]
            if (a.shape != (slots.numel() if role == "down" else slots.shape[0], k)
                    or rows.dtype != torch.int32 or rows.data_ptr() % 8 or rows.shape[1:] != (n * k // 256 * 97,)):
                raise ValueError("invalid packed projection shape")
            out = x.new_empty((*slots.shape, n))
            if slots.numel():
                _launch(gemv, (n // 16, slots.shape[1], slots.shape[0]),
                        rows, extra, a, slots, weights, out)
            return out

        # A contiguous slice can still be misaligned for uint4 loads.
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
