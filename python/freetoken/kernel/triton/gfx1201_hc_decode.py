"""Single-token Qwen4 hyper-connection up projection and residual stream mixing."""

import triton
import triton.language as tl


@triton.jit
def _hc_up_mix(lora, weight, normalized, output, ROWS: tl.constexpr):
    hidden = tl.program_id(0) * ROWS + tl.arange(0, ROWS)
    k = tl.arange(0, 256)
    activation = tl.load(lora + k).to(tl.float32) * 0.25
    # Match the intermediate BF16 stores in hc_silu and the up projection.
    activation = (activation * tl.sigmoid(activation)).to(tl.bfloat16).to(tl.float32)
    acc = tl.full((ROWS,), 0, tl.float32)
    for stream in tl.static_range(4):
        rows = stream * 2048 + hidden
        weights = tl.load(weight + rows[:, None] * 256 + k[None, :]).to(tl.float32)
        gate = tl.sum(weights * activation[None, :], 1).to(tl.bfloat16).to(tl.float32)
        residual = tl.load(normalized + rows).to(tl.float32)
        acc += tl.sigmoid(gate) * residual
    tl.store(output + hidden, acc * 0.25)


def up_mix(lora, weight, normalized):
    out = normalized.new_empty((1, 2048))
    _hc_up_mix[(256,)](lora, weight, normalized, out, ROWS=8, num_warps=4)
    return out
