"""Low-M bf16 linears against fp64 references, on Inkling 2 shapes, in one and several row blocks and past the kernels' row limits.

``bf16_linear`` covers split-K, batched weights, fp32 output and bias; ``bf16_qkv_linear`` three inputs over column bands of one stacked weight.
Split-K sums partials in a fixed order, so repeated calls, also from a CUDA graph on another stream, must be bitwise equal."""

from __future__ import annotations

import pytest
import torch

if not torch.cuda.is_available():  # pragma: no cover
    pytest.skip("CUDA required", allow_module_level=True)

from freetoken.kernel.triton.bf16_linear import bf16_linear, bf16_qkv_linear, qkv_kernel_applies, split_k_block_m

DEV = "cuda"
BF16_ULP = 2**-7


def make_operands(*shape_x, n, seed=0, row_pad=0):
    """bf16 ``x`` ``[..., K]`` (a column slice of a wider tensor when ``row_pad``) and ``w`` ``[..., n, K]``."""
    g = torch.Generator(device=DEV).manual_seed(seed)
    *lead, k = shape_x
    x = torch.randn(*lead, k + row_pad, device=DEV, generator=g).bfloat16()[..., :k]
    w = (torch.randn(*lead[:-1], n, k, device=DEV, generator=g) * k**-0.5).bfloat16()
    return x, w


def fp64_reference(x, w, bias=None):
    """fp64 ``x @ w.T (+ bias)`` and ``|x| @ |w|.T``, the scale its rounding errors grow with."""
    ref = torch.matmul(x.double(), w.double().transpose(-1, -2))
    scale = torch.matmul(x.double().abs(), w.double().abs().transpose(-1, -2))
    return torch.stack([ref if bias is None else ref + bias.double(), scale])


def assert_matches(got, reference, out_dtype, kernel):
    ref, scale = reference
    assert got.dtype == out_dtype and got.shape == ref.shape
    # the kernels round a bf16 output once, while cuBLAS may round its split-K partials to bf16 too
    if out_dtype == torch.float32:
        tol = scale * 1e-5
    elif kernel:
        tol = scale * 1e-5 + ref.abs() * BF16_ULP
    else:
        tol = scale * BF16_ULP
    err = (got.double() - ref).abs()
    assert (err <= tol).all(), (err - tol).max().item()


# row blocks of 16 up to 16 rows, then of 32; N = router, full-layer k/v band, q side, o_proj
@pytest.mark.parametrize("M", [1, 3, 16, 17, 32, 48, 128, 129])
@pytest.mark.parametrize("N,K", [(128, 2304), (1056, 2304), (6552, 2304), (2304, 3072)])
@pytest.mark.parametrize("out_dtype,with_bias", [(torch.bfloat16, False), (torch.float32, False), (torch.bfloat16, True)])
def test_linear_matches_the_reference(M, N, K, out_dtype, with_bias):
    x, w = make_operands(M, K, n=N, seed=M, row_pad=64)
    bias = torch.randn(N, device=DEV).bfloat16() if with_bias else None
    kernel = split_k_block_m(x[None], w[None], bias, M * N) > 0
    assert_matches(bf16_linear(x, w, bias, out_dtype=out_dtype), fp64_reference(x, w, bias), out_dtype, kernel)


# Inkling 2 message gates: down [3, 64, 4608] (split-K over a batch), up [3, 4608, 64] with fp32 out
@pytest.mark.parametrize("M", [1, 4, 16, 24, 64, 128, 129])
@pytest.mark.parametrize("N,K,out_dtype", [(64, 4608, torch.bfloat16), (4608, 64, torch.float32)])
def test_batched_linear_matches_the_reference(M, N, K, out_dtype):
    x, w = make_operands(3, M, K, n=N, seed=M)
    kernel = split_k_block_m(x, w, None, M * N) > 0
    assert_matches(bf16_linear(x, w, out_dtype=out_dtype), fp64_reference(x, w), out_dtype, kernel)


def test_split_k_is_deterministic_also_in_a_graph_on_another_stream():
    # several row blocks share the counters of one launch
    x, w = make_operands(48, 2304, n=128)
    xb, wb = make_operands(3, 4, 4608, n=64, seed=1)
    want = bf16_linear(x, w, out_dtype=torch.float32)
    want_b = bf16_linear(xb, wb)
    for _ in range(3):
        assert torch.equal(bf16_linear(x, w, out_dtype=torch.float32), want)
        assert torch.equal(bf16_linear(xb, wb), want_b)
    pool = torch.cuda.graph_pool_handle()
    side = torch.cuda.Stream()
    with torch.cuda.stream(side):
        # leave a freed block of -1s in the graph pool, where this stream's counters may land
        g0 = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g0, pool=pool, stream=side):
            junk = torch.full((1 << 18,), -1, dtype=torch.int32, device=DEV)
        g0.replay()
        side.synchronize()
        del junk
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, pool=pool, stream=side):
            got = bf16_linear(x, w, out_dtype=torch.float32)
        later = torch.cuda.CUDAGraph()
        with torch.cuda.graph(later, pool=pool, stream=side):
            got_b = bf16_linear(xb, wb)
        # the later graph replays first, before the one that allocated the counters
        later.replay()
        first_b = got_b.clone()
        graph.replay()
        first = got.clone()
        eager = bf16_linear(x, w, out_dtype=torch.float32)
        eager_b = bf16_linear(xb, wb)
        graph.replay()
        again = got.clone()
    side.synchronize()
    assert torch.equal(first_b, want_b) and torch.equal(first, want) and torch.equal(again, want)
    assert torch.equal(eager, want) and torch.equal(eager_b, want_b)


# Inkling 2 bands [k | v | q 3072 | rel 384 | gate 3072 | sink 24]: sliding (k 1024), global (k 1056 with taps), and a band of 264 that no 32-column tile can split
# q_first puts query columns before the key band too
@pytest.mark.parametrize("kv_band", [1024, 1056, 264])
@pytest.mark.parametrize("M", [1, 15, 16, 17, 32, 33, 64, 65])
@pytest.mark.parametrize("q_first", [False, True])
def test_qkv_linear_reads_each_band_from_its_input(kv_band, M, q_first):
    K, q_side = 2304, 3072 + 384 + 3072 + 24
    k_start = 3072 if q_first else 0
    v_start, v_end = k_start + kv_band, k_start + 2 * kv_band
    n = 2 * kv_band + q_side
    g = torch.Generator(device=DEV).manual_seed(M)
    xs = torch.randn(3, M, K + 64, device=DEV, generator=g).bfloat16()[..., :K]
    w = (torch.randn(n, K, device=DEV, generator=g) * K**-0.5).bfloat16()
    got = bf16_qkv_linear(xs[0], xs[1], xs[2], w, k_start, v_start, v_end)
    source = torch.zeros(n, dtype=torch.long, device=DEV)
    source[k_start:v_start], source[v_start:v_end] = 1, 2
    reference = fp64_reference(xs, w).gather(1, source.view(1, 1, 1, n).expand(2, 1, M, n))[:, 0]
    assert_matches(got, reference, torch.bfloat16, qkv_kernel_applies(tuple(xs), w, (k_start, v_start, v_end)))

    same = bf16_qkv_linear(xs[1], xs[1], xs[1], w, k_start, v_start, v_end)
    assert_matches(same, fp64_reference(xs[1], w), torch.bfloat16, split_k_block_m(xs[1][None], w[None], None, M * n) > 0)


def test_an_explicit_triton_request_builds_where_no_rule_is_timed(monkeypatch):
    # `linear=triton` also names the bf16 table; on a GPU without a rule its layers must still build and run torch
    import freetoken.kernel.triton.bf16_linear as bl
    from freetoken.layers import LinearReplicated
    from freetoken.layers.quantization import QuantBackend, set_quant_backend

    monkeypatch.setattr(bl, "arch_rule", lambda device_index: None)
    set_quant_backend(QuantBackend.parse("linear=triton"))
    layer = LinearReplicated(256, 128, has_bias=False)
    layer.weight = torch.randn(128, 256, device=DEV).bfloat16()
    layer.finalize()
    x = torch.randn(4, 256, device=DEV).bfloat16()
    assert layer.quant_method.kernel.name == "triton"
    assert torch.equal(layer.forward(x), torch.nn.functional.linear(x, layer.weight))
