"""NVFP4 M=1 split-K GEMV on two streams at once inside captured CUDA graphs."""

from __future__ import annotations

import pytest
import torch

from freetoken.kernel.triton import nvfp4_linear
from freetoken.utils import maybe_run_parallel

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")


def _weight(n: int, k: int, seed: int):
    g = torch.Generator(device="cuda").manual_seed(seed)
    weight = torch.randint(0, 256, (n, k // 2), dtype=torch.uint8, device="cuda", generator=g)
    scale = (torch.rand(n, k // 16, device="cuda", generator=g) + 0.5).to(torch.float8_e4m3fn)
    return weight, scale, torch.full((n,), 1e-2, device="cuda")


def test_same_shape_gemvs_beside_each_other_match_eager():
    # same N-tile count on both streams, small enough N for the split-K path
    n, k = 1024, 8192
    x = torch.randn(1, k, dtype=torch.bfloat16, device="cuda")
    a, b = _weight(n, k, 0), _weight(n, k, 1)
    events = (torch.cuda.Event(), torch.cuda.Event())
    stream = torch.cuda.Stream()
    graphs, outs = [], []
    with torch.cuda.stream(stream):
        # eager first, as the engine warms up before each capture: the main stream's counters exist before capture
        ref = (nvfp4_linear.nvfp4_dense_linear(x, *a), nvfp4_linear.nvfp4_dense_linear(x, *b))
        for _ in range(2):
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=stream):
                outs.append(maybe_run_parallel(lambda: nvfp4_linear.nvfp4_dense_linear(x, *a), lambda: nvfp4_linear.nvfp4_dense_linear(x, *b), *events))
            graphs.append(graph)
    # the aux stream's counters come from the graph pool: until a graph zeros them they hold whatever was there
    assert nvfp4_linear._ZEROED_IN_GRAPH
    for key in nvfp4_linear._ZEROED_IN_GRAPH:
        nvfp4_linear._SPLITK_COUNTERS[key].fill_(7)
    for i in (1, 0, 1, 1):
        graphs[i].replay()
        torch.cuda.synchronize()
        assert torch.equal(outs[i][0], ref[0])
        assert torch.equal(outs[i][1], ref[1])
