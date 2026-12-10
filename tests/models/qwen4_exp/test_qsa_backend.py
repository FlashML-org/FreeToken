"""The QSA backend behind the real Qwen4ExpAttention layer.

(a) dense-oracle equivalence -- while a request sees at most ``index_budget + index_ratio - 1``
    tokens every complete block is selected, so QSA IS dense attention: the selection must be
    exactly the causal prefix and the layer output must match ``TorchDenseQSAReference`` (fp32)
    and a flashinfer dense run over the same pool;
(b) chunked prefill at unaligned cut points equals one-shot prefill (the dual-source compress);
(c) a captured decode or verify replay equals the eager step.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from .common import Fixture, requires_cuda, parsed_config, selection_spy

QSA_LAYER = 3


def _inputs(fixture: Fixture, lengths, extra: int = 0, seed: int = 11):
    generator = torch.Generator(device=fixture.device).manual_seed(seed)
    return [
        torch.randn(
            n + extra, fixture.config.hidden_size, device=fixture.device,
            dtype=fixture.dtype, generator=generator,
        )
        * 0.5
        for n in lengths
    ]


def _assert_selection_is_causal_prefix(indices: torch.Tensor, positions: torch.Tensor) -> None:
    for row, position in enumerate(positions.tolist()):
        selected = indices[row][indices[row] >= 0]
        assert torch.equal(
            selected.sort().values,
            torch.arange(position + 1, dtype=selected.dtype, device=selected.device),
        ), f"row {row} (position {position}) did not select its whole causal prefix"


@requires_cuda
def test_prefill_is_dense_below_the_budget(monkeypatch):
    """bs=3 ragged prefill, longest request exactly at budget + ratio - 1."""
    config = parsed_config()
    fixture = Fixture(config, num_pages=128)
    attn = fixture.layer(QSA_LAYER)
    lengths = [2051, 1000, 137]
    inputs = _inputs(fixture, lengths)
    x = torch.cat([row[:n] for row, n in zip(inputs, lengths)])
    reqs = [fixture.req(i, 0, n) for i, n in enumerate(lengths)]

    seen = selection_spy(monkeypatch, fixture.backend)
    batch = fixture.batch(reqs, "prefill")
    got = attn.forward(x, batch)
    _assert_selection_is_causal_prefix(seen["indices"], batch.positions)

    fixture.ctx.attn_backend = _dense_oracle(fixture)
    reference = attn.forward(x, batch)
    torch.testing.assert_close(got.float(), reference.float(), rtol=2e-2, atol=2e-2)


def _dense_oracle(fixture: Fixture):
    from freetoken.models.qwen4_exp.attention import TorchDenseQSAReference

    return TorchDenseQSAReference(
        fixture.config,
        num_slots=fixture.num_req_slots,
        max_len=4096,
        device=fixture.device,
        dtype=fixture.dtype,
    )


@requires_cuda
def test_decode_is_dense_below_the_budget(monkeypatch):
    """Prefill then five decode steps, sparse path vs the fp32 dense oracle."""
    config = parsed_config()
    fixture = Fixture(config, num_pages=128)
    attn = fixture.layer(QSA_LAYER)
    lengths, steps = [300, 411, 64], 5
    inputs = _inputs(fixture, lengths, extra=steps)
    oracle = _dense_oracle(fixture)

    reqs = [fixture.req(i, 0, n) for i, n in enumerate(lengths)]
    seen = selection_spy(monkeypatch, fixture.backend)

    steps_x = [torch.cat([row[:n] for row, n in zip(inputs, lengths)])]
    steps_x += [
        torch.stack([row[n + step] for row, n in zip(inputs, lengths)]) for step in range(steps)
    ]
    for step, x in enumerate(steps_x):
        if step:
            for req in reqs:
                fixture.step(req)
        batch = fixture.batch(reqs, "prefill" if step == 0 else "decode")
        fixture.ctx.attn_backend = fixture.backend
        got = attn.forward(x, batch)
        _assert_selection_is_causal_prefix(seen["indices"], batch.positions)
        fixture.ctx.attn_backend = oracle
        reference = attn.forward(x, batch)
        torch.testing.assert_close(got.float(), reference.float(), rtol=2e-2, atol=2e-2)


@requires_cuda
@pytest.mark.parametrize("heads", [16, 24])
def test_four_request_fp8_decode_matches_paged_reference(heads, tmp_path):
    from unittest.mock import patch

    from freetoken.kernel.triton import qsa
    from freetoken.kernel.triton.e4m3_compat import FORCE_EMU
    from freetoken.kvcache.format import FP8_PER_TOKEN_HEAD

    fixture = Fixture(parsed_config(num_q=heads), num_pages=12, kv_format=FP8_PER_TOKEN_HEAD)
    gen = torch.Generator(device=fixture.device).manual_seed(73)
    lengths = [15, 64, 96, 130]
    reqs = [fixture.req(slot, 0, length) for slot, length in zip([3, 1, 0, 2], lengths)]
    for req in reqs:
        fixture.step(req)
    batch = fixture.batch(reqs, "decode")
    fixture.backend.qsa_plan(QSA_LAYER, batch)

    pool = fixture.pool
    k, v = (cache(QSA_LAYER).flatten(0, 1) for cache in (pool.k_cache, pool.v_cache))
    ks, vs = pool.k_scale(QSA_LAYER), pool.v_scale(QSA_LAYER)
    for codes, scales in ((k, ks), (v, vs)):
        values = torch.randn(codes.shape, device=fixture.device, generator=gen)
        codes.copy_(values.to(torch.float8_e4m3fn).view(torch.uint8))
        scales.uniform_(0, 1, generator=gen)
    q = torch.randn(4, heads, 256, device=fixture.device, dtype=fixture.dtype, generator=gen)
    indices = torch.full((4, 81), -1, device=fixture.device, dtype=torch.int32)
    expected = torch.empty_like(q, dtype=torch.float32)
    for row, (req, position) in enumerate(zip(reqs, lengths)):
        selected = torch.randperm(position + 1, device=fixture.device, generator=gen)[:81]
        indices[row, :selected.numel()] = selected
        slots = fixture.page_table[req.table_idx, selected].long()
        keys = (k[slots].view(torch.float8_e4m3fn).float() * ks[slots]).repeat_interleave(heads // 2, dim=1)
        values = (v[slots].view(torch.float8_e4m3fn).float() * vs[slots]).repeat_interleave(heads // 2, dim=1)
        scores = torch.einsum("hd,shd->hs", q[row].float(), keys) * 256**-0.5
        expected[row] = torch.einsum("hs,shd->hd", scores.softmax(-1), values)

    props = torch.cuda.get_device_properties(q.device)
    expect_hip = (
        torch.version.hip is not None and not FORCE_EMU
        and getattr(props, "gcnArchName", "").partition(":")[0] == "gfx1100"
    )
    if expect_hip:
        from freetoken.kernel import jit

        try:
            jit._hipcc()
        except (FileNotFoundError, PermissionError):
            expect_hip = False
    with (
        patch.dict("os.environ", FREETOKEN_JIT_CACHE_DIR=str(tmp_path)),
        patch.object(qsa, "qsa_sparse_paged_attention", wraps=qsa.qsa_sparse_paged_attention) as fallback,
    ):
        result = fixture.backend.qsa_attend(q, indices, QSA_LAYER, batch)
    assert fallback.call_count == (0 if expect_hip else 1), "unexpected four-row FP8 QSA dispatch"
    torch.testing.assert_close(result.float(), expected, atol=0.02 * expected.abs().max().item(), rtol=0.02)
    if expect_hip:
        md = batch.attn_metadata
        generic = qsa.qsa_sparse_paged_attention(
            q, pool.k_cache(QSA_LAYER), pool.v_cache(QSA_LAYER), indices, md.block_table, md.token_to_req,
            kv_format=pool.kv_format, k_scale=ks, v_scale=vs, positions=batch.positions,
        )
        assert torch.equal(result.view(torch.int16), generic.view(torch.int16))


@requires_cuda
def test_flashinfer_dense_matches_the_sparse_path():
    """The engine's dense FULL backend over the same pool, as an independent oracle."""
    pytest.importorskip("flashinfer")
    from freetoken.attention.fi import FlashInferBackend

    config = parsed_config()
    fixture = Fixture(config, num_pages=64)
    attn = fixture.layer(QSA_LAYER)
    length = 500
    x = _inputs(fixture, [length])[0]
    req = fixture.req(0, 0, length)
    got = attn.forward(x, fixture.batch([req], "prefill"))

    dense = FlashInferBackend(config)
    oracle = _dense_oracle(fixture)
    kv = {}

    def prepare(attn, index, layer_id, batch):
        q, kv["k"], kv["v"], gate = oracle.project(attn, batch)
        return q, gate

    fixture.ctx.attn_backend = SimpleNamespace(
        qsa_plan=lambda layer_id, batch: None,
        qsa_prepare=prepare,
        qsa_select=lambda layer_id, batch: None,
        qsa_attend=lambda q, indices, layer_id, batch: dense.forward(
            q, kv["k"], kv["v"], layer_id, batch
        ),
    )
    batch = fixture.batch([req], "prefill")
    dense.prepare_metadata(batch)
    reference = attn.forward(x, batch)
    torch.testing.assert_close(got.float(), reference.float(), rtol=2e-2, atol=2e-2)


@requires_cuda
@pytest.mark.parametrize("cut", [1001, 4096, 4097], ids=["unaligned", "page-boundary", "boundary+1"])
def test_chunked_prefill_matches_one_shot(cut: int, monkeypatch):
    """Cut points that are not multiples of index_ratio exercise the dual-source compress."""
    config = parsed_config()
    fixture = Fixture(config, num_pages=512)
    attn = fixture.layer(QSA_LAYER)
    length = 5000
    x = _inputs(fixture, [length])[0]
    seen = selection_spy(monkeypatch, fixture.backend)

    one_shot = attn.forward(x, fixture.batch([fixture.req(0, 0, length)], "prefill"))
    one_shot_indices = seen["indices"]
    head = fixture.req(1, 0, cut)
    attn.forward(x[:cut], fixture.batch([head], "prefill"))
    tail = fixture.req(1, cut, length)
    got = attn.forward(x[cut:], fixture.batch([tail], "prefill"))
    assert torch.equal(seen["indices"], one_shot_indices[cut:])
    # NOTE: cuBLAS may take another algorithm (split-K on sm_89) for the shorter tail, so the bf16 projections can differ by an ulp
    torch.testing.assert_close(got, one_shot[cut:], rtol=2**-6, atol=2**-10)


@requires_cuda
@pytest.mark.parametrize("rows_per_req", [1, 4], ids=["decode", "verify"])
def test_decode_graph_replay_matches_eager(rows_per_req):
    config = parsed_config()
    # the pending ring holds the rows a verify may reject
    fixture = Fixture(config, num_pages=256, num_speculative_tokens=rows_per_req - 1)
    attn = fixture.layer(QSA_LAYER)
    lengths, steps = [300, 411], 4
    bs, phase = len(lengths), "decode" if rows_per_req == 1 else "verify"
    inputs = _inputs(fixture, lengths, extra=steps * rows_per_req)
    reqs = [fixture.req(i, 0, n) for i, n in enumerate(lengths)]
    attn.forward(
        torch.cat([row[:n] for row, n in zip(inputs, lengths)]),
        fixture.batch(reqs, "prefill"),
    )

    fixture.backend.init_capture_graph(max_seq_len=fixture.page_table.shape[1], bs_list=[bs], rows_per_req=rows_per_req)
    dummy = SimpleNamespace(
        table_idx=fixture.num_req_slots - 1, cached_len=1, device_len=1 + rows_per_req, extend_len=rows_per_req
    )
    rows = bs * rows_per_req
    static = {
        "x": torch.zeros(rows, config.hidden_size, device=fixture.device, dtype=fixture.dtype),
        "positions": torch.zeros(rows, dtype=torch.int32, device=fixture.device),
        "out_loc": torch.zeros(rows, dtype=torch.int32, device=fixture.device),
    }
    capture_batch = SimpleNamespace(
        padded_reqs=[dummy] * bs, reqs=[dummy] * bs, phase=phase, size=bs, padded_size=bs,
        is_prefill=False, is_decode=rows_per_req == 1, positions=static["positions"],
        get_attn_positions=lambda: static["positions"],
        out_loc=static["out_loc"], attn_metadata=None, active_table_idx=None,
    )
    fixture.backend.prepare_for_capture(capture_batch)
    attn.forward(static["x"], capture_batch)  # warmup, same metadata object as the capture
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured_out = attn.forward(static["x"], capture_batch)
    torch.cuda.synchronize()

    for step in range(steps):
        for req in reqs:
            fixture.step(req, rows_per_req)
        start = step * rows_per_req
        x = torch.cat([row[n + start : n + start + rows_per_req] for row, n in zip(inputs, lengths)])
        batch = fixture.batch(reqs, phase)
        static["x"].copy_(x)
        static["positions"].copy_(batch.positions)
        static["out_loc"].copy_(batch.out_loc)
        fixture.backend.prepare_for_replay(batch)
        # replay must stage into the captured buffers, never reallocate them
        md = batch.attn_metadata
        assert md.block_table.data_ptr() == fixture.backend._graph["block_table"].data_ptr()
        graph.replay()
        replayed = captured_out.clone()
        eager = attn.forward(x, fixture.batch(reqs, phase))
        assert torch.equal(replayed, eager), f"graph replay diverged at {phase} step {step}"


@requires_cuda
def test_verify_after_rejected_rows_compresses_like_decode():
    """A verify whose last rows get rejected must leave the pending ring able to close the open group: the next verify compresses it as decode steps do."""
    config = parsed_config()
    rows, ratio = 4, config.qwen4_args.index_ratio
    fixture = Fixture(config, num_pages=64, num_speculative_tokens=rows - 1)
    attn = fixture.layer(QSA_LAYER)
    # group 300..303 is open after the prompt, its first member in the ring
    length = 301
    x = _inputs(fixture, [length], extra=rows + 1)[0]
    spec, decode = fixture.req(0, 0, length), fixture.req(1, 0, length)
    attn.forward(torch.cat([x[:length]] * 2), fixture.batch([spec, decode], "prefill"))
    # verify 301..304 and keep only 301, then verify 302..305, which closes the group at 303
    fixture.step(spec, rows)
    attn.forward(x[length : length + rows], fixture.batch([spec], "verify"))
    spec.device_len = length + 1
    fixture.step(spec, rows)
    attn.forward(x[length + 1 : length + 1 + rows], fixture.batch([spec], "verify"))
    for position in range(length, length + 3):
        fixture.step(decode)
        attn.forward(x[position : position + 1], fixture.batch([decode], "decode"))

    group = length - length % ratio
    slab = fixture.pool.cmp_k_cache(0)
    got, want = (slab[int(fixture.page_table[r.table_idx, group]) // ratio].float() for r in (spec, decode))
    torch.testing.assert_close(got, want, rtol=2e-2, atol=2e-2)


@requires_cuda
def test_row_chunked_scoring_matches_one_chunk(monkeypatch):
    """The scoring workspace bound splits long prefills into row chunks."""
    import freetoken.attention.qsa_sparse as qsa_sparse

    config = parsed_config()
    fixture = Fixture(config, num_pages=64)
    attn = fixture.layer(QSA_LAYER)
    length = 600
    x = _inputs(fixture, [length])[0]
    whole = attn.forward(x, fixture.batch([fixture.req(0, 0, length)], "prefill"))

    columns = fixture.page_table.shape[1] // config.qwen4_args.index_ratio
    monkeypatch.setattr(qsa_sparse, "_LOGITS_WORKSPACE_BYTES", 64 * columns * 4)
    chunked = attn.forward(x, fixture.batch([fixture.req(1, 0, length)], "prefill"))
    assert torch.equal(chunked, whole)


@requires_cuda
def test_two_qsa_layers_keep_separate_slab_slots(monkeypatch):
    """Both QSA layers of one forward must hit their own slab slot and ring slice."""
    config = parsed_config(num_layers=8)
    assert config.attention_groups[1].layer_ids == (3, 7)
    fixture = Fixture(config, num_pages=64)
    layers = [fixture.layer(layer_id, seed=layer_id) for layer_id in (3, 7)]
    oracle = _dense_oracle(fixture)
    lengths, steps = [200, 71], 3
    inputs = _inputs(fixture, lengths, extra=steps)
    reqs = [fixture.req(i, 0, n) for i, n in enumerate(lengths)]

    xs = [torch.cat([row[:n] for row, n in zip(inputs, lengths)])]
    xs += [torch.stack([row[n + step] for row, n in zip(inputs, lengths)]) for step in range(steps)]
    for step, x in enumerate(xs):
        if step:
            for req in reqs:
                fixture.step(req)
        batch = fixture.batch(reqs, "prefill" if step == 0 else "decode")
        for attn in layers:
            fixture.ctx.attn_backend = fixture.backend
            got = attn.forward(x, batch)
            fixture.ctx.attn_backend = oracle
            reference = attn.forward(x, batch)
            torch.testing.assert_close(got.float(), reference.float(), rtol=2e-2, atol=2e-2)

    slab = fixture.pool.cmp_k_cache
    assert not torch.equal(slab(0), slab(1))
