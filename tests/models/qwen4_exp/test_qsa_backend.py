"""The QSA backend behind the real Qwen4ExpAttention layer.

(a) dense-oracle equivalence -- while a request sees at most ``index_budget + index_ratio - 1``
    tokens every complete block is selected, so QSA IS dense attention: the selection must be
    exactly the causal prefix and the layer output must match ``TorchDenseQSAReference`` (fp32)
    and a flashinfer dense run over the same pool;
(b) chunked prefill at unaligned cut points equals one-shot prefill (the dual-source compress);
(c) a captured decode or verify replay equals the eager step.

(b) and (c) also run over a host-placed pool (``--kv-placement host``): the same bytes reach the
same attend kernel from host memory, the prefill window or the decode hot cache, so its outputs
must equal the device pool's (a prefill folded over several window passes within rounding). The
host-hot pool also runs in each quantized KV format against a device pool in the same format: the
window and the hot fill must copy the scale banks with the codes.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from .common import Fixture, requires_cuda, parsed_config, selection_spy

QSA_LAYER = 3
PLACEMENTS = ["device", "host", "host-hot"]
QUANTIZED = ("fp8_per_token_head", "int8_per_token_head", "nvfp4")
# (placement, KV format): every placement in bf16, and the hot cache in each quantized format
PLACED_FORMATS = [pytest.param(p, "none", id=p) for p in PLACEMENTS] + [
    pytest.param("host-hot", fmt, id=f"host-hot-{fmt}") for fmt in QUANTIZED
]
CUTS = {"unaligned": 1001, "page-boundary": 4096, "boundary+1": 4097}
# the quantized formats take one cut: their scale banks pass through the same windows at every cut
CHUNKED_CASES = [
    pytest.param(cut, placement, "none", id=f"{name}-{placement}") for name, cut in CUTS.items() for placement in PLACEMENTS
] + [pytest.param(CUTS["unaligned"], "host-hot", fmt, id=f"unaligned-host-hot-{fmt}") for fmt in QUANTIZED]


def _placed(placement: str, config, kv_format: str = "none") -> dict:
    """Fixture keywords of a pool and backend at ``placement`` storing ``kv_format``. ``host``: decode
    reads in place and a prefill stages its pages in one window pass. ``host-hot``: an 8-page decode
    hot cache, and a 16-page window a 5000-token prefill needs 5 passes of."""
    from freetoken.kvcache.format import KV_FORMATS

    fmt = dict(kv_format=KV_FORMATS[kv_format])
    if placement == "device":
        return dict(pool_kwargs=fmt)
    from freetoken.attention.qsa_host import QSAHostAttnBackend

    tiers = dict(hot_tokens=0, stage_tokens=128 * 64) if placement == "host" else dict(hot_tokens=8 * 64, stage_tokens=16 * 64)
    pool = dict(placement="host", num_qo_heads=config.num_qo_heads, max_forward_rows=8192, **tiers, **fmt)
    return dict(pool_kwargs=pool, backend_cls=QSAHostAttnBackend)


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
@pytest.mark.parametrize("cut,placement,kv_format", CHUNKED_CASES)
def test_chunked_prefill_matches_one_shot(cut: int, placement: str, kv_format: str, monkeypatch):
    """Cut points that are not multiples of index_ratio exercise the dual-source compress."""
    config = parsed_config()
    length = 5000
    runs = {}
    for where in dict.fromkeys(["device", placement]):
        fixture = Fixture(config, num_pages=512, **_placed(where, config, kv_format))
        attn = fixture.layer(QSA_LAYER)
        x = _inputs(fixture, [length])[0]
        seen = selection_spy(monkeypatch, fixture.backend)

        whole = fixture.req(0, 0, length)
        whole.can_decode = True
        one_shot = attn.forward(x, fixture.batch([whole], "prefill"))
        one_shot_indices = seen["indices"]
        head = fixture.req(1, 0, cut)
        head.can_decode = False  # a ChunkedReq
        attn.forward(x[:cut], fixture.batch([head], "prefill"))
        tail = fixture.req(1, cut, length)
        tail.can_decode = True
        got = attn.forward(x[cut:], fixture.batch([tail], "prefill"))
        assert torch.equal(seen["indices"], one_shot_indices[cut:])
        # NOTE: cuBLAS may take another algorithm (split-K on sm_89) for the shorter tail, so the bf16 projections can differ by an ulp
        torch.testing.assert_close(got, one_shot[cut:], rtol=2**-6, atol=2**-10)
        runs[where] = (one_shot, got)
    for got, want in zip(runs[placement], runs["device"]):
        if placement == "host-hot":
            # several window passes fold by log2-sum-exp in fp32, then round once to bf16
            torch.testing.assert_close(got, want, rtol=2**-6, atol=2**-10)
        else:
            assert torch.equal(got, want), f"{placement} pool diverged from the device pool"


@requires_cuda
@pytest.mark.parametrize("placement,kv_format", PLACED_FORMATS)
@pytest.mark.parametrize("rows_per_req", [1, 4], ids=["decode", "verify"])
def test_decode_graph_replay_matches_eager(rows_per_req, placement, kv_format):
    config = parsed_config()
    lengths, steps = [300, 411], 4
    bs, phase = len(lengths), "decode" if rows_per_req == 1 else "verify"
    runs = {}
    for where in dict.fromkeys(["device", placement]):
        # the pending ring holds the rows a verify may reject
        fixture = Fixture(config, num_pages=256, num_speculative_tokens=rows_per_req - 1, **_placed(where, config, kv_format))
        attn = fixture.layer(QSA_LAYER)
        inputs = _inputs(fixture, lengths, extra=steps * rows_per_req)
        reqs = [fixture.req(i, 0, n) for i, n in enumerate(lengths)]
        for req in reqs:
            req.can_decode = True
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

        runs[where] = []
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
            runs[where].append(replayed)
        del graph
        if where == "host-hot":
            assert int(fixture.pool.host_tier.stats[:, 1].sum()) > 0, "no decode read came from the hot cache"
    for step, (got, want) in enumerate(zip(runs[placement], runs["device"])):
        assert torch.equal(got, want), f"{placement} pool diverged from the device pool at {phase} step {step}"


@requires_cuda
def test_reallocated_page_never_reads_its_old_hot_copy():
    """A page freed and handed to another request is rewritten before it is read, so the forward
    that writes it must drop the hot slot holding the old owner's bytes."""
    config = parsed_config()
    runs = {}
    for where in ("device", "host-hot"):
        fixture = Fixture(config, num_pages=64, **_placed(where, config))
        attn = fixture.layer(QSA_LAYER)
        old, new = _inputs(fixture, [320, 320], extra=2)
        owner = fixture.req(0, 0, 320)
        owner.can_decode = True
        attn.forward(old[:320], fixture.batch([owner], "prefill"))
        for position in range(320, 322):
            fixture.step(owner)
            attn.forward(old[position : position + 1], fixture.batch([owner], "decode"))
        if where == "host-hot":
            assert int(fixture.pool.host_tier.stats[:, 1].sum()) > 0, "the old owner's pages never became hot"
        # free the owner's pages first in line, so the next request takes the same physical pages
        fixture._free[:0] = (fixture.page_table[0, : owner.device_len : 64] // 64).tolist()
        heir = fixture.req(1, 0, 320)
        heir.can_decode = True
        attn.forward(new[:320], fixture.batch([heir], "prefill"))
        runs[where] = []
        for position in range(320, 322):
            fixture.step(heir)
            runs[where].append(attn.forward(new[position : position + 1], fixture.batch([heir], "decode")))
    for step, (got, want) in enumerate(zip(runs["host-hot"], runs["device"])):
        assert torch.equal(got, want), f"decode step {step} read the old owner's bytes"


@requires_cuda
@pytest.mark.parametrize("final_chunk", [True, False], ids=["warmed", "chunked"])
def test_final_prefill_chunk_warms_the_hot_cache(final_chunk):
    """The pages a final chunk's last rows selected are hot for the first decode; a chunk that does not decode next loads none."""
    config = parsed_config()
    fixture = Fixture(config, num_pages=64, **_placed("host-hot", config))
    attn = fixture.layer(QSA_LAYER)
    x = _inputs(fixture, [320], extra=1)[0]
    req = fixture.req(0, 0, 320)
    req.can_decode = final_chunk
    attn.forward(x[:320], fixture.batch([req], "prefill"))
    hits = fixture.pool.host_tier.stats[:, 1]
    before = int(hits.sum())
    fixture.step(req)
    attn.forward(x[320:321], fixture.batch([req], "decode"))
    assert (int(hits.sum()) - before > 0) == final_chunk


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
