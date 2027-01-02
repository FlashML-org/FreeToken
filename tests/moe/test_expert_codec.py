"""exp-huffman expert codec (--moe-expert-codec): the reference encoder/decoder round trip, the FTW
load that codes the banks, the GPU decode-copy kernel against the raw rows (eager and under graph
capture), and every cache copy path with the codec against the same path on the raw banks.

References: the raw fp8 bytes. Every decoded row, slot and prefill buffer must equal them bit for
bit. The real-row tests read a converted fp8_block FTW checkpoint named by FREETOKEN_FP8_FTW_MODEL.
"""

from __future__ import annotations

import os

import numpy as np
import pytest
import torch

from freetoken.distributed import set_tp_info, try_get_tp_info
from freetoken.moe import expert_codec as ec
from freetoken.moe.offload_cache import OffloadMoeCache

needs_cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
FTW = os.getenv("FREETOKEN_FP8_FTW_MODEL")
needs_ftw = pytest.mark.skipif(not FTW, reason="set FREETOKEN_FP8_FTW_MODEL to an fp8_block FTW checkpoint")


def _plain_host(shape):
    t = torch.zeros(shape, dtype=torch.uint8)
    return None, t


def _fp8(u8: torch.Tensor) -> torch.Tensor:
    return u8.view(torch.float8_e4m3fn)


def _rows(kind: str, E: int, n: int, seed: int = 0) -> torch.Tensor:
    """[E, n] fp8 rows whose exponents follow ``kind``; sign and mantissa stay uniform."""
    g = torch.Generator().manual_seed(seed)
    low = torch.randint(0, 256, (E, n), generator=g, dtype=torch.uint8) & 0x87
    if kind == "uniform":
        exp = torch.randint(0, 16, (E, n), generator=g, dtype=torch.uint8)
    elif kind == "single":
        exp = torch.full((E, n), 5, dtype=torch.uint8)
    elif kind == "skewed":
        p = torch.tensor([2.0 ** -k for k in range(16)])
        exp = torch.multinomial(p / p.sum(), E * n, replacement=True, generator=g).view(E, n).to(torch.uint8)
    else:
        raise AssertionError(kind)
    return _fp8(low | (exp << 3))


def _worst_bank(E: int, n: int, seed: int = 0) -> torch.Tensor:
    """Skewed rows, except row 0 uses only the four rarest exponents: in a bank this large each of
    its codes is 8 bits, the largest exponent region a chunk can have."""
    raw = _rows("skewed", E, n, seed).view(torch.uint8).clone()
    raw[0] = (raw[0] & 0x87) | (torch.tensor([12, 13, 14, 15], dtype=torch.uint8).repeat(n // 4) << 3)
    return _fp8(raw)


def _assert_round_trip(raw: torch.Tensor) -> ec.CodedBank:
    cb = ec.encode_bank(raw, host_alloc=_plain_host)
    for e in range(raw.shape[0]):
        assert torch.equal(cb.decode(e).view(torch.uint8), raw[e].view(torch.uint8)), e
    assert cb.stride % ec.ALIGN == 0 and cb.offsets[:, -1].max() <= cb.stride
    return cb


# Code construction


@pytest.mark.parametrize("seed", range(6))
def test_huffman_lengths_are_complete_and_limited(seed):
    rng = np.random.default_rng(seed)
    hist = (2.0 ** -rng.uniform(0, 30, 16) * 1e12).astype(np.int64)
    hist[rng.random(16) < 0.2] = 0
    hist[:2] = np.maximum(hist[:2], 1)
    lengths = ec.huffman_lengths(hist)
    used = hist > 0
    assert lengths[~used].sum() == 0 and lengths[used].min() >= 1 and lengths.max() <= ec.MAX_CODE_LEN
    # a complete prefix code: every 8-bit peek decodes to some value
    assert sum(2.0 ** -int(l) for l in lengths[used]) == 1.0
    lut = ec.decode_lut(lengths)
    assert (lut >> 4).min() >= 1


def test_single_value_histograms_still_get_a_complete_code():
    lengths = ec.huffman_lengths(np.eye(16, dtype=np.int64)[3] * 1000)
    assert lengths[3] == 1 and lengths.sum() == 2
    assert (ec.decode_lut(lengths) >> 4).min() == 1


# Reference round trip


@pytest.mark.parametrize("kind", ["uniform", "single", "skewed"])
def test_round_trip_is_bit_exact_on_synthetic_rows(kind):
    _assert_round_trip(_rows(kind, 4, 2 * ec.CHUNK))


def test_round_trip_is_bit_exact_on_the_largest_chunks():
    cb = _assert_round_trip(_worst_bank(128, ec.CHUNK))
    assert cb.lengths[12:].tolist() == [ec.MAX_CODE_LEN] * 4
    # 64 streams of 256 8-bit codes: a bitstream that 16-bit offsets in bits could not address
    assert cb.offsets[0, 1] - cb.offsets[0, 0] == ec.HEADER_BYTES + ec.CHUNK + ec.NIBBLE_BYTES
    # the decode kernel stages at most CHUNK exponent bytes, so alignment padding must never grow a chunk past this
    assert (np.diff(cb.offsets, axis=1) <= ec.HEADER_BYTES + ec.CHUNK + ec.NIBBLE_BYTES).all()


def test_round_trip_is_bit_exact_on_random_bytes():
    g = torch.Generator().manual_seed(1)
    raw = _fp8(torch.randint(0, 256, (3, ec.CHUNK), generator=g, dtype=torch.uint8))
    _assert_round_trip(raw)


def test_encode_rejects_rows_that_are_not_whole_chunks():
    with pytest.raises(ValueError, match="chunk"):
        ec.encode_bank(_fp8(torch.zeros((2, ec.CHUNK + 16), dtype=torch.uint8)))


def _ftw_rows(name: str, experts) -> torch.Tensor:
    from freetoken.checkpoint.ftw import FTWReader, _dtype_of

    reader = FTWReader(FTW)
    try:
        entry = reader.tensors[name]
        per = entry["nbytes"] // entry["shape"][0]

        def read(global_off, nbytes):
            # O_DIRECT reads need page-aligned offsets and buffers
            buf = np.empty(nbytes + 2 * 4096, dtype=np.uint8)
            off = (-buf.ctypes.data) % 4096
            reader.read_into(memoryview(buf)[off:], {"global_off": global_off, "nbytes": nbytes})
            return buf[off:off + nbytes]

        if per % 4096:  # small rows (the scales): read the whole entry
            whole = read(entry["global_off"], entry["nbytes"]).reshape(-1, per)
            out = [torch.from_numpy(whole[e].copy()) for e in experts]
        else:
            out = [torch.from_numpy(read(entry["global_off"] + e * per, per).copy()) for e in experts]
    finally:
        reader.close()
    return torch.stack(out).view(_dtype_of(entry["dtype"])).view(len(experts), *entry["shape"][1:])


@needs_ftw
@pytest.mark.needs_weights
@pytest.mark.parametrize("name", ["gate_up#L00000", "down#L00000", "gate_up#L00039"])
def test_round_trip_is_bit_exact_on_real_rows(name):
    raw = _ftw_rows(name, [0, 77, 128, 255])
    cb = _assert_round_trip(raw)
    # trained weights code well below their fp8 size (the stride only pads host memory)
    assert cb.offsets[:, -1].mean() < 0.9 * cb.row_numel


# ---------------------------------------------------------------- FTW load


def _write_bank_ftw(out_dir, banks: dict[str, list[torch.Tensor]], quant_format: str, *, flat: bool = False):
    from freetoken.checkpoint.ftw import FTWWriter, layer_bank_entry_name

    L = len(next(iter(banks.values())))
    w = FTWWriter(str(out_dir))
    for role, per_layer in banks.items():
        if flat:  # the old layout: one [L * E, ...] region per bank
            region = torch.cat([t.view(torch.uint8) for t in per_layer]).view(per_layer[0].dtype)
            w.add_tensor(role, region, kind="experts_bank")
            continue
        for layer, t in enumerate(per_layer):
            w.add_tensor(layer_bank_entry_name(role, layer), t, kind="experts_bank")
    w.finalize({"quant_format": quant_format, "expert_bank_num_layers": L})


def _fp8_block_banks(L: int, E: int) -> dict[str, list[torch.Tensor]]:
    g = torch.Generator().manual_seed(12)
    return {
        "gate_up": [_rows("skewed", E, 2 * ec.CHUNK, 30 + layer).view(E, 128, 256) for layer in range(L)],
        "gate_up_scale": [torch.randn((E, 2, 8), generator=g).to(torch.bfloat16) for _ in range(L)],
        "down": [_rows("uniform", E, ec.CHUNK, 40 + layer).view(E, 128, 128) for layer in range(L)],
        "down_scale": [torch.randn((E, 1, 8), generator=g).to(torch.bfloat16) for _ in range(L)],
    }


def test_ftw_load_codes_the_fp8_weight_banks(tmp_path, monkeypatch):
    import freetoken.checkpoint.ftw as ftw
    from freetoken.moe.host_banks import HostBank

    # every host bank stays an unpinned mmap, so the load needs no GPU
    monkeypatch.setenv("FREETOKEN_SKIP_BANK_PIN", "1")
    monkeypatch.delenv("FREETOKEN_BANK_CUDA_ALLOC", raising=False)
    released = []
    monkeypatch.setattr(HostBank, "release", lambda self: released.append(self.nbytes))
    L, E = 2, 4
    written = _fp8_block_banks(L, E)
    _write_bank_ftw(tmp_path, written, "fp8_block")
    banks = ftw.load_ftw_banks(str(tmp_path), num_layers=L, codec=ec.CODEC_NAME)
    assert banks.quant_format == "fp8_block" and set(banks.codec.banks) == set(ec.CODED_ROLES)
    for role in ec.CODED_ROLES:
        for layer in range(L):
            raw, src = written[role][layer], banks.sources[role][layer]
            assert src.is_meta and src.shape == raw.shape and src.dtype == raw.dtype, (role, layer)
            cb = banks.codec.banks[role][layer]
            for e in range(E):
                assert torch.equal(cb.decode(e).view(torch.uint8), raw[e].view(torch.uint8)), (role, layer, e)
    for role in ("gate_up_scale", "down_scale"):
        for layer in range(L):
            assert torch.equal(banks.sources[role][layer], written[role][layer]), (role, layer)
    # every scratch buffer came back to the ring and was released
    assert len(released) == min(ftw._CODEC_SCRATCH, len(ec.CODED_ROLES) * L)


def test_ftw_load_refuses_the_codec_without_per_layer_fp8_weight_banks(tmp_path):
    from freetoken.checkpoint.ftw import load_ftw_banks

    L, E = 2, 4
    bf16 = {role: [torch.zeros((E, 8, 8), dtype=torch.bfloat16) for _ in range(L)] for role in ec.CODED_ROLES}
    _write_bank_ftw(tmp_path / "bf16", bf16, "bf16")
    with pytest.raises(ValueError, match="has none"):
        load_ftw_banks(str(tmp_path / "bf16"), num_layers=L, codec=ec.CODEC_NAME)
    _write_bank_ftw(tmp_path / "flat", _fp8_block_banks(L, E), "fp8_block", flat=True)
    with pytest.raises(ValueError, match="old flat layout"):
        load_ftw_banks(str(tmp_path / "flat"), num_layers=L, codec=ec.CODEC_NAME)


# ---------------------------------------------------------------- GPU decode-copy kernel


def _kernel_setup(banks: dict[str, torch.Tensor], cache_rows: int):
    """Coded (fp8) and raw banks in pinned host memory, a slot cache per bank, and the descriptor."""
    from freetoken.kernel.expert_decode import KIND_CODED, KIND_RAW, desc_row
    from freetoken.kernel.pinned import device_ptr

    keep, rows, caches = [], [], {}
    for name, raw in banks.items():
        cache = torch.zeros((cache_rows, *raw.shape[1:]), dtype=raw.dtype, device="cuda")
        caches[name] = cache
        row = cache[0].numel() * cache.element_size()
        if raw.dtype == torch.float8_e4m3fn:
            cb = ec.encode_bank(raw)
            cb.pin()
            offsets, lut = torch.from_numpy(cb.offsets).cuda(), torch.from_numpy(cb.lut).cuda()
            keep += [cb, offsets, lut]
            rows.append(desc_row(dst=cache.data_ptr(), src=device_ptr(cb.data), src_stride=cb.stride, dst_row=row,
                                 items=cb.nchunks, offsets=offsets.data_ptr(), lut=lut.data_ptr(), kind=KIND_CODED))
        else:
            pinned = raw.pin_memory()
            keep.append(pinned)
            rows.append(desc_row(dst=cache.data_ptr(), src=device_ptr(pinned), src_stride=row, dst_row=row,
                                 items=1, kind=KIND_RAW))
    return torch.tensor(rows, dtype=torch.int64), caches, keep


def _check_slots(caches, banks, dst, src, k):
    for i in range(k):
        for name, raw in banks.items():
            got = caches[name][int(dst[i])].cpu().view(torch.uint8)
            assert torch.equal(got, raw[int(src[i])].view(torch.uint8)), (name, i)


def _synthetic_banks(E: int) -> dict[str, torch.Tensor]:
    g = torch.Generator().manual_seed(2)
    return {
        "gate_up": _worst_bank(E, 2 * ec.CHUNK, 3).view(E, 64, 512),
        "gate_up_scale": torch.randn((E, 2, 8), generator=g).to(torch.bfloat16),
        "down": _rows("uniform", E, ec.CHUNK, 5).view(E, 128, 128),
        "down_scale": torch.randn((E, 1, 8), generator=g).to(torch.bfloat16),
    }


@needs_cuda
def test_kernel_matches_raw_rows_on_synthetic_banks():
    from freetoken.kernel.expert_decode import expert_decode_copy_jit

    banks = _synthetic_banks(128)
    desc, caches, _keep = _kernel_setup(banks, 12)
    dst = torch.tensor([3, 0, 7, 11, 5, 1, 2, 9], dtype=torch.int32, device="cuda")
    # expert 0 carries the largest chunks the format allows
    src = torch.tensor([0, 127, 64, 5, 3, 2, 1, 90], dtype=torch.int32, device="cuda")
    for max_blocks in (0, 1, 7):  # full grid, and grids that loop over many items per warp
        for c in caches.values():
            c.zero_()
        expert_decode_copy_jit(desc, dst, src, torch.tensor([8], dtype=torch.int64, device="cuda"), max_blocks=max_blocks)
        torch.cuda.synchronize()
        _check_slots(caches, banks, dst, src, 8)


@needs_cuda
@needs_ftw
@pytest.mark.needs_weights
def test_kernel_matches_raw_rows_on_real_experts_under_graph_capture():
    from freetoken.kernel.expert_decode import expert_decode_copy_jit

    experts = list(range(3, 256, 32))
    banks = {name: _ftw_rows(f"{name}#L00001", experts) for name in ("gate_up", "gate_up_scale", "down", "down_scale")}
    C = 12
    desc, caches, _keep = _kernel_setup(banks, C)
    dst = torch.arange(8, dtype=torch.int32, device="cuda")
    src = torch.arange(8, dtype=torch.int32, device="cuda")
    num = torch.tensor([8], dtype=torch.int64, device="cuda")
    expert_decode_copy_jit(desc, dst, src, num)
    torch.cuda.synchronize()
    _check_slots(caches, banks, dst, src, 8)

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        expert_decode_copy_jit(desc, dst, src, num)
    gen = torch.Generator().manual_seed(3)
    for rep in range(6):
        for c in caches.values():
            c.zero_()
        k = rep % 4 * 2 + 1 if rep < 5 else 0
        dst.copy_(torch.randperm(C, generator=gen)[:8].to(torch.int32))
        src.copy_(torch.randint(0, 8, (8,), generator=gen).to(torch.int32))
        num.fill_(k)
        graph.replay()
        torch.cuda.synchronize()
        _check_slots(caches, banks, dst, src, k)
        written = set(dst[:k].tolist())
        for slot in set(range(C)) - written:  # nothing past num is touched
            assert all(int(c[slot].view(torch.uint8).count_nonzero()) == 0 for c in caches.values()), (rep, slot)


# Offload cache paths


def _init_tp():
    if try_get_tp_info() is None:
        set_tp_info(rank=0, size=1)


def _fp8_sources(L: int, E: int) -> dict[str, list[torch.Tensor]]:
    """fp8_block banks with one-chunk weight rows; exponents skewed like trained weights."""
    g = torch.Generator().manual_seed(9)
    out = {"gate_up": [], "gate_up_scale": [], "down": [], "down_scale": []}
    for layer in range(L):
        out["gate_up"].append(_rows("skewed", E, ec.CHUNK, 10 + layer).view(E, 64, 256).pin_memory())
        out["down"].append(_rows("skewed" if layer else "uniform", E, ec.CHUNK, 20 + layer).view(E, 128, 128).pin_memory())
        out["gate_up_scale"].append(torch.randn((E, 1, 8), generator=g).to(torch.bfloat16).pin_memory())
        out["down_scale"].append(torch.randn((E, 1, 8), generator=g).to(torch.bfloat16).pin_memory())
    return out


def _pair(L, E, C, *, policy="lru", **kw):
    """The same cache twice over the same banks: plain copies, and coded rows."""
    _init_tp()
    sources = _fp8_sources(L, E)
    codec, coded_sources = ec.encode_sources(sources)
    caches = []
    for srcs, cd in ((sources, None), (coded_sources, codec)):
        cache = OffloadMoeCache(num_layers=L, num_experts=E, cache_size=C, device=torch.device("cuda"),
                                cache_policy=policy, quant_format="fp8_block", **kw)
        cache.set_bank_sources(srcs, codec=cd)
        caches.append(cache)
    return caches[0], caches[1], sources


def _check_resident(cache, sources):
    owners = cache.id_of_slot.cpu().tolist()
    for s, fid in enumerate(owners):
        if fid < 0:
            continue
        layer, e = divmod(fid, cache.num_experts)
        for name, view in zip(cache.bank_schema, cache.pool_bank_views(layer)):
            got = view[s].cpu().view(torch.uint8)
            assert torch.equal(got, sources[name][layer][e].view(torch.uint8)), (s, fid, name)


def _same_slots(a, b):
    assert torch.equal(a.id_of_slot, b.id_of_slot)
    for name in a.bank_schema:
        assert torch.equal(a.bank_caches[name].view(torch.uint8), b.bank_caches[name].view(torch.uint8)), name


@needs_cuda
def test_codec_cache_refuses_what_it_cannot_serve():
    _init_tp()
    sources = _fp8_sources(2, 16)
    codec, coded_sources = ec.encode_sources(sources)
    cache = OffloadMoeCache(num_layers=2, num_experts=16, cache_size=24, device=torch.device("cuda"),
                            quant_format="fp8_block", decode_target="hybrid")
    with pytest.raises(ValueError, match="GPU offload decode"):
        cache.set_bank_sources(coded_sources, codec=codec)
    cache = OffloadMoeCache(num_layers=2, num_experts=16, cache_size=40, device=torch.device("cuda"),
                            quant_format="fp8_block", cache_policy="lrfu")
    cache.set_bank_sources(coded_sources, codec=codec)
    with pytest.raises(ValueError, match="NVMe"):
        cache.set_pool(object(), service=False)


@needs_cuda
def test_codec_grid_caps_follow_the_sm_count(monkeypatch):
    real = torch.cuda.get_device_properties

    class _Props:
        # a 24-SM GPU; every other property is the real device's
        multi_processor_count = 24

        def __init__(self, props):
            self._props = props

        def __getattr__(self, name):
            return getattr(self._props, name)

    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda device=None: _Props(real(device)))
    _plain, coded, _sources = _pair(2, 16, 24)
    assert (coded.codec_prefetch_blocks, coded.codec_prefill_blocks) == (18, 12)


@needs_cuda
def test_ensure_and_copy_missing_through_the_codec_match_the_plain_copy():
    L, E, C, K = 3, 16, 24, 6
    plain, coded, sources = _pair(L, E, C)
    gen = torch.Generator().manual_seed(4)
    for step in range(30):
        for layer in range(L):
            ids = torch.randint(0, E, (1, K), generator=gen).to(torch.int32)
            for cache in (plain, coded):
                cache.ensure_experts(layer, ids.clone().cuda())
                cache.copy_missing()
        torch.cuda.synchronize()
        _same_slots(plain, coded)
    _check_resident(coded, sources)


@needs_cuda
def test_captured_decode_through_the_codec_keeps_every_slot_correct_across_rebuild():
    L, E, C, K = 3, 16, 24, 6
    _plain, cache, sources = _pair(L, E, C)
    for size in (C, 28):
        if size != C:
            cache.rebuild(size)  # new slot caches: the descriptors must follow them
        ids_static = [torch.zeros((1, K), dtype=torch.int32, device="cuda") for _ in range(L)]
        gen = torch.Generator().manual_seed(size)

        def feed():
            for layer in range(L):
                ids_static[layer].copy_(torch.randperm(E, generator=gen)[:K].view(1, K).to(torch.int32))

        def step():
            for layer in range(L):
                cache.ensure_experts(layer, ids_static[layer])
                cache.copy_missing()

        feed()
        step()
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            step()
        for _ in range(12):
            feed()
            graph.replay()
            torch.cuda.synchronize()
            _check_resident(cache, sources)


@needs_cuda
def test_materialized_prefill_layers_through_the_codec_match_the_raw_banks():
    # prefill without overlap: the whole layer lands in slots [0, E) through copy_missing
    L, E, C, K = 3, 16, 24, 6
    plain, coded, sources = _pair(L, E, C, prefill_overlap=False)
    gen = torch.Generator().manual_seed(7)
    for rnd in range(2):
        for layer in range(L):
            for cache in (plain, coded):
                cache.materialize_layer(layer)
                cache.copy_missing()
            torch.cuda.synchronize()
            for name, view in zip(coded.bank_schema, coded.stage_views(layer, 0)):
                assert torch.equal(view.cpu().view(torch.uint8), sources[name][layer].view(torch.uint8)), (rnd, layer, name)
            _same_slots(plain, coded)
        # decode steps between prompts leave a mixed cache for the next materialize to evict
        for layer in range(L):
            ids = torch.randint(0, E, (1, K), generator=gen).to(torch.int32)
            for cache in (plain, coded):
                cache.ensure_experts(layer, ids.clone().cuda())
                cache.copy_missing()
        torch.cuda.synchronize()
        _same_slots(plain, coded)
        _check_resident(coded, sources)


def _identity_prefetcher(cache, KP, B):
    from freetoken.moe.prefetch import RouterPrefetcher, TargetRouter

    eye = torch.eye(cache.num_experts, dtype=torch.bfloat16, device=cache.device)
    preds = [TargetRouter(weight=eye.clone()) for _ in range(cache.num_layers - 1)] + [None]
    return RouterPrefetcher(cache, preds, candidates=KP, budget=B)


def _one_hot(ids, E):
    h = torch.zeros((1, E), dtype=torch.bfloat16, device="cuda")
    h[0, ids.view(-1).long()] = 1.0
    return h


@needs_cuda
@pytest.mark.parametrize("captured", [False, True])
def test_router_prefetch_through_the_codec_matches_the_plain_path(captured):
    L, E, C, K = 4, 16, 32, 4
    plain, coded, sources = _pair(L, E, C, policy="lrfu")
    for cache in (plain, coded):
        cache.prefetcher = _identity_prefetcher(cache, KP=K, B=3)
    ids_static = [torch.zeros((1, K), dtype=torch.int32, device="cuda") for _ in range(L)]
    hid_static = [torch.zeros((1, E), dtype=torch.bfloat16, device="cuda") for _ in range(L)]
    gen = torch.Generator().manual_seed(6)

    def feed():
        ids = [torch.randint(0, E, (1, K), generator=gen).to(torch.int32) for _ in range(L)]
        for layer in range(L):
            ids_static[layer].copy_(ids[layer])
            nxt = ids[layer + 1] if layer + 1 < L else ids[layer]
            noisy = torch.cat([nxt.view(-1)[:2], torch.randint(0, E, (2,), generator=gen).to(torch.int32)])
            hid_static[layer].copy_(_one_hot(noisy, E))

    def run(cache, ids, hid):
        for layer in range(L):
            cache.ensure_experts(layer, ids[layer])
            cache.copy_missing()
            cache.prefetcher.issue(layer, hid[layer])
            cache.prefetcher.wait(layer)

    graphs = {}
    if captured:
        feed()
        per = {id(c): ([i.clone() for i in ids_static], [h.clone() for h in hid_static]) for c in (plain, coded)}
        for cache in (plain, coded):
            ids, hid = per[id(cache)]
            run(cache, ids, hid)
            torch.cuda.synchronize()
            graphs[id(cache)] = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graphs[id(cache)]):
                run(cache, ids, hid)
    for _ in range(20):
        feed()
        for cache in (plain, coded):
            if captured:
                ids, hid = per[id(cache)]
                for dst, src in zip(ids + hid, ids_static + hid_static):
                    dst.copy_(src)
                graphs[id(cache)].replay()
            else:
                run(cache, [i.clone() for i in ids_static], hid_static)
        torch.cuda.synchronize()
        _same_slots(plain, coded)
        _check_resident(coded, sources)
    assert coded.prefetcher.issued_total() == plain.prefetcher.issued_total() > 0


@needs_cuda
@pytest.mark.parametrize("hit_d2d", [False, True])
def test_prefill_layers_through_the_codec_match_the_raw_banks(hit_d2d):
    if hit_d2d and (torch.version.cuda is None or int(torch.version.cuda.split(".")[0]) < 13):
        pytest.skip("the hit-D2D split needs cudaMemcpyBatchAsync (CUDA >= 13.0)")
    L, E, C, K = 3, 16, 48, 6
    _plain, cache, sources = _pair(L, E, C, prefill_overlap=True, prefill_hit_d2d=hit_d2d)
    gen = torch.Generator().manual_seed(8)
    for rnd in range(3):
        # decode steps leave experts resident past the double buffer: the split gathers those
        for _ in range(4):
            for layer in range(L):
                cache.ensure_experts(layer, torch.randint(0, E, (1, K), generator=gen).to(torch.int32).cuda())
                cache.copy_missing()
        cache.begin_prefill()
        for layer in range(L):
            cache.prefetch_prefill_layer(layer)
            cache.prefetch_prefill_layer(layer + 1)
            views = cache.wait_prefill_layer(layer)
            torch.cuda.synchronize()
            for name, view in zip(cache.bank_schema, views):
                assert torch.equal(view.cpu().view(torch.uint8), sources[name][layer].view(torch.uint8)), (rnd, layer, name)
            cache.release_prefill_layer(layer)
        _check_resident(cache, sources)
    if hit_d2d:
        assert cache.prefill_hit_rows > 0


def test_engine_refuses_the_codec_where_no_copy_path_decodes_it():
    from types import SimpleNamespace as NS

    from freetoken.engine.engine import _check_expert_codec

    cfg = NS(moe_strategy="hybrid", use_dummy_weight=True, model_path="", tp_info=NS(size=2), moe_expert_codec="exp-huffman")
    with pytest.raises(ValueError) as exc:
        _check_expert_codec(cfg, "hybrid", frozenset())
    for need in ("GPU offload decode", "real weights", "fp8_block FTW checkpoint", "single GPU"):
        assert need in str(exc.value), need


def _resolve_strategy(monkeypatch, strategy, *, unified=False, codec="exp-huffman", **options):
    from types import SimpleNamespace as NS

    import freetoken.engine.engine as eng
    import freetoken.moe.cpu_executor as cpu_executor
    from freetoken.distributed import DistributedInfo
    from freetoken.engine.config import EngineConfig

    monkeypatch.setattr(eng, "_is_unified_memory_gpu", lambda index=None: unified)
    monkeypatch.setattr(eng, "_fused_resident_ok", lambda model_config: True)
    monkeypatch.setattr(cpu_executor, "compiled_extension_supports", lambda act: True)
    config = EngineConfig(model_path="/tmp/freetoken-test-model", tp_info=DistributedInfo(rank=0, size=1),
                          dtype=torch.float16, attention_backend="triton",
                          moe_cache_size=24, moe_strategy=strategy,
                          moe_expert_codec=codec, **options)
    object.__setattr__(config, "model_config", NS(has_swa_attention=False, has_linear_attention=False, is_moe=True,
                                                  num_layers=10, num_moe_layers=10, num_experts=8,
                                                  expert_quant="fp8_block", moe_strategy=strategy))
    eng._adjust_config(config)
    return config.moe_strategy


@pytest.mark.parametrize("unified", [True, False])
def test_auto_strategy_stays_on_offload_under_the_codec(monkeypatch, unified):
    # Auto normally selects resident experts on unified memory. The codec requires offload.
    expected = "fused" if unified else "offload"
    assert _resolve_strategy(monkeypatch, "auto", unified=unified, codec="none") == expected
    assert _resolve_strategy(monkeypatch, "auto", unified=unified) == "offload"


@pytest.mark.parametrize("strategy", ["fused", "cpu", "hybrid"])
def test_explicit_strategies_without_offload_copies_refuse_the_codec(monkeypatch, strategy):
    with pytest.raises(ValueError, match="needs --moe-strategy offload"):
        _resolve_strategy(monkeypatch, strategy)


@pytest.mark.parametrize("option", [
    {"moe_cache_policy": "lrfu"},
    {"moe_expert_source": "disk", "moe_cache_policy": "lrfu"},
    {"moe_prefetch": "router", "moe_cache_policy": "lrfu"},
])
def test_unified_auto_preserves_requested_slots(monkeypatch, option):
    assert _resolve_strategy(monkeypatch, "auto", unified=True, codec="none", **option) == "offload"
