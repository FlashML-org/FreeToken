"""``ExpertStore`` (``kernel/csrc/row_store``): multi-page rows byte-exact into page-aligned
destinations, sub-page rows through the bounce, both readers, and geometry checks."""

from __future__ import annotations

import pytest
import torch

_row_store = pytest.importorskip("freetoken.kernel._row_store")

from freetoken.checkpoint.ftw import ALIGN, ExpertExtents  # noqa: E402
from freetoken.kernel.expert_store import stage_rows  # noqa: E402
from tests.checkpoint.test_ftw_extents import E, L, _write  # noqa: E402


def _aligned(nbytes: int) -> tuple[torch.Tensor, int]:
    """A uint8 buffer and the page-aligned address of its first page."""
    buf = torch.zeros(nbytes + ALIGN, dtype=torch.uint8)
    addr = buf.data_ptr()
    pad = (-addr) % ALIGN
    return buf, addr + pad


@pytest.mark.parametrize("use_io_uring", [True, False])
def test_direct_and_bounce_rows_come_back_bitwise(tmp_path, use_io_uring):
    packed, scale = _write(tmp_path, seed=5)
    ex = ExpertExtents(str(tmp_path), num_layers=L)
    store = _row_store.ExpertStore(paths=list(ex.paths), use_io_uring=use_io_uring, chunk_bytes=ALIGN)
    assert store.chunk_bytes == ALIGN  # one-page chunks: a 2-page row becomes two reads
    n = L * E
    dbuf, daddr = _aligned(n * 2 * ALIGN)
    sbuf = torch.zeros(n * 96, dtype=torch.uint8)
    items = []
    for i, (layer, expert) in enumerate((l, e) for l in range(L) for e in range(E)):
        items.append(("gate_up", layer, expert, daddr + i * 2 * ALIGN))
        items.append(("gate_up_scale", layer, expert, sbuf.data_ptr() + i * 96))
    assert stage_rows(store, ex, items) == 2 * n
    flag = torch.zeros(1, dtype=torch.int64)
    store.flush(flag.data_ptr())
    assert int(flag[0]) == 1
    pad = daddr - dbuf.data_ptr()
    got_packed = dbuf[pad:pad + n * 2 * ALIGN].view(L, E, 2 * ALIGN)
    assert torch.equal(got_packed, packed)
    assert torch.equal(sbuf.view(L, E, 96), scale)
    assert "O_DIRECT" in store.io_backend() or "buffered" in store.io_backend()


def test_geometry_is_checked_before_any_io(tmp_path):
    _write(tmp_path)
    ex = ExpertExtents(str(tmp_path), num_layers=L)
    store = _row_store.ExpertStore(paths=list(ex.paths), use_io_uring=False)
    buf, addr = _aligned(4 * ALIGN)
    bad = torch.tensor([[0, 0, 2 * ALIGN, addr + 1, 0]], dtype=torch.int64)  # unaligned direct dst
    with pytest.raises(RuntimeError, match="page-aligned"):
        store.stage(bad.data_ptr(), 1)
    bad = torch.tensor([[7, 0, ALIGN, addr, 0]], dtype=torch.int64)  # no such file
    with pytest.raises(IndexError):
        store.stage(bad.data_ptr(), 1)
    bad = torch.tensor([[0, 0, ALIGN, addr, 2]], dtype=torch.int64)  # unknown mode
    with pytest.raises(RuntimeError, match="mode"):
        store.stage(bad.data_ptr(), 1)
    with pytest.raises(RuntimeError, match="page multiple"):
        _row_store.ExpertStore(paths=list(ex.paths), use_io_uring=False, chunk_bytes=100)
    # a batch with one bad request queues nothing: the valid row before it is not read either
    mixed = torch.tensor([[0, 0, ALIGN, addr, 0], [0, 0, ALIGN, addr + ALIGN + 1, 0]], dtype=torch.int64)
    with pytest.raises(RuntimeError, match="page-aligned"):
        store.stage(mixed.data_ptr(), 2)
    flag = torch.zeros(1, dtype=torch.int64)
    store.flush(flag.data_ptr())
    assert int(flag[0]) == 1 and int(buf.sum()) == 0


def test_a_truncated_shard_raises_instead_of_loading_garbage(tmp_path):
    _write(tmp_path)
    ex = ExpertExtents(str(tmp_path), num_layers=L)
    last = ex.paths[-1]
    with open(last, "r+b") as f:
        f.truncate(ALIGN)  # keep one page so the open succeeds
    store = _row_store.ExpertStore(paths=list(ex.paths), use_io_uring=False)
    file, off, length = ex.extent("gate_up", L - 1).row(E - 1)
    buf, addr = _aligned(length)
    req = torch.tensor([[file, off, length, addr, 0]], dtype=torch.int64)
    with pytest.raises((IndexError, RuntimeError)):
        store.stage(req.data_ptr(), 1)
        store.flush(0)
