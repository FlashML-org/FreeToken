"""Host bank buffers: a released bank gives its pages back to the system, not only to the
process. The converter streams bank sets larger than RAM through ``release``."""

from __future__ import annotations

import sys

import pytest
import torch

from freetoken.moe.host_banks import HostBank


def _shmem_kb() -> int:
    with open("/proc/meminfo") as f:
        for line in f:
            if line.startswith("Shmem:"):
                return int(line.split()[1])
    raise RuntimeError("no Shmem line in /proc/meminfo")


@pytest.mark.skipif(sys.platform != "linux", reason="reads /proc/meminfo")
def test_released_bank_frees_its_pages_system_wide():
    nbytes = 256 << 20
    base = _shmem_kb()
    bank = HostBank((nbytes,), torch.uint8, backing="mmap")
    bank.tensor.fill_(1)  # materialise every page of the lazy mapping
    filled = _shmem_kb()
    assert filled - base >= (nbytes >> 10) * 0.9, (base, filled)
    bank.release()
    released = _shmem_kb()
    # MADV_DONTNEED alone leaves the shared anonymous object populated; after release the
    # system-wide count must be back near the baseline, not a bank's worth above it
    assert released - base <= 32 << 10, (base, filled, released)
    assert int(bank.tensor[:4096].sum()) == 0  # a punched hole reads back as zeros
