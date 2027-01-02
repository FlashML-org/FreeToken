"""Lossless exp-huffman codec for fp8 e4m3 expert rows (``--moe-expert-codec exp-huffman``).

In Qwen3.6-35B-A3B, FP8 exponents have about 2.6 bits of entropy. The sign
and mantissa use almost all four of their bits, so we store them together
as a raw nibble. Each bank in each layer gets its own canonical Huffman
code for the exponents, capped at eight bits per code.

The GPU decodes each row as it copies it into a slot. In the original Qwen
benchmark, the encoded payload averaged 84.6% of the raw FP8 bytes. Padded
host storage can be larger.

Rows hold a multiple of ``CHUNK`` weights. Each region starts on an ``ALIGN`` boundary.

* ``uint32 offsets[nchunks + 1]``: each chunk's start relative to the row, then the row's end.
  The GPU reads a device copy of this table (``CodedBank.offsets``), which saves a PCIe round
  trip before each chunk.
* per chunk of ``CHUNK`` weights:

  * ``uint16 stream_off[64]``: where each stream's codes start in the exponent region, in bytes;
  * the exponent region: stream ``s`` holds the codes of weights ``[256 s, 256 s + 256)`` of the
    chunk, LSB first, each code bit-reversed so an 8-bit peek indexes a 256-entry table; every
    stream starts on a byte, and zero padding after the last one aligns the chunk's end;
  * ``CHUNK / 2`` nibble bytes, ``sign << 3 | mantissa``, weight ``2j`` in the low nibble of
    byte ``j``.

Rows of one bank sit at a fixed stride, the longest row rounded up to ``ALIGN``, so row ``e``
starts at ``base + e * stride``. The GPU kernel reads only a row's own bytes, so the stride costs
host memory but no link traffic; a few experts code poorly (13 of 20480 rows in Qwen3.6-35B-A3B
exceed their fp8 size), which puts the host banks at 0.924 of the fp8 bytes.

Three choices differ from a plainer layout of 32 streams of 512 weights with uint16 bit offsets
and 16-byte alignment, measured on an A10G (PCIe 4.0) with Qwen3.6-35B-A3B:

* byte offsets, one byte-aligned start per stream: a bit offset in 16 bits cannot address a chunk
  whose codes average over 4 bits, and 1191 real chunks are such chunks;
* 128-byte alignment: the GPU fetches host memory in 128-byte lines, and a copy of 8 experts
  takes 5 percent longer when chunks share lines, although it moves 0.4 percent fewer bytes;
* 64 streams of 256 weights: each thread decodes two streams at once, which decodes 33 percent
  faster from device memory and trims 3 percent off a one-expert copy (the last chunk's decode
  adds to every copy), for 64 more header bytes per chunk.

The banks are coded at load, with no cache on disk: on 16 cores the 40 layers load and code in
31.8 s against 30.7 s for the raw banks, because the checkpoint read bounds both.
"""

from __future__ import annotations

import os
import threading
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

import numpy as np
import torch
from numba import njit

CHUNK = 16384
STREAMS = 64
STREAM_WEIGHTS = CHUNK // STREAMS
HEADER_BYTES = 2 * STREAMS
NIBBLE_BYTES = CHUNK // 2
MAX_CODE_LEN = 8
ALIGN = 128
# expert_decode_copy.cuh stages the exponent region, padding included, in CHUNK bytes of shared
# memory: that holds only while ALIGN (a multiple of its 16-byte loads) divides the largest chunk
assert (HEADER_BYTES + CHUNK + NIBBLE_BYTES) % ALIGN == 0 and ALIGN % 16 == 0, ALIGN
# the only codec so far; the name is what --moe-expert-codec takes
CODEC_NAME = "exp-huffman"
# banks the codec covers: the fp8 weight banks of the fp8_block layout (scales stay raw)
CODED_ROLES = ("gate_up", "down")


def _align(n: int, a: int = ALIGN) -> int:
    return -(-n // a) * a


# Code construction


def huffman_lengths(hist, max_len: int = MAX_CODE_LEN) -> np.ndarray:
    """Code length per exponent value (0 for unused values), length-limited by package-merge.

    A histogram with one used value still gets a complete code (that value and one unused
    value at length 1), so every 8-bit peek decodes."""
    hist = np.asarray(hist, dtype=np.int64)
    n = hist.size
    lengths = np.zeros(n, dtype=np.uint8)
    used = [s for s in range(n) if hist[s] > 0]
    if not used:
        raise ValueError("empty histogram")
    if len(used) == 1:
        other = 1 if used[0] == 0 else 0
        lengths[used[0]] = lengths[other] = 1
        return lengths
    if (1 << max_len) < len(used):
        raise ValueError(f"{len(used)} symbols do not fit codes of at most {max_len} bits")
    # items are (weight, tie-break, symbols); the tie-break keeps the merge deterministic
    leaves = sorted((int(hist[s]), (s,), (s,)) for s in used)
    level = list(leaves)
    for _ in range(max_len - 1):
        packages = [
            (level[i][0] + level[i + 1][0], level[i][1] + level[i + 1][1], level[i][2] + level[i + 1][2])
            for i in range(0, len(level) - 1, 2)
        ]
        level = sorted(leaves + packages)
    for _w, _tie, syms in level[: 2 * len(used) - 2]:
        for s in syms:
            lengths[s] += 1
    return lengths


def canonical_codes(lengths) -> np.ndarray:
    """Canonical (MSB-first) code per value: ordered by (length, value)."""
    lengths = np.asarray(lengths)
    codes = np.zeros(lengths.size, dtype=np.uint32)
    code, prev = 0, 0
    for s in sorted((s for s in range(lengths.size) if lengths[s] > 0), key=lambda s: (int(lengths[s]), s)):
        code <<= int(lengths[s]) - prev
        prev = int(lengths[s])
        codes[s] = code
        code += 1
    return codes


def _reverse(code: int, length: int) -> int:
    out = 0
    for _ in range(length):
        out = (out << 1) | (code & 1)
        code >>= 1
    return out


def reversed_codes(lengths) -> np.ndarray:
    """Codes bit-reversed for an LSB-first stream: the code's first bit is the lowest one."""
    codes = canonical_codes(lengths)
    return np.array([_reverse(int(c), int(l)) for c, l in zip(codes, lengths)], dtype=np.uint32)


def decode_lut(lengths) -> np.ndarray:
    """uint8[256]: entry ``value | length << 4`` for every 8-bit peek of the stream."""
    lengths = np.asarray(lengths)
    rev = reversed_codes(lengths)
    lut = np.zeros(256, dtype=np.uint8)
    for s in range(lengths.size):
        ln = int(lengths[s])
        if ln == 0:
            continue
        for fill in range(1 << (MAX_CODE_LEN - ln)):
            lut[int(rev[s]) | (fill << ln)] = s | (ln << 4)
    return lut


# Row kernels (numba)


@njit(nogil=True, cache=True)
def _histogram_rows(bank, lo, hi, out):
    n = bank.shape[1]
    for e in range(lo, hi):
        for j in range(n):
            out[(bank[e, j] >> 3) & 15] += 1


@njit(nogil=True, cache=True)
def _row_size(row, lengths):
    n = row.shape[0]
    nchunks = n // CHUNK
    size = (4 * (nchunks + 1) + ALIGN - 1) // ALIGN * ALIGN
    for c in range(nchunks):
        exp_bytes = 0
        for st in range(STREAMS):
            base = c * CHUNK + st * STREAM_WEIGHTS
            bits = 0
            for j in range(STREAM_WEIGHTS):
                bits += lengths[(row[base + j] >> 3) & 15]
            exp_bytes += (bits + 7) >> 3
        size += (HEADER_BYTES + exp_bytes + NIBBLE_BYTES + ALIGN - 1) // ALIGN * ALIGN
    return size


@njit(nogil=True, cache=True)
def _encode_row(row, rev_codes, lengths, out, offsets):
    """Encode one row into ``out`` (the row's stride bytes); returns the bytes written."""
    n = row.shape[0]
    nchunks = n // CHUNK
    table = (4 * (nchunks + 1) + ALIGN - 1) // ALIGN * ALIGN
    pos = table
    for c in range(nchunks):
        offsets[c] = pos
        exp_base = pos + HEADER_BYTES
        p = exp_base
        for st in range(STREAMS):
            rel = p - exp_base
            out[pos + 2 * st] = rel & 0xFF
            out[pos + 2 * st + 1] = (rel >> 8) & 0xFF
            base = c * CHUNK + st * STREAM_WEIGHTS
            acc = np.uint64(0)
            nb = 0
            for j in range(STREAM_WEIGHTS):
                e = (row[base + j] >> 3) & 15
                acc |= np.uint64(rev_codes[e]) << np.uint64(nb)
                nb += lengths[e]
                if nb >= 32:
                    out[p] = acc & np.uint64(0xFF)
                    out[p + 1] = (acc >> np.uint64(8)) & np.uint64(0xFF)
                    out[p + 2] = (acc >> np.uint64(16)) & np.uint64(0xFF)
                    out[p + 3] = (acc >> np.uint64(24)) & np.uint64(0xFF)
                    p += 4
                    acc >>= np.uint64(32)
                    nb -= 32
            while nb > 0:
                out[p] = acc & np.uint64(0xFF)
                p += 1
                acc >>= np.uint64(8)
                nb -= 8
        # the exponent region takes the padding that aligns the chunk's end
        while (p - pos + NIBBLE_BYTES) % ALIGN:
            out[p] = 0
            p += 1
        base = c * CHUNK
        for j in range(NIBBLE_BYTES):
            w0 = row[base + 2 * j]
            w1 = row[base + 2 * j + 1]
            n0 = ((w0 >> 4) & 8) | (w0 & 7)
            n1 = ((w1 >> 4) & 8) | (w1 & 7)
            out[p + j] = n0 | (n1 << 4)
        pos = p + NIBBLE_BYTES
    offsets[nchunks] = pos
    for c in range(nchunks + 1):
        v = offsets[c]
        out[4 * c] = v & 0xFF
        out[4 * c + 1] = (v >> 8) & 0xFF
        out[4 * c + 2] = (v >> 16) & 0xFF
        out[4 * c + 3] = (v >> 24) & 0xFF
    for i in range(4 * (nchunks + 1), table):
        out[i] = 0
    for i in range(pos, out.shape[0]):
        out[i] = 0
    return pos


@njit(nogil=True, cache=True)
def _read_u32(buf, i):
    return np.int64(buf[i]) | (np.int64(buf[i + 1]) << 8) | (np.int64(buf[i + 2]) << 16) | (np.int64(buf[i + 3]) << 24)


@njit(nogil=True, cache=True)
def _decode_row(buf, lut, out):
    """Reference decoder: the row at ``buf`` back into ``out`` (``row_numel`` fp8 bytes)."""
    n = out.shape[0]
    nchunks = n // CHUNK
    for c in range(nchunks):
        lo = _read_u32(buf, 4 * c)
        hi = _read_u32(buf, 4 * c + 4)
        exp_base = lo + HEADER_BYTES
        nib_base = hi - NIBBLE_BYTES
        for st in range(STREAMS):
            p = exp_base + (np.int64(buf[lo + 2 * st]) | (np.int64(buf[lo + 2 * st + 1]) << 8))
            acc = np.int64(0)
            nb = 0
            for j in range(STREAM_WEIGHTS):
                while nb < 8:
                    acc |= np.int64(buf[p]) << nb
                    p += 1
                    nb += 8
                ent = lut[acc & 0xFF]
                ln = ent >> 4
                acc >>= ln
                nb -= ln
                w = st * STREAM_WEIGHTS + j
                nib = (buf[nib_base + (w >> 1)] >> (4 * (w & 1))) & 15
                out[c * CHUNK + w] = ((nib & 8) << 4) | ((ent & 15) << 3) | (nib & 7)


# Banks


_POOL: ThreadPoolExecutor | None = None
_POOL_LOCK = threading.Lock()


def _pool() -> ThreadPoolExecutor:
    # the numba kernels release the GIL, so plain threads scale; numba's own parallel=True
    # threading layer aborts when entered from several threads at once (the loader has many)
    global _POOL
    with _POOL_LOCK:
        if _POOL is None:
            _POOL = ThreadPoolExecutor(max(1, os.cpu_count() or 1), thread_name_prefix="expert-codec")
        return _POOL


def _spans(n: int, parts: int) -> list[tuple[int, int]]:
    step = max(1, -(-n // parts))
    return [(i, min(n, i + step)) for i in range(0, n, step)]


@dataclass
class CodedBank:
    """One (layer, bank) of coded rows: ``data`` is ``[num_experts, stride]`` uint8 in host
    memory (``host`` owns it and is pinned after the fill), ``offsets`` the per-row chunk
    table ``[num_experts, nchunks + 1]``, ``lut`` the 256-entry decode table."""

    data: torch.Tensor
    host: object
    stride: int
    row_shape: tuple[int, ...]
    dtype: torch.dtype
    lengths: np.ndarray
    lut: np.ndarray
    offsets: np.ndarray

    @property
    def num_experts(self) -> int:
        return self.data.shape[0]

    @property
    def row_numel(self) -> int:
        return int(np.prod(self.row_shape))

    @property
    def nchunks(self) -> int:
        return self.row_numel // CHUNK

    @property
    def raw_bytes(self) -> int:
        return self.num_experts * self.row_numel

    @property
    def coded_bytes(self) -> int:
        """Bytes resident in host memory (rows at the fixed stride)."""
        return self.num_experts * self.stride

    def pin(self) -> None:
        if self.host is not None:
            self.host.pin()

    def decode(self, expert: int) -> torch.Tensor:
        """Reference decode of one row, as the fp8 row it was encoded from."""
        out = np.empty(self.row_numel, dtype=np.uint8)
        _decode_row(self.data[expert].numpy(), self.lut, out)
        return torch.from_numpy(out).view(self.dtype).view(self.row_shape)


def exponent_histogram(bank: np.ndarray, pool: ThreadPoolExecutor | None = None) -> np.ndarray:
    """int64[16] exponent-nibble counts over every row of a ``[E, n]`` uint8 bank."""
    pool = pool or _pool()
    spans = _spans(bank.shape[0], os.cpu_count() or 1)
    parts = [np.zeros(16, dtype=np.int64) for _ in spans]
    list(pool.map(lambda a: _histogram_rows(bank, a[0][0], a[0][1], a[1]), zip(spans, parts)))
    return np.sum(parts, axis=0)


def encode_bank(raw: torch.Tensor, *, pool: ThreadPoolExecutor | None = None, host_alloc=None) -> CodedBank:
    """Encode an fp8 bank ``[E, *row]`` (host memory, any fill state) into a ``CodedBank``.

    Three passes over the rows: the exponent histogram, the coded row sizes (which fix the
    stride), then the encode straight into the final host buffer. ``host_alloc(shape)`` returns
    ``(owner, uint8 tensor)`` for that buffer; the default is an unpinned ``HostBank``."""
    if raw.dtype != torch.float8_e4m3fn:
        raise ValueError(f"the {CODEC_NAME} codec codes fp8 e4m3 rows, got {raw.dtype}")
    E, row_shape = raw.shape[0], tuple(raw.shape[1:])
    n = int(np.prod(row_shape))
    if n == 0 or n % CHUNK:
        raise ValueError(f"rows of {n} weights are not a multiple of the {CHUNK}-weight chunk")
    pool = pool or _pool()
    u8 = raw.reshape(E, n).view(torch.uint8).numpy()
    lengths = huffman_lengths(exponent_histogram(u8, pool))
    rev = reversed_codes(lengths)
    sizes = list(pool.map(lambda e: _row_size(u8[e], lengths), range(E)))
    stride = _align(max(sizes))
    if host_alloc is None:
        from freetoken.moe.host_banks import HostBank

        def host_alloc(shape):
            hb = HostBank(shape, torch.uint8)
            return hb, hb.tensor

    host, data = host_alloc((E, stride))
    out = data.numpy()
    offsets = np.zeros((E, n // CHUNK + 1), dtype=np.int32)
    written = list(pool.map(lambda e: _encode_row(u8[e], rev, lengths, out[e], offsets[e]), range(E)))
    assert written == sizes, "row sizes changed between the size and encode passes"
    return CodedBank(data, host, stride, row_shape, raw.dtype, lengths, decode_lut(lengths), offsets)


class CodedBanks:
    """Every coded (layer, bank) of one model: ``banks[role][layer]``."""

    def __init__(self, banks: dict[str, list[CodedBank]]):
        self.banks = banks
        self.name = CODEC_NAME

    @property
    def roles(self) -> tuple[str, ...]:
        return tuple(self.banks)

    def raw_bytes(self) -> int:
        return sum(b.raw_bytes for per_layer in self.banks.values() for b in per_layer)

    def coded_bytes(self) -> int:
        return sum(b.coded_bytes for per_layer in self.banks.values() for b in per_layer)

    def placeholders(self) -> dict[str, list[torch.Tensor]]:
        """Storage-free stand-ins for the raw banks: every shape reader (slot allocation, the
        layout check, cache sizing) keeps working while the bytes live coded."""
        out = {}
        for role, per_layer in self.banks.items():
            out[role] = [torch.empty((b.num_experts, *b.row_shape), dtype=b.dtype, device="meta") for b in per_layer]
        return out


def encode_sources(sources: dict[str, list[torch.Tensor]], *, pin: bool = True) -> tuple[CodedBanks, dict[str, list[torch.Tensor]]]:
    """Encode the fp8 weight banks of an ``fp8_block`` source dict in memory (tests, tools):
    returns the coded banks and the sources with the coded roles replaced by placeholders."""
    from freetoken.moe.legacy_format import canonical_role

    coded: dict[str, list[CodedBank]] = {}
    out = dict(sources)
    for name, per_layer in sources.items():
        if canonical_role(name) not in CODED_ROLES or per_layer[0].dtype != torch.float8_e4m3fn:
            continue
        coded[name] = [encode_bank(t) for t in per_layer]
        if pin:
            for b in coded[name]:
                b.pin()
    banks = CodedBanks(coded)
    out.update(banks.placeholders())
    return banks, out
