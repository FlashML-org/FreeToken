#include <freetoken/device.cuh>

// One warp owns a 4 x 64 tile. Every lane encodes eight consecutive BF16 values.
// Store 12 bits per value in two planes and one 32-bit header per tile.
using Word = unsigned;
using Bits = unsigned short;
constexpr Word base = 108u << 7;
constexpr Word full = 0xffffffffu;

template <int N, int K>
__global__ void pack_rows(const Bits *input, Word *rows, Word *extra, Word *used) {
  constexpr Word tiles = N * K / 256;
  const Word tile = blockIdx.x * 4 + threadIdx.x / 32;
  const Word lane = threadIdx.x % 32;
  const Word row = tile / (K / 64) * 4 + lane / 8;
  const Word col = tile % (K / 64) * 64 + lane % 8 * 8;
  const Bits *values = input + (size_t(blockIdx.y) * N + row) * K + col;
  Word *dst = rows + size_t(blockIdx.y) * tiles * 97;
  Word code[8], mask = 0, count = 0, first = full, last = 0;
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    const Word v = values[i], m = (v - base) & 2047;
    code[i] = m | ((v & 0x8000) >> 4);
    const Word fix = ((v & 0x7fff) ^ (m + base)) >> 11;
    if (fix) {
      mask |= fix << (4 * i);
      const Word item = (fix << 8) | (lane * 8 + i);
      first = min(first, item);
      last = max(last, item);
      ++count;
    }
  }
  const Word index = tile * 32 + lane;
  reinterpret_cast<uint2 *>(dst)[index] = make_uint2(
      code[0] | (code[1] << 16) | ((code[4] & 15) << 12) | ((code[5] & 15) << 28),
      code[2] | (code[3] << 16) | ((code[6] & 15) << 12) | ((code[7] & 15) << 28));
  dst[tiles * 64 + index] = (code[4] >> 4) | ((code[5] >> 4) << 8) | ((code[6] >> 4) << 16) | ((code[7] >> 4) << 24);

  // Each inline correction contains an 8-bit position and a 4-bit XOR mask.
  count = __reduce_add_sync(full, count);
  Word header = 0;
  if (count > 2) {
    Word offset = lane == 0 ? atomicAdd(used, 32u) : 0;
    offset = __shfl_sync(full, offset, 0);
    extra[offset + lane] = mask;
    header = 0x80000000u | offset;
  } else if (count) {
    first = __reduce_min_sync(full, first);
    last = __reduce_max_sync(full, last);
    header = count == 1 ? first : first | (last << 12);
  }
  if (lane == 0) dst[tiles * 96 + tile] = header;
}

__device__ __forceinline__ Word fix_for_lane(Word item, Word lane) {
  return ((item >> 3) & 31) == lane ? ((item >> 8) & 15) << ((item & 7) * 4) : 0;
}

__device__ __forceinline__ Word pair_bits(Word code, Word fix) {
  const Word magnitude = (code & 0x07ff07ffu) + base * 0x10001u;
  const Word sign = (code & 0x08000800u) << 4;
  return (magnitude | sign) ^ ((fix & 15) << 11) ^ ((fix & 240) << 23);
}

__device__ __forceinline__ Word high_pair(Word code, Word high) {
  return ((code >> 12) & 0x000f000fu) | ((high & 255) << 4) | (((high >> 8) & 255) << 20);
}

__device__ __forceinline__ uint4 read_tile(const Word *row, const Word *extra, Word tiles, Word tile) {
  const Word lane = threadIdx.x % 32, i = tile * 32 + lane;
  const uint2 packed = reinterpret_cast<const uint2 *>(row)[i];
  const Word high = row[tiles * 64 + i];
  const Word header = row[tiles * 96 + tile];
  Word mask = 0;
  if (header) {
    mask = header >> 31 ? extra[(header & 0x7fffffffu) + lane]
                        : fix_for_lane(header, lane) | fix_for_lane(header >> 12, lane);
  }
  return make_uint4(pair_bits(packed.x, mask), pair_bits(packed.y, mask >> 8),
                    pair_bits(high_pair(packed.x, high), mask >> 16),
                    pair_bits(high_pair(packed.y, high >> 16), mask >> 24));
}

template <int N, int K>
__global__ void expand_rows(const Word *rows, const Word *extra, uint4 *output) {
  constexpr Word tiles = N * K / 256;
  const Word tile = blockIdx.x * 4 + threadIdx.x / 32, lane = threadIdx.x % 32;
  const Word row = tile / (K / 64) * 4 + lane / 8;
  const Word col = tile % (K / 64) * 8 + lane % 8;
  output[(size_t(blockIdx.y) * N + row) * (K / 8) + col] =
      read_tile(rows + size_t(blockIdx.y) * tiles * 97, extra, tiles, tile);
}

// Match the BF16 products and 64-wide reduction used by the decode kernel.
__device__ __forceinline__ Word fma_pair(Word x, Word y, Word z = 0x80008000u) {
  Word v;
  asm("fma.rn.bf16x2 %0,%1,%2,%3;" : "=r"(v) : "r"(x), "r"(y), "r"(z));
  return v;
}

__device__ __forceinline__ Bits add(Bits x, Bits y) {
  Bits out;
  asm("fma.rn.bf16 %0,%1,%2,%3;" : "=h"(out) : "h"(x), "h"(Bits(0x3f80)), "h"(y));
  return out;
}

__device__ __forceinline__ float dot64(uint4 a, uint4 b) {
  Word p = fma_pair(a.x, b.x), q = fma_pair(a.y, b.y);
  Word r = fma_pair(a.z, b.z, fma_pair(a.z, b.z) >> 16);
  Word s = fma_pair(a.w, b.w, fma_pair(a.w, b.w) >> 16);
  Word t = fma_pair((q & 65535) | (r << 16), 0x3f803f80u, (q >> 16) | (s << 16));
  Bits acc = add(add(add(Bits(p), Bits(p >> 16)), Bits(t)), Bits(t >> 16));
#pragma unroll
  for (int i = 4; i; i >>= 1) acc = add(acc, Bits(__shfl_xor_sync(full, Word(acc), i)));
  return __uint_as_float(Word(acc) << 16);
}

template <int N, int K, bool Down>
__global__ void row_gemv(const Word *rows, const Word *extra, const uint4 *x, const int *slots,
                         const float *weights, Bits *out) {
  constexpr Word tiles = N * K / 256;
  const Word route = blockIdx.z * gridDim.y + blockIdx.y, lane = threadIdx.x % 8;
  const Word row = blockIdx.x * 16 + threadIdx.x / 8;
  rows += size_t(slots[route]) * tiles * 97;
  x += (Down ? size_t(route) : size_t(blockIdx.z)) * (K / 8) + lane;
  float sum = 0;
#pragma unroll 4
  for (int j = 0; j < K / 64; ++j) {
    const uint4 w = read_tile(rows, extra, tiles, (row / 4) * (K / 64) + j);
    sum = __fadd_rn(sum, dot64(x[j * 8], w));
  }
  if (lane == 0) {
    if constexpr (Down) sum *= weights[route];
    Bits value;
    asm("cvt.rn.bf16.f32 %0,%1;" : "=h"(value) : "f"(sum));
    out[size_t(route) * N + row] = value;
  }
}
