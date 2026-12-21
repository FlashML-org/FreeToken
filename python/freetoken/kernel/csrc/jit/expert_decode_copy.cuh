#include <freetoken/expert_decode.h>

// Decode-copy of exp-huffman coded expert rows (python/freetoken/moe/expert_codec.py has the
// row layout): each missed expert's rows are read from pinned host memory over PCIe in their
// coded form and decoded straight into their slots, so the link carries ~0.85 of the fp8
// bytes. Raw banks (the block scales) ride in the same launch as plain row copies.
//
// One warp per block, one work item per iteration: a 16384-weight chunk of a coded row, or a
// whole raw row. The warp stages the chunk into shared memory with coalesced 16-byte loads,
// then thread t decodes streams 2t and 2t+1 (weights [512 t, 512 t + 512)) side by side, two
// independent dependency chains, and writes 16-byte vectors. The grid is fixed by the caller
// and the miss count is read on the device, so the launch is CUDA-graph capturable.

namespace expert_codec {

__device__ __forceinline__ uint4 load_stream(const void* p) {
  uint32_t a, b, c, d;
  asm("ld.global.L1::no_allocate.v4.b32 {%0,%1,%2,%3},[%4];"
      : "=r"(a), "=r"(b), "=r"(c), "=r"(d)
      : "l"(p));
  return make_uint4(a, b, c, d);
}

__device__ __forceinline__ uint32_t decode4(uint64_t& buf, int& bits, const uint8_t* lut, uint32_t nb) {
  uint32_t w = 0;
#pragma unroll
  for (int t = 0; t < 4; ++t) {
    const uint32_t e = lut[buf & 0xFF];
    const uint32_t len = e >> 4;
    buf >>= len;
    bits -= static_cast<int>(len);
    const uint32_t n4 = (nb >> (4 * t)) & 0xF;
    w |= (((n4 & 8) << 4) | ((e & 15) << 3) | (n4 & 7)) << (8 * t);
  }
  return w;
}

__device__ __forceinline__ void refill(uint64_t& buf, int& bits, int& wi, const uint32_t* s32) {
  // four codes use at most 32 bits; peeking past a stream's end reads bits the table ignores
  if (bits < 32) {
    buf |= static_cast<uint64_t>(s32[wi++]) << bits;
    bits += 32;
  }
}

__device__ __forceinline__ void open_stream(uint32_t off, const uint32_t* s32, uint64_t& buf, int& bits, int& wi) {
  // a byte-aligned start: load the two words around it and drop the leading bytes
  wi = static_cast<int>(off >> 2);
  const int sh = static_cast<int>(off & 3) * 8;
  buf = (static_cast<uint64_t>(s32[wi]) | (static_cast<uint64_t>(s32[wi + 1]) << 32)) >> sh;
  bits = 64 - sh;
  wi += 2;
}

// kLoadBatch: 16-byte loads each lane keeps in flight while staging a chunk.
template <int kLoadBatch>
__device__ __forceinline__ void decode_chunk(const Bank& bk, const uint8_t* src_row, uint8_t* dst_row,
                                             int64_t ps, int64_t c, uint8_t* smem, const uint8_t* lut) {
  const int lane = threadIdx.x;
  const auto* offs = reinterpret_cast<const int32_t*>(bk.offsets) + ps * (bk.items + 1) + c;
  const int32_t lo = offs[0];
  const int32_t hi = offs[1];
  const int units = (hi - lo) >> 4;
  constexpr int kHeaderUnits = kHeaderBytes / 16;
  const int exp_end = units - kNibbleBytes / 16;

  // The whole chunk moves in coalesced 16-byte units, header included, so no line crosses the
  // link twice. The header stays in the registers of lanes 0-7; exponent units go to smem as
  // they are, nibble unit q to q ^ ((q >> 4) & 7): thread t later reads units 16 t + k, and
  // without the swizzle every thread of a quarter warp would hit the same four banks.
  const auto* src4 = reinterpret_cast<const uint4*>(src_row + lo);
  auto* s4 = reinterpret_cast<uint4*>(smem);
  uint4 header = make_uint4(0, 0, 0, 0);
  for (int base = 0; base < units; base += kLanes * kLoadBatch) {
    uint4 v[kLoadBatch];
#pragma unroll
    for (int k = 0; k < kLoadBatch; ++k) {
      const int u = base + k * kLanes + lane;
      if (u < units) v[k] = load_stream(src4 + u);
    }
#pragma unroll
    for (int k = 0; k < kLoadBatch; ++k) {
      const int u = base + k * kLanes + lane;
      if (u < kHeaderUnits) {
        header = v[k];
      } else if (u < exp_end) {
        s4[u - kHeaderUnits] = v[k];
      } else if (u < units) {
        const int q = u - exp_end;
        s4[kExpMaxBytes / 16 + (q ^ ((q >> 4) & 7))] = v[k];
      }
    }
  }
  // thread t's two offsets (streams 2t, 2t+1) are word t & 3 of lane t >> 2's header unit
  const int from = lane >> 2;
  const uint32_t hx = __shfl_sync(0xffffffffu, header.x, from);
  const uint32_t hy = __shfl_sync(0xffffffffu, header.y, from);
  const uint32_t hz = __shfl_sync(0xffffffffu, header.z, from);
  const uint32_t hw = __shfl_sync(0xffffffffu, header.w, from);
  const int word = lane & 3;
  const uint32_t pair = word == 0 ? hx : word == 1 ? hy : word == 2 ? hz : hw;
  __syncwarp();

  const auto* s32 = reinterpret_cast<const uint32_t*>(smem);
  uint64_t buf_a, buf_b;
  int bits_a, bits_b, wi_a, wi_b;
  open_stream(pair & 0xffffu, s32, buf_a, bits_a, wi_a);
  open_stream(pair >> 16, s32, buf_b, bits_b, wi_b);
  auto* out = reinterpret_cast<uint4*>(dst_row + c * kChunk + lane * 2 * kStreamWeights);
  const auto* nib4 = reinterpret_cast<const uint4*>(smem + kExpMaxBytes);
  const int swz = lane & 7;
#pragma unroll 1
  for (int j = 0; j < kStreamWeights / 32; ++j) {
    const uint4 na = nib4[lane * 16 + (j ^ swz)];
    const uint4 nb = nib4[lane * 16 + 8 + (j ^ swz)];
    const uint32_t wa[4] = {na.x, na.y, na.z, na.w};
    const uint32_t wb[4] = {nb.x, nb.y, nb.z, nb.w};
    uint32_t oa[8], ob[8];
#pragma unroll
    for (int h = 0; h < 8; ++h) {
      refill(buf_a, bits_a, wi_a, s32);
      refill(buf_b, bits_b, wi_b, s32);
      oa[h] = decode4(buf_a, bits_a, lut, wa[h >> 1] >> ((h & 1) * 16));
      ob[h] = decode4(buf_b, bits_b, lut, wb[h >> 1] >> ((h & 1) * 16));
    }
    out[2 * j] = make_uint4(oa[0], oa[1], oa[2], oa[3]);
    out[2 * j + 1] = make_uint4(oa[4], oa[5], oa[6], oa[7]);
    out[16 + 2 * j] = make_uint4(ob[0], ob[1], ob[2], ob[3]);
    out[16 + 2 * j + 1] = make_uint4(ob[4], ob[5], ob[6], ob[7]);
  }
  __syncwarp();  // the next item restages the same shared memory
}

template <typename IdType, int kLoadBatch>
__global__ __launch_bounds__(kLanes) void decode_copy_kernel(const __grid_constant__ Params p) {
  __shared__ __align__(16) uint8_t smem[kExpMaxBytes + kNibbleBytes];
  // the decode table sits in shared memory: every code is one dependent lookup, and shared
  // memory answers it sooner than L1
  __shared__ __align__(16) uint8_t s_lut[256];
  const int lane = threadIdx.x;
  int64_t n = p.num_indices ? p.num_indices[0] : p.length;
  n = n < p.length ? n : p.length;
  const int64_t total = n * p.items_per_index;
  const auto* di = static_cast<const IdType*>(p.dst_indices);
  const auto* si = static_cast<const IdType*>(p.src_indices);
  int64_t lut_of = 0;
  for (int64_t w = blockIdx.x; w < total; w += gridDim.x) {
    const int64_t i = w / p.items_per_index;
    int64_t r = w - i * p.items_per_index;
    int b = 0;
    while (b + 1 < p.num_banks && r >= p.banks[b].items) {
      r -= p.banks[b].items;
      ++b;
    }
    const Bank& bk = p.banks[b];
    const auto ps = static_cast<int64_t>(si[i]);
    const auto pd = static_cast<int64_t>(di[i]);
    const auto* src_row = reinterpret_cast<const uint8_t*>(bk.src) + ps * bk.src_stride;
    auto* dst_row = reinterpret_cast<uint8_t*>(bk.dst) + pd * bk.dst_row;
    if (bk.kind != 0) {
      for (int64_t off = lane * 16; off < bk.dst_row; off += kLanes * 16) {
        *reinterpret_cast<uint4*>(dst_row + off) = load_stream(src_row + off);
      }
      continue;
    }
    if (bk.lut != lut_of) {
      // made visible by the __syncwarp that follows the staging
      if (lane < 16) reinterpret_cast<uint4*>(s_lut)[lane] = reinterpret_cast<const uint4*>(bk.lut)[lane];
      lut_of = bk.lut;
    }
    decode_chunk<kLoadBatch>(bk, src_row, dst_row, ps, r, smem, s_lut);
  }
}

}  // namespace expert_codec
