// gfx1100, wave32. The QSA cache stores one E4M3 byte per channel.
#include <hip/hip_bf16.h>
#include <hip/hip_runtime.h>

#include <cstdint>

namespace {
using std::int64_t;
using std::uint16_t;

using Fp8Codes = unsigned char __attribute__((ext_vector_type(16)));
using Bf16Bits = uint16_t __attribute__((ext_vector_type(16)));
using WmmaOperand = __fp16 __attribute__((ext_vector_type(16)));
using Accumulator = float __attribute__((ext_vector_type(8)));

__device__ inline uint16_t decode_e4m3(unsigned char code) {
  const auto bits = static_cast<uint16_t>(((code & 128) << 8) | ((code & 127) << 7));
  // The same software encoding as FreeToken, including signed zero and +/-480.
  const float value = static_cast<float>(__builtin_bit_cast(_Float16, bits)) * 256.f;
  return __builtin_bit_cast(unsigned, value) >> 16;
}

__device__ inline Bf16Bits read_codes(const unsigned char *src, bool valid) {
  Fp8Codes bytes{};
  if (valid) __builtin_memcpy(&bytes, src, sizeof(bytes));
  Bf16Bits values;
#pragma unroll
  for (int i = 0; i < 16; ++i) values[i] = decode_e4m3(bytes[i]);
  return values;
}

__device__ inline uint16_t bf16(float x) {
  return __builtin_bit_cast(uint16_t, __float2bfloat16(x));
}

__device__ inline Accumulator mma(Bf16Bits a, Bf16Bits b, Accumulator acc) {
  return __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(
      __builtin_bit_cast(WmmaOperand, a), __builtin_bit_cast(WmmaOperand, b), acc);
}
} // namespace

template <int Heads>
__global__ __launch_bounds__(128) void qsa_partial(
    const uint16_t *q, const unsigned char *k, const unsigned char *v,
    const float *k_scales, const float *v_scales, const int *indices,
    const int *block_table, const int *token_to_req, const int *positions,
    float *partial, float *lse, uint16_t *out, int64_t width, int64_t blocks,
    int64_t requests, int64_t table_width, int64_t splits,
    int64_t stride_q_row, int64_t stride_q_head,
    int64_t stride_k_page, int64_t stride_k_token, int64_t stride_k_head,
    int64_t stride_v_page, int64_t stride_v_token, int64_t stride_v_head,
    int64_t stride_k_scale, int64_t stride_v_scale, int64_t stride_indices_row,
    int64_t stride_table_req, int64_t stride_out_row, int64_t stride_out_head) {
  static_assert(Heads == 16 || Heads == 24);
  constexpr int kGroupSize = Heads / 2;
  const int row = blockIdx.x, kv = blockIdx.y, split = blockIdx.z;
  const int tid = threadIdx.x, wave = tid / 32, lane = tid % 32;
  const int col = lane % 16, half = lane / 16, head = kv * kGroupSize + col;
  const int request = token_to_req[row];
  // The selector packs valid indices into a prefix. Match the generic reader's
  // signed int32 position + 1 and split the same number of whole tiles per row.
  const int position = max(positions[row], 0);
  const int length = static_cast<int>(static_cast<unsigned>(position) + 1u);
  const int64_t tiles = (min(width, int64_t(max(length, 0))) + 15) / 16;
  Bf16Bits query[16]{};
#pragma unroll
  for (int j = 0; j < 16; ++j) {
    if (wave == 0 && col < kGroupSize) {
      __builtin_memcpy(&query[j], q + row * stride_q_row + head * stride_q_head + j * 16,
                       sizeof(Bf16Bits));
    }
  }

  // Four waves unpack 64 channels each. Padding the token stride in LDS keeps
  // the transposed V operand from sending every lane to the same bank.
  __shared__ float scores[16][16];
  __shared__ uint16_t keys[16][264], values[16][264];
  __shared__ float kscale[16], vscale[16];
  __shared__ bool mask[16];
  Accumulator output[4]{};
  float maximum = -1.e20f, normalizer = 0.f;
  for (int64_t tile = split * tiles / splits; tile < (split + 1) * tiles / splits; ++tile) {
    const int64_t t = tile * 16 + col;
    const int logical = t < width ? indices[row * stride_indices_row + t] : -1;
    int page = -1;
    if (logical >= 0 && logical / 64 < table_width && request >= 0 && request < requests) {
      page = block_table[request * stride_table_req + logical / 64];
    }
    const bool valid = page >= 0 && page < blocks;
    // Every wave looks up the same 16 tokens, so this is uniform across the CTA.
    if (!__any(valid)) continue;
    const int64_t physical_page = valid ? page : 0;
    const int64_t page_offset = valid ? logical % 64 : 0;
    const int64_t slot = physical_page * 64 + page_offset;
    if (tid < 16) {
      mask[col] = valid;
      kscale[col] = valid ? k_scales[slot * stride_k_scale + kv] : 0.f;
      vscale[col] = valid ? v_scales[slot * stride_v_scale + kv] : 0.f;
    }
#pragma unroll
    for (int j = 0; j < 2; ++j) {
      const int d = wave * 64 + half * 32 + j * 16;
      const auto *kptr = k + physical_page * stride_k_page + page_offset * stride_k_token
                           + kv * stride_k_head + d;
      const Bf16Bits key = read_codes(kptr, valid);
      __builtin_memcpy(&keys[col][d], &key, sizeof(Bf16Bits));
      const auto *vptr = v + physical_page * stride_v_page + page_offset * stride_v_token
                           + kv * stride_v_head + d;
      const Bf16Bits value = read_codes(vptr, valid);
      __builtin_memcpy(&values[col][d], &value, sizeof(Bf16Bits));
    }
    __syncthreads();
    // One wave accumulates all 16 K fragments in order. Summing four partial
    // dots instead changes BF16 outputs on real decode requests.
    if (wave == 0) {
      Accumulator qk{};
#pragma unroll
      for (int j = 0; j < 16; ++j) {
        Bf16Bits key;
        __builtin_memcpy(&key, &keys[col][j * 16], sizeof(key));
        qk = mma(key, query[j], qk);
      }
#pragma unroll
      for (int e = 0; e < 8; ++e) scores[2 * e + half][col] = qk[e];
    }
    __syncthreads();

    float s[16];
    float next_max = maximum;
#pragma unroll
    for (int token = 0; token < 16; ++token) {
      const float dot = scores[token][col];
      s[token] = mask[token] ? (dot * (1.4426950408889634f / 16.f)) * kscale[token] : -1.e20f;
      next_max = fmaxf(next_max, s[token]);
    }
    const float alpha = __builtin_amdgcn_exp2f(maximum - next_max);
    Bf16Bits prob;
    float probabilities[16];
#pragma unroll
    for (int token = 0; token < 16; ++token) {
      const float p = mask[token] ? __builtin_amdgcn_exp2f(s[token] - next_max) : 0.f;
      probabilities[token] = p;
      prob[token] = bf16(p * vscale[token]);
    }
    // The WMMA accumulator puts even and odd tokens in opposite half-waves.
    // Reduce each half first, as in the generic reader.
    for (int stride = 2; stride < 16; stride *= 2) {
      for (int first = 0; first < 16; first += 2 * stride) {
        probabilities[first] += probabilities[first + stride];
        probabilities[first + 1] += probabilities[first + stride + 1];
      }
    }
    normalizer = __fmul_rn(normalizer, alpha) + (probabilities[0] + probabilities[1]);
    maximum = next_max;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      Bf16Bits val;
#pragma unroll
      for (int token = 0; token < 16; ++token)
        val[token] = values[token][wave * 64 + j * 16 + col];
      output[j] = mma(val, prob, output[j] * alpha);
    }
    __syncthreads();
  }

  if (col >= kGroupSize) return;
  const int64_t part = (int64_t(split) * 4 + row) * Heads + head;

#pragma unroll
  for (int j = 0; j < 4; ++j) {
#pragma unroll
    for (int e = 0; e < 8; ++e) {
      const int d = wave * 64 + j * 16 + 2 * e + half;
      const float x = normalizer > 0.f ? output[j][e] / normalizer : 0.f;
      if (splits == 1) out[row * stride_out_row + head * stride_out_head + d] = bf16(x);
      else partial[part * 256 + d] = x;
    }
  }
  if (splits > 1 && tid < 16)
    lse[part] = normalizer > 0.f ? maximum + __builtin_amdgcn_logf(normalizer) : -INFINITY;
}

template <int Dim>
__global__ __launch_bounds__(256) void qsa_merge(
    const float *partial, const float *lse, uint16_t *out, int64_t heads, int64_t splits,
    int64_t stride_out_row, int64_t stride_out_head) {
#pragma clang fp contract(off)
  static_assert(Dim == 256);
  const int row = blockIdx.x, head = blockIdx.y, tid = threadIdx.x;
  const int wave = tid / 32, lane = tid % 32;
  const int64_t row_head = row * heads + head;
  __shared__ float maxima[2], sums[2], weights[64];
  __shared__ float group_output[8][Dim];

  float split_lse = -INFINITY;
  if (tid < 64) {
    if (tid < splits) split_lse = lse[tid * 4 * heads + row_head];
    float m = split_lse;
#pragma unroll
    for (int d = 16; d; d /= 2) m = fmaxf(m, __shfl_xor(m, d));
    if (lane == 0) maxima[wave] = m;
  }
  __syncthreads();
  if (tid < 64) {
    const float m = fmaxf(maxima[0], maxima[1]);
    float w = split_lse != -INFINITY ? __builtin_amdgcn_exp2f(split_lse - m) : 0.f;
    weights[tid] = w;
#pragma unroll
    for (int d = 8; d; d /= 2) w += __shfl_xor(w, d);
    w += __shfl_xor(w, 16);
    if (lane == 0) sums[wave] = w;
  }
  __syncthreads();
  // The split tree rounds each odd product before fusing its even neighbor.
  const int per_wave = max(2, int(splits) / 8);
  Accumulator pair[4]{};
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const int split = wave * per_wave + 2 * i;
    if (2 * i < per_wave && split < splits) {
      Accumulator even, odd;
      __builtin_memcpy(&even, partial + (split * 4 * heads + row_head) * Dim + lane * 8,
                       sizeof(even));
      __builtin_memcpy(&odd, partial + ((split + 1) * 4 * heads + row_head) * Dim + lane * 8,
                       sizeof(odd));
#pragma unroll
      for (int d = 0; d < 8; ++d)
        pair[i][d] = fmaf(even[d], weights[split], odd[d] * weights[split + 1]);
    }
  }
  const Accumulator group = (pair[0] + pair[1]) + (pair[2] + pair[3]);
  __builtin_memcpy(&group_output[wave][lane * 8], &group, sizeof(group));
  __syncthreads();
  const float first = (group_output[0][tid] + group_output[1][tid]) +
                      (group_output[2][tid] + group_output[3][tid]);
  const float second = (group_output[4][tid] + group_output[5][tid]) +
                       (group_output[6][tid] + group_output[7][tid]);
  const float total = first + second;
  const float denominator = sums[0] + sums[1];
  out[row * stride_out_row + head * stride_out_head + tid] =
      bf16(denominator > 0.f ? total / denominator : 0.f);
}
