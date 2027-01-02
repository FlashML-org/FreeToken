#pragma once

#include <cstdint>

namespace expert_codec {

constexpr int kChunk = 16384;
constexpr int kLanes = 32;
constexpr int kStreams = 64;
constexpr int kStreamWeights = kChunk / kStreams;
constexpr int kHeaderBytes = 2 * kStreams;
constexpr int kNibbleBytes = kChunk / 2;
// 64 streams of 256 codes of at most 8 bits: the exponent region never exceeds 16 KiB, and
// expert_codec.py asserts its ALIGN divides header + 16 KiB + nibbles, so padding never adds to it
constexpr int kExpMaxBytes = kChunk;
constexpr int kMaxBanks = 8;
constexpr int kDescCols = 8;

struct Bank {
  int64_t dst;         // slot-cache base
  int64_t src;         // host bank base as the GPU dereferences it
  int64_t src_stride;  // bytes between source rows
  int64_t dst_row;     // bytes of one decoded row
  int64_t items;       // work items per row: chunks (coded) or 1 (raw)
  int64_t offsets;     // int32 [E, items + 1] chunk table in device memory (coded)
  int64_t lut;         // uint8 [256] decode table in device memory (coded)
  int64_t kind;        // 0 coded, 1 raw
};

struct Params {
  Bank banks[kMaxBanks];
  int num_banks;
  int64_t items_per_index;
  const void* dst_indices;
  const void* src_indices;
  const int64_t* num_indices;
  int64_t length;
};

}  // namespace expert_codec
