#include <freetoken/device.cuh>

#include <cstddef>
#include <cstdint>
#include <type_traits>

namespace device {

template <typename T, std::size_t N>
struct device_vec {
    T data[N];
};

}  // namespace device

namespace details {

#if FREETOKEN_USE_ROCM
// Use native Clang vector types so each __builtin_nontemporal_load/store
// maps to one vectorized 8B/16B global memory instruction.
using native_uint2 = uint32_t __attribute__((ext_vector_type(2)));
using native_uint4 = uint32_t __attribute__((ext_vector_type(4)));
#endif

template <std::size_t kUnit>
inline constexpr auto get_mem_package() {
    if constexpr (kUnit == 16) {
    return uint4{};
    } else if constexpr (kUnit == 8) {
    return uint2{};
    } else if constexpr (kUnit == 4) {
    return uint1{};
    } else {
    static_assert(kUnit == 16 || kUnit == 8 || kUnit == 4, "Unsupported memory package size");
    }
}

__always_inline __device__ auto load_nc(const uint1* __restrict__ src) -> uint1 {
#if FREETOKEN_USE_ROCM
    return uint1{__builtin_nontemporal_load(&src->x)};
#else
    uint32_t tmp;
    asm volatile("ld.global.L1::no_allocate.b32 %0,[%1];" : "=r"(tmp) : "l"(src));
    return uint1{tmp};
#endif
}

__always_inline __device__ auto load_nc(const uint2* __restrict__ src) -> uint2 {
#if FREETOKEN_USE_ROCM
    const auto value = __builtin_nontemporal_load(reinterpret_cast<const native_uint2*>(src));
    return __builtin_bit_cast(uint2, value);
#else
    uint32_t tmp0, tmp1;
    asm volatile("ld.global.L1::no_allocate.v2.b32 {%0,%1},[%2];" : "=r"(tmp0), "=r"(tmp1) : "l"(src));
    return uint2{tmp0, tmp1};
#endif
}

__always_inline __device__ auto load_nc(const uint4* __restrict__ src) -> uint4 {
#if FREETOKEN_USE_ROCM
    const auto value = __builtin_nontemporal_load(reinterpret_cast<const native_uint4*>(src));
    return __builtin_bit_cast(uint4, value);
#else
    uint32_t tmp0, tmp1, tmp2, tmp3;
    asm volatile("ld.global.L1::no_allocate.v4.b32 {%0,%1,%2,%3},[%4];" : "=r"(tmp0), "=r"(tmp1), "=r"(tmp2), "=r"(tmp3) : "l"(src));
    return uint4{tmp0, tmp1, tmp2, tmp3};
#endif
}

__always_inline __device__ void store_nc(uint1* __restrict__ dst, const uint1& value) {
#if FREETOKEN_USE_ROCM
    __builtin_nontemporal_store(value.x, &dst->x);
#else
    uint32_t tmp = value.x;
    asm volatile("st.global.wt.b32 [%0],%1;" ::"l"(dst), "r"(tmp));
#endif
}

__always_inline __device__ void store_nc(uint2* __restrict__ dst, const uint2& value) {
#if FREETOKEN_USE_ROCM
    __builtin_nontemporal_store(
        __builtin_bit_cast(native_uint2, value), reinterpret_cast<native_uint2*>(dst));
#else
    uint32_t tmp0 = value.x;
    uint32_t tmp1 = value.y;
    asm volatile("st.global.wt.v2.b32 [%0],{%1,%2};" ::"l"(dst), "r"(tmp0), "r"(tmp1));
#endif
}

__always_inline __device__ void store_nc(uint4* __restrict__ dst, const uint4& value) {
#if FREETOKEN_USE_ROCM
    __builtin_nontemporal_store(
        __builtin_bit_cast(native_uint4, value), reinterpret_cast<native_uint4*>(dst));
#else
    uint32_t tmp0 = value.x;
    uint32_t tmp1 = value.y;
    uint32_t tmp2 = value.z;
    uint32_t tmp3 = value.w;
    asm volatile("st.global.wt.v4.b32 [%0],{%1,%2,%3,%4};" ::"l"(dst), "r"(tmp0), "r"(tmp1), "r"(tmp2), "r"(tmp3));
#endif
}

__always_inline __device__ void wait_flag_clear(const int32_t* __restrict__ flag_ptr) {
    // Exponential backoff to avoid hammering a global atomic in a tight loop.
    auto* flag = reinterpret_cast<int*>(const_cast<int32_t*>(flag_ptr));
    uint32_t sleep_ns = 128;
    while (atomicAdd(flag, 0) > 0) {
#if !FREETOKEN_USE_ROCM && __CUDA_ARCH__ >= 700
        __nanosleep(sleep_ns);
#endif
        sleep_ns = sleep_ns < 2048 ? (sleep_ns << 1) : 2048;
    }
}

template <std::size_t kUnit>
using mem_package_t = decltype(get_mem_package<kUnit>());

template <std::size_t kBytes, std::size_t kUnit, std::size_t kThreads>
__always_inline __device__ auto load_vec(const void* __restrict__ src) {
    using Package = mem_package_t<kUnit>;
    constexpr auto kBytesPerLoop = sizeof(Package) * kThreads;
    constexpr auto kLoopCount = kBytes / kBytesPerLoop;
    static_assert(kBytes % kBytesPerLoop == 0, "kBytes must be multiple of 128 bytes");

    const auto src_packed = static_cast<const Package*>(src);
    const auto lane_id = threadIdx.x % kThreads;
    device::device_vec<Package, kLoopCount> vec;

#pragma unroll kLoopCount
    for (std::size_t i = 0; i < kLoopCount; ++i) {
        const auto j = i * kThreads + lane_id;
        vec.data[i] = load_nc(src_packed + j);
    }

    return vec;
}

template <std::size_t kBytes, std::size_t kUnit, std::size_t kThreads, typename Tp>
__always_inline __device__ void store_vec(void* __restrict__ dst, const Tp& vec) {
    using Package = mem_package_t<kUnit>;
    constexpr auto kBytesPerLoop = sizeof(Package) * kThreads;
    constexpr auto kLoopCount = kBytes / kBytesPerLoop;
    static_assert(kBytes % kBytesPerLoop == 0, "kBytes must be multiple of 128 bytes");
    static_assert(std::is_same_v<Tp, device::device_vec<Package, kLoopCount>>);

    const auto dst_packed = static_cast<Package*>(dst);
    const auto lane_id = threadIdx.x % kThreads;

#pragma unroll kLoopCount
    for (std::size_t i = 0; i < kLoopCount; ++i) {
        const auto j = i * kThreads + lane_id;
        details::store_nc(dst_packed + j, vec.data[i]);
    }
}

}



/*
Each worker has `kWorkerThreads` threads and handles `kWorkersFeatures` features for one index.
For one index that num_feat is large, we split it and use multiple workers to handle it in parallel.

cost of pre index read = [read index] + [copy kWorkersFeatures data]

For num_feat be small (<=1024) while length is large, set kWorkerThreads = 8:
    - so a warp (32 threads) can handle 4 indices in parallel.
    - cost one step to read 4 indices (reduce index read cost)

For num_feat be large (>2048), while length is small, set kWorkerThreads = 32, kWorkersFeatures=1024:
    - so enough threads parrallel to copy data for one index.

In one worker:
unroll `kUnrollCount` times to copy data.
each thread will use sizeof(Dtype) * kUnrollCount Bytes in one iteration.

launch (kNumBlocks, kNumThreads)

*/

template <
    typename IdType,
    std::size_t kFeatureBytes,
    std::size_t kWorkerThreads,
    std::size_t kWorkersFeatures,
    std::size_t kNumThreads, // should equal to blockDim.x
    std::size_t kNumBlocks,  // should equal to gridDim.x
    std::size_t kMaxOccupancy,
    bool kWaitOnFlag
>
__global__ __launch_bounds__(kNumThreads, kMaxOccupancy) void fast_index_copy(
    void* __restrict__ dst_ptr,
    const void* __restrict__ indices_dst,
    void* __restrict__ src_ptr,
    const void* __restrict__ indices_src,
    std::size_t length,
    const int64_t* __restrict__ valid_length_ptr,
    int32_t* sync_flag_ptr
) {
    using namespace device;
    static_assert(kNumThreads % kWorkerThreads == 0);
    constexpr auto kWorkersPerBlock = kNumThreads / kWorkerThreads;
    constexpr auto kWorkers = kWorkersPerBlock * kNumBlocks;
    
    const auto length_limit = valid_length_ptr ? static_cast<std::size_t>(valid_length_ptr[0]) : length;
    
    static_assert(kFeatureBytes % kWorkersFeatures == 0, "kFeatureBytes must be multiple of kWorkersFeatures");
    const auto kWorkersPerIndex = ((kFeatureBytes + kWorkersFeatures - 1) / kWorkersFeatures); // TODO: support not divisible
    
    const auto worker_id = blockIdx.x * kWorkersPerBlock + threadIdx.x / kWorkerThreads;

    constexpr auto kGranularity = 128 / kWorkerThreads;


    const auto total_work_items = length_limit * kWorkersPerIndex;
    const auto max_loops = (total_work_items + kWorkers - 1) / kWorkers;

    // Keep loop trip count identical across workers so future synchronization points
    // (e.g. block/warp polling logic) can be inserted safely.
    for (std::size_t loop = 0; loop < max_loops; ++loop) {
        if constexpr (kWaitOnFlag) {
            // One thread per block polls the shared flag and gates this loop.
            // All threads must execute this barrier the same number of times.
            if (threadIdx.x == 0) {
                details::wait_flag_clear(sync_flag_ptr);
            }
            __syncthreads();
        }

        const auto i = worker_id + loop * kWorkers;
        if (i >= total_work_items) {
            continue;
        }

        const auto index_id = i / kWorkersPerIndex;
        const auto index_subid = i % kWorkersPerIndex;
        const auto pos_src = static_cast<const IdType*>(indices_src)[index_id];
        const auto pos_dst = static_cast<const IdType*>(indices_dst)[index_id];

        const auto col = index_subid * kWorkersFeatures;
        const auto src_base = pointer::offset(src_ptr, pos_src * kFeatureBytes + col);
        const auto dst_base = pointer::offset(dst_ptr, pos_dst * kFeatureBytes + col);

        const auto vec = details::load_vec<kWorkersFeatures, kGranularity, kWorkerThreads>(src_base);
        details::store_vec<kWorkersFeatures, kGranularity, kWorkerThreads>(dst_base, vec);
    }
}

template <typename T>
__global__ void update_copy_flag_kernel(T* flag_ptr, int64_t delta) {
    if (blockIdx.x == 0 && threadIdx.x == 0) {
        atomicAdd(reinterpret_cast<int*>(flag_ptr), static_cast<int>(delta));
    }
}

// ---------------------------------------------------------------------------
// Multi-bank fused index copy. The offload cache copies the SAME rows
// (dst_indices=evict_slots <- src_indices) for every registered bank, but the
// banks have distinct per-row feature byte sizes, so the single-bank kernel above
// needs one launch per bank (e.g. 6 banks * 36 layers = 216 launches/decode step,
// all near-empty at a warm/full cache). This fuses every bank into one launch:
// block b copies bank `b = blockIdx.x / kBlocksPerBank`, grid-striding over that
// bank's (num_indices * feat/16) 16-byte units. Pointers + feature sizes are passed
// as small device arrays (built once by the cache), so it stays CUDA-graph capturable.
// With wait_flag set, each block first waits for *wait_flag >= 1, a flag in mapped host memory the CPU sets once the source rows are written.
template <typename IdType, std::size_t kNumThreads, std::size_t kBlocksPerBank>
__global__ __launch_bounds__(kNumThreads) void fast_index_copy_multi(
    const int64_t* __restrict__ dst_ptrs,     // [B] device, each base addr of a bank slot cache
    const int64_t* __restrict__ src_ptrs,     // [B] device, each GPU-visible base addr of a bank host source
    const int64_t* __restrict__ feat_bytes,   // [B] device, per-row bytes (multiple of 16)
    const void* __restrict__ dst_indices,     // [L]
    const void* __restrict__ src_indices,     // [L], or null: row i copies source row i
    const int64_t* __restrict__ valid_length, // [1] or null
    const volatile int64_t* wait_flag,        // GPU-visible address, or null: no wait
    int64_t length,                           // max L
    int64_t num_banks
) {
    if (wait_flag != nullptr) {
        if (threadIdx.x == 0) {
            while (*wait_flag < 1) {
#if !FREETOKEN_USE_ROCM && __CUDA_ARCH__ >= 700
                __nanosleep(100);
#endif
            }
            // with the volatile read above, an acquire: the block reads the rows written before the flag
            __threadfence_system();
        }
        __syncthreads();
    }
    const int b = static_cast<int>(blockIdx.x / kBlocksPerBank);
    if (b >= num_banks) {
        return;
    }
    const int blk = static_cast<int>(blockIdx.x % kBlocksPerBank);
    const auto* src = reinterpret_cast<const uint8_t*>(src_ptrs[b]);
    auto* dst = reinterpret_cast<uint8_t*>(dst_ptrs[b]);
    const int64_t feat = feat_bytes[b];
    const int64_t n = valid_length ? valid_length[0] : length;
    const int64_t units = feat >> 4;  // 16-byte (uint4) units per row; feat % 16 == 0
    const int64_t total = n * units;
    const auto* di = static_cast<const IdType*>(dst_indices);
    const auto* si = static_cast<const IdType*>(src_indices);
    const int64_t stride = static_cast<int64_t>(kBlocksPerBank) * kNumThreads;
    for (int64_t u = static_cast<int64_t>(blk) * kNumThreads + threadIdx.x; u < total; u += stride) {
        const int64_t row = u / units;
        const int64_t col = (u - row * units) << 4;  // byte offset within the row
        const int64_t pd = static_cast<int64_t>(di[row]);
        const int64_t ps = si ? static_cast<int64_t>(si[row]) : row;
        const uint4 v = *reinterpret_cast<const uint4*>(src + ps * feat + col);
        *reinterpret_cast<uint4*>(dst + pd * feat + col) = v;
    }
}
