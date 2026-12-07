#pragma once

// Device helpers. Also compiled by NVRTC, so only std headers that NVRTC can map onto cuda/std.
#ifndef FREETOKEN_USE_ROCM
#if defined(__HIP_PLATFORM_AMD__)
#include <hip/hip_runtime.h>
#define FREETOKEN_USE_ROCM 1
#else
#define FREETOKEN_USE_ROCM 0
#endif
#endif

#include <concepts>
#include <cstddef>
#include <type_traits>

#ifndef __always_inline
#define __always_inline __inline__ __attribute__((always_inline))
#endif

namespace device {

inline constexpr auto kWarpThreads = 32u;

template <std::integral T, std::integral U>
__always_inline __device__ constexpr auto div_ceil(T a, U b) {
  return (a + b - 1) / b;
}

namespace pointer {

// we only allow void * pointer arithmetic for safety

template <typename T, std::integral... U>
__always_inline __device__ auto offset(T *ptr, U... offset) -> void * {
  static_assert(std::is_same_v<T, void>,
                "Pointer arithmetic is only allowed for void* pointers");
  return static_cast<char *>(ptr) + (... + offset);
}

template <typename T, std::integral... U>
__always_inline __device__ auto offset(const T *ptr, U... offset) -> const
    void * {
  static_assert(std::is_same_v<T, void>,
                "Pointer arithmetic is only allowed for void* pointers");
  return static_cast<const char *>(ptr) + (... + offset);
}

} // namespace pointer

namespace PDL {

// griddepcontrol needs sm_90+; older archs and HIP keep normal stream ordering.
template <bool kUsePDL> __always_inline __device__ void wait() {
#if !FREETOKEN_USE_ROCM && __CUDA_ARCH__ >= 900
  if constexpr (kUsePDL) {
    asm volatile("griddepcontrol.wait;" ::: "memory");
  }
#endif
}

template <bool kUsePDL> __always_inline __device__ void launch() {
#if !FREETOKEN_USE_ROCM && __CUDA_ARCH__ >= 900
  if constexpr (kUsePDL) {
    asm volatile("griddepcontrol.launch_dependents;" :::);
  }
#endif
}

} // namespace PDL

} // namespace device
