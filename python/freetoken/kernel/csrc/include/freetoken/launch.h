#pragma once

#include <freetoken/hip_compat.h>
#include <freetoken/utils.h>

#include <dlpack/dlpack.h>
#include <tvm/ffi/extra/c_env_api.h>

#include <cstddef>
#include <cstdint>
#include <source_location>
#include <type_traits>

namespace host {

inline auto
CUDA_CHECK(::cudaError_t error,
           std::source_location location = std::source_location::current())
    -> void {
  if (error != ::cudaSuccess) {
    [[unlikely]];
    ::host::panic(location, "CUDA error: ", ::cudaGetErrorString(error));
  }
}

inline auto
CUDA_CHECK(std::source_location location = std::source_location::current())
    -> void {
  return CUDA_CHECK(::cudaGetLastError(), location);
}

// A kernel handle from a JIT image, typed by the kernel's device signature.
// Every parameter is 8 bytes, so a type that differs from the device declaration still packs the same argument buffer.
template <typename F> struct Kernel;

template <typename... Params> struct Kernel<void(Params...)> {
  static_assert(((std::is_pointer_v<Params> || (std::is_integral_v<Params> && sizeof(Params) == 8)) && ...),
                "JIT kernel parameters must be pointers or 64-bit integers");
  explicit Kernel(std::int64_t handle) : handle(reinterpret_cast<void *>(handle)) {
#if !FREETOKEN_USE_ROCM
    // the device code is compiled at runtime, so only the loaded kernel can tell whether this signature still matches it
    auto offset = std::size_t{}, size = std::size_t{};
    for (auto i = std::size_t{}; i < sizeof...(Params); ++i) {
      CUDA_CHECK(::cudaFuncGetParamInfo(this->handle, i, &offset, &size));
      RuntimeCheck(size == 8, "JIT kernel parameter ", i, " is ", size, " bytes, expected 8");
    }
    const auto extra = ::cudaFuncGetParamInfo(this->handle, sizeof...(Params), &offset, &size);
    ::cudaGetLastError();
    RuntimeCheck(extra != ::cudaSuccess, "JIT kernel takes more than ", sizeof...(Params), " parameters");
#endif
  }
  void *handle;
};

template <typename T> inline constexpr bool is_jit_kernel = false;
template <typename F> inline constexpr bool is_jit_kernel<Kernel<F>> = true;

struct LaunchKernel {
public:
  explicit LaunchKernel(dim3 grid_dim, dim3 block_dim, DLDevice device,
                        std::size_t dynamic_shared_mem_bytes = 0) noexcept
      : m_config(s_make_config(grid_dim, block_dim, resolve_device(device),
                               dynamic_shared_mem_bytes)) {}

  explicit LaunchKernel(dim3 grid_dim, dim3 block_dim, cudaStream_t stream,
                        std::size_t dynamic_shared_mem_bytes = 0) noexcept
      : m_config(s_make_config(grid_dim, block_dim, stream,
                               dynamic_shared_mem_bytes)) {}

  static auto resolve_device(DLDevice device) -> cudaStream_t {
    return static_cast<cudaStream_t>(
        ::TVMFFIEnvGetStream(device.device_type, device.device_id));
  }

  LaunchKernel(const LaunchKernel &) = delete;
  LaunchKernel &operator=(const LaunchKernel &) = delete;

  template <typename T, typename... Args>
    requires(!is_jit_kernel<std::remove_cvref_t<T>>)
  auto operator()(T &&kernel, Args &&...args) const -> void {
    // unqualified so host-only TUs, which lack the templated overload from cuda_runtime.h, still parse
    CUDA_CHECK(
        cudaLaunchKernelEx(&m_config, kernel, std::forward<Args>(args)...));
  }

  template <typename... Params>
  auto operator()(const Kernel<void(Params...)> &kernel, std::type_identity_t<Params>... args) const -> void {
    void *arg_ptrs[] = {static_cast<void *>(&args)...};
#if FREETOKEN_USE_ROCM
    CUDA_CHECK(::hipModuleLaunchKernel(static_cast<hipFunction_t>(kernel.handle), m_config.gridDim.x,
                                       m_config.gridDim.y, m_config.gridDim.z, m_config.blockDim.x,
                                       m_config.blockDim.y, m_config.blockDim.z, m_config.dynamicSmemBytes,
                                       m_config.stream, arg_ptrs, nullptr));
#else
    CUDA_CHECK(::cudaLaunchKernelExC(&m_config, kernel.handle, arg_ptrs));
#endif
  }

  auto with_attr(bool use_pdl) -> LaunchKernel & {
#if FREETOKEN_USE_ROCM
    (void)use_pdl;
    m_config.numAttrs = 0;
#else
    if (use_pdl) {
      m_attr_cache.id = ::cudaLaunchAttributeProgrammaticStreamSerialization;
      m_attr_cache.val.programmaticStreamSerializationAllowed = 1;
      m_config.attrs = &m_attr_cache;
      m_config.numAttrs = 1;
    } else {
      m_config.numAttrs = 0;
    }
#endif
    return *this;
  }

private:
  static auto s_make_config(dim3 grid_dim, dim3 block_dim, cudaStream_t stream,
                            std::size_t smem) -> cudaLaunchConfig_t {
    auto config = ::cudaLaunchConfig_t{};
    config.gridDim = grid_dim;
    config.blockDim = block_dim;
    config.dynamicSmemBytes = smem;
    config.stream = stream;
    config.numAttrs = 0;
    return config;
  }
  cudaLaunchConfig_t m_config;
#if !FREETOKEN_USE_ROCM
  cudaLaunchAttribute m_attr_cache;
#endif
};

} // namespace host
