#include <freetoken/launch.h>
#include <freetoken/tensor.h>
#include <freetoken/utils.h>

#include <tvm/ffi/container/tensor.h>
#include <tvm/ffi/function.h>

#include <cstddef>
#include <cstdint>

namespace {

using StoreKernel = host::Kernel<void(void *, void *, const void *, const void *, const void *,
                                      std::size_t, std::size_t, std::size_t)>;

void store(StoreKernel kernel_i32, StoreKernel kernel_i64, std::size_t element_size,
           std::size_t num_threads, bool use_pdl, const tvm::ffi::TensorView k_cache,
           const tvm::ffi::TensorView v_cache, const tvm::ffi::TensorView indices,
           const tvm::ffi::TensorView k, const tvm::ffi::TensorView v) {
  using namespace host;
  auto D = SymbolicSize{"D"}; // element size
  auto L = SymbolicSize{"L"}; // length
  auto X = SymbolicSize{"X"}; // stride kv cache
  auto Y = SymbolicSize{"Y"}; // stride kv input
  auto indices_dtype_ = SymbolicDType{};
  auto dtype_ = SymbolicDType{};
  auto device_ = SymbolicDevice{};

  TensorMatcher({-1, D}) //
      .with_strides({X, 1})
      .with_device<kDLCUDA, kDLROCM>(device_)
      .with_dtype(dtype_)
      .verify(k_cache)
      .verify(v_cache);
  TensorMatcher({L, D}) //
      .with_strides({Y, 1})
      .with_device<kDLCUDA, kDLROCM>(device_)
      .with_dtype(dtype_)
      .verify(k)
      .verify(v);
  TensorMatcher({L}) //
      .with_device<kDLCUDA, kDLROCM>(device_)
      .with_dtype<int32_t, int64_t>(indices_dtype_)
      .verify(indices);

  const auto dtype_size = dtype_bytes(dtype_.unwrap());
  RuntimeCheck(element_size == dtype_size * D.unwrap());

  const auto length = static_cast<std::size_t>(L.unwrap());
  // Empty batches are valid no-ops; do not launch a zero-sized grid.
  if (length == 0) {
    return;
  }
  const auto kernel = indices_dtype_.unwrap().bits == 32 ? kernel_i32 : kernel_i64;
  LaunchKernel(div_ceil(length, num_threads / 32), num_threads, device_.unwrap())
      .with_attr(use_pdl)(kernel, k_cache.data_ptr(), v_cache.data_ptr(), indices.data_ptr(),
                          k.data_ptr(), v.data_ptr(), X.unwrap() * dtype_size,
                          Y.unwrap() * dtype_size, length);
}

// Returns store() with everything but the tensors bound; called once per element size.
tvm::ffi::Function store_bind(int64_t kernel_i32, int64_t kernel_i64, int64_t element_size,
                              int64_t num_threads, bool use_pdl) {
  return tvm::ffi::Function::FromTyped(
      [=, i32 = StoreKernel{kernel_i32}, i64 = StoreKernel{kernel_i64}](
          const tvm::ffi::TensorView k_cache, const tvm::ffi::TensorView v_cache,
          const tvm::ffi::TensorView indices, const tvm::ffi::TensorView k,
          const tvm::ffi::TensorView v) {
        store(i32, i64, element_size, num_threads, use_pdl, k_cache, v_cache, indices, k, v);
      });
}

} // namespace

TVM_FFI_DLL_EXPORT_TYPED_FUNC(store_bind, store_bind);
