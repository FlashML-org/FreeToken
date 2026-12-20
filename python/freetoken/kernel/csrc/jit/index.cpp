#include <freetoken/launch.h>
#include <freetoken/pinned.h>
#include <freetoken/tensor.h>
#include <freetoken/utils.h>

#include <dlpack/dlpack.h>
#include <tvm/ffi/container/tensor.h>
#include <tvm/ffi/container/tuple.h>
#include <tvm/ffi/function.h>

#include <cstddef>
#include <cstdint>

namespace {

using IndexKernel = host::Kernel<void(void *, const void *, const void *, std::size_t)>;
using MaskedIndexKernel =
    host::Kernel<void(void *, const void *, const void *, std::size_t, std::size_t, std::size_t)>;

struct IndexKernels {
  IndexKernel index_i32, index_i64;
  MaskedIndexKernel masked_i32, masked_i64;
  std::size_t element_size, num_splits, num_threads;
  bool use_pdl;
};

void run_index(const IndexKernels &k, const tvm::ffi::TensorView weights,
               const tvm::ffi::TensorView indices, const tvm::ffi::TensorView output,
               tvm::ffi::Optional<tvm::ffi::Tuple<int, int>> mask_opts) {
  using namespace host;
  auto D = SymbolicSize{"D"}; // embedding size
  auto L = SymbolicSize{"L"}; // num indices
  auto device_ = SymbolicDevice{};
  auto weights_dtype_ = SymbolicDType{};
  auto indices_dtype_ = SymbolicDType{};

  // the table may live in pinned host memory, read zero-copy
  TensorMatcher({-1, D}) //
      .with_dtype(weights_dtype_)
      .with_device<kDLCUDA, kDLROCM, kDLCUDAHost, kDLROCMHost, kDLCPU>()
      .verify(weights);
  TensorMatcher({L, D}) //
      .with_dtype(weights_dtype_)
      .with_device<kDLCUDA, kDLROCM>(device_)
      .verify(output);
  TensorMatcher({L}) //
      .with_dtype<int32_t, int64_t>(indices_dtype_)
      .with_device<kDLCUDA, kDLROCM>(device_)
      .verify(indices);

  const auto device = device_.unwrap();
  const auto weights_device = weights.device();
  RuntimeCheck(weights_device.device_type != device.device_type ||
                   weights_device.device_id == device.device_id,
               "IndexKernel: weights are on another GPU than the output.");
  const auto use_int32 = indices_dtype_.unwrap().bits == 32;
  const auto num_indices = L.unwrap();
  const auto entry_size = dtype_bytes(weights_dtype_.unwrap()) * D.unwrap();
  RuntimeCheck(entry_size == k.element_size,
               "IndexKernel: element_size mismatch.");

  // Empty batches are valid no-ops; do not launch a zero-sized grid.
  if (num_indices == 0) {
    return;
  }

  const auto num_warps = k.num_splits * num_indices;
  const auto num_blocks = div_ceil(num_warps, k.num_threads / 32);
  const auto output_ptr = output.data_ptr();
  const auto weight_ptr = device_alias(weights.data_ptr(), weights_device);
  const auto indices_ptr = indices.data_ptr();

  if (mask_opts.has_value()) {
    const auto [start, length] = mask_opts.value();
    LaunchKernel(num_blocks, k.num_threads, device)
        .with_attr(k.use_pdl)(use_int32 ? k.masked_i32 : k.masked_i64, output_ptr, weight_ptr,
                              indices_ptr, num_warps, static_cast<std::size_t>(start),
                              static_cast<std::size_t>(length));
  } else {
    LaunchKernel(num_blocks, k.num_threads, device)
        .with_attr(k.use_pdl)(use_int32 ? k.index_i32 : k.index_i64, output_ptr, weight_ptr,
                              indices_ptr, num_warps);
  }
}

// Returns run_index() with the kernels and their template values bound; called once per element size.
tvm::ffi::Function index_bind(int64_t index_i32, int64_t index_i64, int64_t masked_i32,
                              int64_t masked_i64, int64_t element_size, int64_t num_splits,
                              int64_t num_threads, bool use_pdl) {
  const auto k = IndexKernels{
      IndexKernel{index_i32},
      IndexKernel{index_i64},
      MaskedIndexKernel{masked_i32},
      MaskedIndexKernel{masked_i64},
      static_cast<std::size_t>(element_size),
      static_cast<std::size_t>(num_splits),
      static_cast<std::size_t>(num_threads),
      use_pdl,
  };
  return tvm::ffi::Function::FromTyped(
      [k](const tvm::ffi::TensorView weights, const tvm::ffi::TensorView indices,
          const tvm::ffi::TensorView output,
          tvm::ffi::Optional<tvm::ffi::Tuple<int, int>> mask_opts) {
        run_index(k, weights, indices, output, mask_opts);
      });
}

} // namespace

TVM_FFI_DLL_EXPORT_TYPED_FUNC(index_bind, index_bind);
