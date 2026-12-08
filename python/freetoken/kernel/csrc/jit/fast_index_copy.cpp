#include <freetoken/launch.h>
#include <freetoken/pinned.h>
#include <freetoken/tensor.h>
#include <freetoken/utils.h>

#include <dlpack/dlpack.h>
#include <tvm/ffi/container/tensor.h>
#include <tvm/ffi/function.h>

#include <cstddef>
#include <cstdint>
#include <optional>

namespace {

using tvm::ffi::Optional;
using tvm::ffi::TensorView;

using CopyKernel = host::Kernel<void(void *, const void *, void *, const void *, std::size_t,
                                     const int64_t *, int32_t *)>;
using FlagKernel = host::Kernel<void(int32_t *, int64_t)>;
using MultiCopyKernel =
    host::Kernel<void(const int64_t *, const int64_t *, const int64_t *, const void *, const void *,
                      const int64_t *, const volatile int64_t *, int64_t, int64_t)>;

auto get_sync_flag_ptr(TensorView sync_flag, host::SymbolicDevice &device) -> int32_t * {
  auto flag_dtype = host::SymbolicDType{};
  host::TensorMatcher({1})
      .with_dtype<int32_t>(flag_dtype)
      .with_device<kDLCUDA, kDLROCM>(device)
      .verify(sync_flag);
  return static_cast<int32_t *>(sync_flag.data_ptr());
}

// Manually update the sync flag by delta. Use for signaling normal-priority
// workers to pause (delta > 0) or resume (delta < 0).
tvm::ffi::Function update_copy_flag_bind(int64_t kernel) {
  return tvm::ffi::Function::FromTyped([flag = FlagKernel{kernel}](TensorView sync_flag, int64_t delta) {
    auto device = host::SymbolicDevice{};
    auto *flag_ptr = get_sync_flag_ptr(sync_flag, device);
    host::LaunchKernel(1, 1, device.unwrap())(flag, flag_ptr, delta);
  });
}

enum class PriorityMode : int64_t { kDefault, kHigh, kNormal };

struct CopyKernels {
  CopyKernel i32, i64;
  std::size_t feature_bytes, num_threads, num_blocks;
};

void fast_index_copy(const CopyKernels &k, const FlagKernel *flag, PriorityMode mode, TensorView dst,
                     TensorView dst_indices, TensorView src, TensorView src_indices,
                     Optional<TensorView> num_indices, Optional<TensorView> sync_flag) {
  using namespace host;
  auto D = SymbolicSize{"feature dimension"};
  auto L = SymbolicSize{"indices length"};

  auto data_dtype = SymbolicDType{};
  auto indices_dtype = SymbolicDType{};
  auto device = SymbolicDevice{};
  auto num_indices_dtype = SymbolicDType{};

  TensorMatcher({-1, D})
      .with_dtype(data_dtype)
      .with_device<kDLCUDA, kDLROCM, kDLCUDAHost, kDLROCMHost, kDLCPU>()
      .verify(src);

  TensorMatcher({-1, D})
      .with_dtype(data_dtype)
      .with_device<kDLCUDA, kDLROCM, kDLCUDAHost, kDLROCMHost, kDLCPU>()
      .verify(dst);

  TensorMatcher({L})
      .with_dtype<int32_t, int64_t>(indices_dtype)
      .with_device<kDLCUDA, kDLROCM>(device)
      .verify(src_indices)
      .verify(dst_indices);

  const int64_t *num_indices_data_ptr = nullptr;
  if (num_indices.has_value()) {
    const auto num_indices_tensor = num_indices.value();
    TensorMatcher({1})
        .with_dtype<int64_t>(num_indices_dtype)
        .with_device<kDLCUDA, kDLROCM>(device)
        .verify(num_indices_tensor);

    num_indices_data_ptr = static_cast<const int64_t *>(num_indices_tensor.data_ptr());
  }

  // verify dimension match
  const auto dtype_size = dtype_bytes(data_dtype.unwrap());
  const auto element_bytes = D.unwrap() * dtype_size;
  RuntimeCheck(k.feature_bytes == element_bytes, "HicacheKernel: cache dimension mismatch.");

  const auto dst_ptr = device_alias(dst.data_ptr(), dst.device());
  const auto src_ptr = device_alias(src.data_ptr(), src.device());
  const auto dst_indices_ptr = dst_indices.data_ptr();
  const auto src_indices_ptr = src_indices.data_ptr();
  const auto length = static_cast<std::size_t>(L.unwrap());
  const auto &kernel = indices_dtype.unwrap().bits == 32 ? k.i32 : k.i64;
  const auto _device = device.unwrap();
  const auto launch = [&](int32_t *sync_flag_ptr) {
    LaunchKernel(k.num_blocks, k.num_threads, _device)(kernel, dst_ptr, dst_indices_ptr, src_ptr,
                                                       src_indices_ptr, length,
                                                       num_indices_data_ptr, sync_flag_ptr);
  };

  if (mode == PriorityMode::kDefault) {
    launch(nullptr);
    return;
  }
  RuntimeCheck(sync_flag.has_value(), "sync_flag is required for high/normal priority modes.");
  auto *sync_flag_ptr = get_sync_flag_ptr(sync_flag.value(), device);

  if (mode == PriorityMode::kHigh) {
    LaunchKernel(1, 1, _device)(*flag, sync_flag_ptr, int64_t{1});
    try {
      launch(nullptr);
    } catch (...) {
      LaunchKernel(1, 1, _device)(*flag, sync_flag_ptr, int64_t{-1});
      throw;
    }
    LaunchKernel(1, 1, _device)(*flag, sync_flag_ptr, int64_t{-1});
    return;
  }

  launch(sync_flag_ptr);
}

// Returns fast_index_copy() for one priority mode with its kernels bound; called once per shape and mode.
// kernel_i32 / kernel_i64 wait on the sync flag in normal mode; flag_kernel is used in high mode only.
tvm::ffi::Function fast_index_copy_bind(int64_t kernel_i32, int64_t kernel_i64, int64_t flag_kernel,
                                        int64_t feature_bytes, int64_t num_threads,
                                        int64_t num_blocks, int64_t mode) {
  const auto k = CopyKernels{
      CopyKernel{kernel_i32},
      CopyKernel{kernel_i64},
      static_cast<std::size_t>(feature_bytes),
      static_cast<std::size_t>(num_threads),
      static_cast<std::size_t>(num_blocks),
  };
  const auto priority = static_cast<PriorityMode>(mode);
  if (priority == PriorityMode::kDefault) {
    return tvm::ffi::Function::FromTyped([k](TensorView dst, TensorView dst_indices, TensorView src,
                                             TensorView src_indices, Optional<TensorView> num_indices) {
      fast_index_copy(k, nullptr, PriorityMode::kDefault, dst, dst_indices, src, src_indices,
                      num_indices, Optional<TensorView>{});
    });
  }
  const auto flag = priority == PriorityMode::kHigh ? std::optional{FlagKernel{flag_kernel}} : std::nullopt;
  return tvm::ffi::Function::FromTyped(
      [k, flag, priority](TensorView dst, TensorView dst_indices, TensorView src,
                          TensorView src_indices, Optional<TensorView> num_indices,
                          TensorView sync_flag) {
        fast_index_copy(k, flag ? &*flag : nullptr, priority, dst, dst_indices, src, src_indices,
                        num_indices, sync_flag);
      });
}

struct MultiCopyKernels {
  MultiCopyKernel i32, i64;
  std::size_t num_threads, blocks_per_bank;
};

void fast_index_copy_multi(const MultiCopyKernels &k, TensorView dst_ptrs, TensorView src_ptrs,
                           TensorView feat_bytes, TensorView dst_indices,
                           Optional<TensorView> src_indices, Optional<TensorView> num_indices,
                           int64_t wait_flag) {
  using namespace host;
  auto device = SymbolicDevice{};
  auto B = SymbolicSize{"num_banks"};
  auto L = SymbolicSize{"indices length"};
  auto ptr_dtype = SymbolicDType{};
  auto indices_dtype = SymbolicDType{};
  auto num_indices_dtype = SymbolicDType{};

  TensorMatcher({B}).with_dtype<int64_t>(ptr_dtype).with_device<kDLCUDA, kDLROCM>(device)
      .verify(dst_ptrs).verify(src_ptrs).verify(feat_bytes);
  TensorMatcher({L}).with_dtype<int32_t, int64_t>(indices_dtype).with_device<kDLCUDA, kDLROCM>(device)
      .verify(dst_indices);
  const void *src_rows = nullptr;
  if (src_indices.has_value()) {
    TensorMatcher({L}).with_dtype<int32_t, int64_t>(indices_dtype).with_device<kDLCUDA, kDLROCM>(device)
        .verify(src_indices.value());
    src_rows = src_indices.value().data_ptr();
  }

  const int64_t *valid_length = nullptr;
  if (num_indices.has_value()) {
    TensorMatcher({1}).with_dtype<int64_t>(num_indices_dtype).with_device<kDLCUDA, kDLROCM>(device)
        .verify(num_indices.value());
    valid_length = static_cast<const int64_t *>(num_indices.value().data_ptr());
  }

  const auto num_banks = B.unwrap();
  const auto &kernel = indices_dtype.unwrap().bits == 32 ? k.i32 : k.i64;
  LaunchKernel(k.blocks_per_bank * num_banks, k.num_threads, device.unwrap())(
      kernel, static_cast<const int64_t *>(dst_ptrs.data_ptr()),
      static_cast<const int64_t *>(src_ptrs.data_ptr()),
      static_cast<const int64_t *>(feat_bytes.data_ptr()), dst_indices.data_ptr(), src_rows,
      valid_length, reinterpret_cast<const volatile int64_t *>(wait_flag), L.unwrap(), num_banks);
}

// Returns fast_index_copy_multi() with its kernels bound; called once per grid shape.
tvm::ffi::Function fast_index_copy_multi_bind(int64_t kernel_i32, int64_t kernel_i64,
                                              int64_t num_threads, int64_t blocks_per_bank) {
  const auto k = MultiCopyKernels{
      MultiCopyKernel{kernel_i32},
      MultiCopyKernel{kernel_i64},
      static_cast<std::size_t>(num_threads),
      static_cast<std::size_t>(blocks_per_bank),
  };
  return tvm::ffi::Function::FromTyped(
      [k](TensorView dst_ptrs, TensorView src_ptrs, TensorView feat_bytes, TensorView dst_indices,
          Optional<TensorView> src_indices, Optional<TensorView> num_indices, int64_t wait_flag) {
        fast_index_copy_multi(k, dst_ptrs, src_ptrs, feat_bytes, dst_indices, src_indices,
                              num_indices, wait_flag);
      });
}

} // namespace

TVM_FFI_DLL_EXPORT_TYPED_FUNC(update_copy_flag_bind, update_copy_flag_bind);
TVM_FFI_DLL_EXPORT_TYPED_FUNC(fast_index_copy_bind, fast_index_copy_bind);
TVM_FFI_DLL_EXPORT_TYPED_FUNC(fast_index_copy_multi_bind, fast_index_copy_multi_bind);
