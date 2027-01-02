#include <freetoken/launch.h>

#if !FREETOKEN_USE_ROCM
#include <freetoken/expert_decode.h>
#include <freetoken/tensor.h>
#include <tvm/ffi/container/tensor.h>
#include <tvm/ffi/function.h>

namespace {

using namespace expert_codec;

// Query once per binding. A binding belongs to one CUDA device.
int full_grid(const void *kernel, int device) {
  int per_sm = 0, sms = 0;
  host::CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per_sm, kernel, kLanes, 0));
  host::CUDA_CHECK(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, device));
  return per_sm * sms;
}

tvm::ffi::Function expert_decode_bind(int64_t i32, int64_t i64, int device_id) {
  const auto k32 = reinterpret_cast<void *>(i32);
  const auto k64 = reinterpret_cast<void *>(i64);
  const int cap32 = full_grid(k32, device_id);
  const int cap64 = full_grid(k64, device_id);
  return tvm::ffi::Function::FromTyped([=](tvm::ffi::TensorView desc, tvm::ffi::TensorView dst_indices, tvm::ffi::TensorView src_indices,
                  tvm::ffi::Optional<tvm::ffi::TensorView> num_indices, int64_t max_blocks) {
    using namespace host;
    using namespace expert_codec;
    auto B = SymbolicSize{"num_banks"};
    auto L = SymbolicSize{"indices length"};
    auto device = SymbolicDevice{};
    auto indices_dtype = SymbolicDType{};

    TensorMatcher({B, kDescCols}).with_dtype<int64_t>().with_device<kDLCPU>().verify(desc);
    TensorMatcher({L}).with_dtype<int32_t, int64_t>(indices_dtype).with_device<kDLCUDA>(device)
        .verify(dst_indices).verify(src_indices);
    const int64_t* num_ptr = nullptr;
    if (num_indices.has_value()) {
      TensorMatcher({1}).with_dtype<int64_t>().with_device<kDLCUDA>(device).verify(num_indices.value());
      num_ptr = static_cast<const int64_t*>(num_indices.value().data_ptr());
    }
    const int num_banks = static_cast<int>(B.unwrap());
    RuntimeCheck(num_banks >= 1 && num_banks <= kMaxBanks, "expert_decode_copy: 1..", kMaxBanks, " banks, got ", num_banks);

    Params p{};
    const auto* d = static_cast<const int64_t*>(desc.data_ptr());
    int64_t items = 0;
    for (int b = 0; b < num_banks; ++b) {
      const int64_t* row = d + b * kDescCols;
      Bank bk{row[0], row[1], row[2], row[3], row[4], row[5], row[6], row[7]};
      RuntimeCheck(bk.items >= 1, "expert_decode_copy: bank ", b, " has no work items");
      if (bk.kind == 0) {
        RuntimeCheck(bk.dst_row == bk.items * kChunk && bk.offsets != 0 && bk.lut != 0,
                     "expert_decode_copy: coded bank ", b, " descriptor is inconsistent");
      } else {
        RuntimeCheck(bk.items == 1 && bk.dst_row % 16 == 0 && bk.src_stride == bk.dst_row,
                     "expert_decode_copy: raw bank ", b, " rows must be 16-byte multiples");
      }
      RuntimeCheck(bk.dst % 16 == 0 && bk.src % 16 == 0 && bk.src_stride % 16 == 0 && (bk.kind != 0 || bk.lut % 16 == 0),
                   "expert_decode_copy: bank ", b, " is not 16-byte aligned");
      p.banks[b] = bk;
      items += bk.items;
    }
    const auto length = static_cast<int64_t>(L.unwrap());
    p.num_banks = num_banks;
    p.items_per_index = items;
    p.dst_indices = dst_indices.data_ptr();
    p.src_indices = src_indices.data_ptr();
    p.num_indices = num_ptr;
    p.length = length;
    if (length == 0) return;

    const auto dev = device.unwrap();
    const bool use_int32 = indices_dtype.unwrap().bits == 32;
    RuntimeCheck(dev.device_id == device_id, "expert_decode_copy: wrong device");
    const int64_t cap = max_blocks > 0 ? max_blocks : (use_int32 ? cap32 : cap64);
    const int64_t work = length * items;
    // The codec passes one by-value grid-constant struct. The generic launch
    // helper only accepts 8-byte scalars and pointers.
    cudaLaunchConfig_t cfg{};
    cfg.gridDim = dim3(static_cast<unsigned>(work < cap ? work : cap));
    cfg.blockDim = dim3(kLanes);
    cfg.stream = LaunchKernel::resolve_device(dev);
    void *args[] = {&p};
    CUDA_CHECK(::cudaLaunchKernelExC(&cfg, use_int32 ? k32 : k64, args));
  });
}

} // namespace

TVM_FFI_DLL_EXPORT_TYPED_FUNC(expert_decode_bind, expert_decode_bind);
#endif
