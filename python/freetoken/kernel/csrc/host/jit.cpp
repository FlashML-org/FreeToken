#include <freetoken/launch.h>
#include <freetoken/utils.h>

#include <tvm/ffi/container/array.h>
#include <tvm/ffi/function.h>
#include <tvm/ffi/string.h>

#include <cstdint>

namespace {

auto load_kernels(const tvm::ffi::Bytes &image, const tvm::ffi::Array<tvm::ffi::String> &names)
    -> tvm::ffi::Array<int64_t> {
  using namespace host;
  // modules are never unloaded, so the handles stay valid for the process lifetime
  auto handles = tvm::ffi::Array<int64_t>{};
#if FREETOKEN_USE_ROCM
  auto module = hipModule_t{};
  CUDA_CHECK(::hipModuleLoadData(&module, image.data()));
  for (const auto &name : names) {
    auto function = hipFunction_t{};
    CUDA_CHECK(::hipModuleGetFunction(&function, module, name.c_str()));
    handles.push_back(reinterpret_cast<int64_t>(function));
  }
#else
  auto library = cudaLibrary_t{};
  CUDA_CHECK(::cudaLibraryLoadData(&library, image.data(), nullptr, nullptr, 0, nullptr, nullptr, 0));
  for (const auto &name : names) {
    auto kernel = cudaKernel_t{};
    CUDA_CHECK(::cudaLibraryGetKernel(&kernel, library, name.c_str()));
    handles.push_back(reinterpret_cast<int64_t>(kernel));
  }
#endif
  return handles;
}

} // namespace

TVM_FFI_DLL_EXPORT_TYPED_FUNC(load_kernels, load_kernels);
