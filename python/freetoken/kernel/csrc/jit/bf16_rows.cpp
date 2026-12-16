#include <freetoken/launch.h>
#include <freetoken/tensor.h>
#include <freetoken/utils.h>

#include <tvm/ffi/container/tensor.h>
#include <tvm/ffi/function.h>

namespace {

using namespace host;
using tvm::ffi::TensorView;
using Pack = Kernel<void(const void *, void *, void *, void *)>;
using Expand = Kernel<void(const void *, const void *, void *)>;
using Gemv = Kernel<void(const void *, const void *, const void *, const void *, const void *, void *, std::size_t)>;

void check_bf16(TensorView t) {
  const auto dt = t.dtype();
  RuntimeCheck(dt.code == kDLBfloat && dt.bits == 16 && dt.lanes == 1);
}

tvm::ffi::Function pack_rows_bind(int64_t handle, int64_t n, int64_t k) {
  return tvm::ffi::Function::FromTyped([=, kernel = Pack{handle}](
      TensorView x, TensorView rows, TensorView extra, TensorView used) {
    auto d = SymbolicDevice{};
    auto e = SymbolicSize{"experts"};
    check_bf16(x);
    TensorMatcher({e, n, k}).with_device<kDLCUDA>(d).verify(x);
    TensorMatcher({e, n * k / 256 * 97}).with_dtype<int32_t>().with_device<kDLCUDA>(d).verify(rows);
    TensorMatcher({e.unwrap() * n * k / 8}).with_dtype<int32_t>().with_device<kDLCUDA>(d).verify(extra);
    TensorMatcher({1}).with_dtype<int32_t>().with_device<kDLCUDA>(d).verify(used);
    LaunchKernel(dim3(n * k / 1024, e.unwrap()), 128, d.unwrap())(
        kernel, x.data_ptr(), rows.data_ptr(), extra.data_ptr(), used.data_ptr());
  });
}

tvm::ffi::Function expand_rows_bind(int64_t handle, int64_t n, int64_t k) {
  return tvm::ffi::Function::FromTyped([=, kernel = Expand{handle}](
      TensorView rows, TensorView extra, TensorView x) {
    auto d = SymbolicDevice{};
    auto e = SymbolicSize{"experts"};
    check_bf16(x);
    TensorMatcher({e, n, k}).with_device<kDLCUDA>(d).verify(x);
    TensorMatcher({e, n * k / 256 * 97}).with_dtype<int32_t>().with_device<kDLCUDA>(d).verify(rows);
    TensorMatcher({-1}).with_dtype<int32_t>().with_device<kDLCUDA>(d).verify(extra);
    LaunchKernel(dim3(n * k / 1024, e.unwrap()), 128, d.unwrap())(
        kernel, rows.data_ptr(), extra.data_ptr(), x.data_ptr());
  });
}

tvm::ffi::Function row_gemv_bind(int64_t handle, int64_t n, int64_t k, bool down) {
  return tvm::ffi::Function::FromTyped([=, kernel = Gemv{handle}](
      TensorView rows, TensorView extra, TensorView x, TensorView ids, TensorView weights, TensorView out) {
    auto d = SymbolicDevice{};
    auto m = SymbolicSize{"tokens"}, r = SymbolicSize{"top_k"};
    check_bf16(x);
    check_bf16(out);
    TensorMatcher({m, r}).with_dtype<int32_t>().with_device<kDLCUDA>(d).verify(ids);
    TensorMatcher({m, r}).with_dtype<float>().with_device<kDLCUDA>(d).verify(weights);
    TensorMatcher({m, r, n}).with_device<kDLCUDA>(d).verify(out);
    const auto routes = m.unwrap() * r.unwrap();
    TensorMatcher({down ? routes : m.unwrap(), k}).with_device<kDLCUDA>(d).verify(x);
    TensorMatcher({-1, n * k / 256 * 97}).with_dtype<int32_t>().with_device<kDLCUDA>(d).verify(rows);
    TensorMatcher({-1}).with_dtype<int32_t>().with_device<kDLCUDA>(d).verify(extra);
    RuntimeCheck(routes <= 65535);
    if (routes) LaunchKernel(dim3(n / 16, routes), 128, d.unwrap())(
        kernel, rows.data_ptr(), extra.data_ptr(), x.data_ptr(), ids.data_ptr(), weights.data_ptr(),
        out.data_ptr(), std::size_t(r.unwrap()));
  });
}

} // namespace

TVM_FFI_DLL_EXPORT_TYPED_FUNC(pack_rows_bind, pack_rows_bind);
TVM_FFI_DLL_EXPORT_TYPED_FUNC(expand_rows_bind, expand_rows_bind);
TVM_FFI_DLL_EXPORT_TYPED_FUNC(row_gemv_bind, row_gemv_bind);
