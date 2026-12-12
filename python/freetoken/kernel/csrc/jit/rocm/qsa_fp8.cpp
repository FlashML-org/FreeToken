#include <freetoken/launch.h>
#include <tvm/ffi/container/tensor.h>
#include <tvm/ffi/function.h>

namespace {
using Tensor = tvm::ffi::TensorView;
using P = void *;
using I = std::int64_t;
using Partial = host::Kernel<void(P, P, P, P, P, P, P, P, P, P, P, P,
                                  I, I, I, I, I, I, I, I, I, I, I, I, I, I, I, I, I, I, I)>;
using Merge = host::Kernel<void(P, P, P, I, I, I, I)>;

// The Python adapter checks the layouts before binding these typed launches.
tvm::ffi::Function qsa_fp8_bind(I partial_handle, I merge_handle) {
  return tvm::ffi::Function::FromTyped(
      [partial = Partial{partial_handle}, merge = Merge{merge_handle}](
          Tensor q, Tensor k, Tensor v, Tensor ks, Tensor vs, Tensor idx, Tensor table,
          Tensor req, Tensor positions, Tensor po, Tensor lse, Tensor out, I splits) {
        const auto heads = q.size(1);
        host::LaunchKernel(dim3(4, 2, splits), 128, q.device())(
            partial, q.data_ptr(), k.data_ptr(), v.data_ptr(), ks.data_ptr(), vs.data_ptr(),
            idx.data_ptr(), table.data_ptr(), req.data_ptr(), positions.data_ptr(),
            po.data_ptr(), lse.data_ptr(),
            out.data_ptr(), idx.size(1), k.size(0), table.size(0), table.size(1), splits,
            q.stride(0), q.stride(1), k.stride(0), k.stride(1), k.stride(2),
            v.stride(0), v.stride(1), v.stride(2), ks.stride(0), vs.stride(0),
            idx.stride(0), table.stride(0), out.stride(0), out.stride(1));
        if (splits > 1) {
          host::LaunchKernel(dim3(4, heads), 256, q.device())(
              merge, po.data_ptr(), lse.data_ptr(), out.data_ptr(), heads, splits,
              out.stride(0), out.stride(1));
        }
      });
}
} // namespace

TVM_FFI_DLL_EXPORT_TYPED_FUNC(qsa_fp8_bind, qsa_fp8_bind);
