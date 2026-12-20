#include <freetoken/launch.h>
#include <freetoken/tensor.h>
#include <freetoken/utils.h>

// NCCL is Linux-only and ROCm needs RCCL; elsewhere _host has no PyNCCL
#if defined(__linux__) && !FREETOKEN_USE_ROCM

#include <freetoken/nccl227.h>

#include <dlfcn.h>

#include <dlpack/dlpack.h>
#include <tvm/ffi/container/array.h>
#include <tvm/ffi/container/tensor.h>
#include <tvm/ffi/function.h>
#include <tvm/ffi/reflection/registry.h>

#include <bit>
#include <cstdint>
#include <memory>
#include <string>
#include <string_view>
#include <type_traits>
#include <unordered_map>

namespace {

// libnccl is opened on first use, so _host loads on machines without it; torch has loaded it already, so this finds the same copy
struct NCCL {
  decltype(&::ncclGetErrorString) GetErrorString;
  decltype(&::ncclGetUniqueId) GetUniqueId;
  decltype(&::ncclCommInitRank) CommInitRank;
  decltype(&::ncclCommDestroy) CommDestroy;
  decltype(&::ncclMemAlloc) MemAlloc;
  decltype(&::ncclMemFree) MemFree;
  decltype(&::ncclCommWindowRegister) CommWindowRegister;
  decltype(&::ncclCommWindowDeregister) CommWindowDeregister;
  decltype(&::ncclAllReduce) AllReduce;
  decltype(&::ncclAllGather) AllGather;
};

auto nccl() -> const NCCL & {
  static const auto table = [] {
    void *lib = ::dlopen("libnccl.so.2", RTLD_NOW | RTLD_LOCAL);
    host::RuntimeCheck(lib != nullptr, "PyNCCL failed to load libnccl.so.2: ", ::dlerror());
    auto bind = [lib](auto &fn, const char *name) {
      fn = reinterpret_cast<std::remove_reference_t<decltype(fn)>>(::dlsym(lib, name));
      host::RuntimeCheck(fn != nullptr, "libnccl.so.2 has no ", name, "; PyNCCL needs NCCL 2.27 or newer");
    };
    auto t = NCCL{};
    bind(t.GetErrorString, "ncclGetErrorString");
    bind(t.GetUniqueId, "ncclGetUniqueId");
    bind(t.CommInitRank, "ncclCommInitRank");
    bind(t.CommDestroy, "ncclCommDestroy");
    bind(t.MemAlloc, "ncclMemAlloc");
    bind(t.MemFree, "ncclMemFree");
    bind(t.CommWindowRegister, "ncclCommWindowRegister");
    bind(t.CommWindowDeregister, "ncclCommWindowDeregister");
    bind(t.AllReduce, "ncclAllReduce");
    bind(t.AllGather, "ncclAllGather");
    return t;
  }();
  return table;
}

using NCCLIDList = tvm::ffi::Array<char>;

auto NCCL_CHECK(::ncclResult_t result) -> void {
  if (result != ::ncclSuccess) {
    host::RuntimeCheck(false, nccl().GetErrorString(result));
  }
}

auto get_uid(const NCCLIDList &wrapper) -> ncclUniqueId {
  host::RuntimeCheck(wrapper.size() == NCCL_UNIQUE_ID_BYTES,
                     "Invalid NCCL ID wrapper size");
  ncclUniqueId id;
  std::copy(wrapper.begin(), wrapper.end(), id.internal);
  return id;
}

auto create_uid() -> NCCLIDList {
  ncclUniqueId id;
  NCCL_CHECK(nccl().GetUniqueId(&id));
  return NCCLIDList(id.internal, id.internal + NCCL_UNIQUE_ID_BYTES);
}

const auto kNCCLReduceOPMap = std::unordered_map<std::string_view, ncclRedOp_t>{
    {"sum", ::ncclSum}, {"prod", ::ncclProd}, {"max", ::ncclMax},
    {"min", ::ncclMin}, {"avg", ::ncclAvg},
};

struct DLDataTypeHash {
  auto operator()(const DLDataType &dtype) const noexcept -> std::size_t {
    return std::bit_cast<std::uint32_t>(dtype);
  }
};

template <typename = void>
auto operator==(const DLDataType &a, const DLDataType &b) -> bool {
  return a.code == b.code && a.bits == b.bits && a.lanes == b.lanes;
}

const auto kNCCLDtypeMap =
    std::unordered_map<DLDataType, ncclDataType_t, DLDataTypeHash>{
        {{DLDataTypeCode::kDLFloat, 16, 1}, ncclFloat16},
        {{DLDataTypeCode::kDLFloat, 32, 1}, ncclFloat32},
        {{DLDataTypeCode::kDLBfloat, 16, 1}, ncclBfloat16},
    };

using std::shared_ptr;

template <typename T> using shared_obj = shared_ptr<std::remove_pointer_t<T>>;

struct NCCLWrapper : public tvm::ffi::Object {
public:
  NCCLWrapper(int rank, int world_size, const size_t max_bytes, NCCLIDList uid)
      : m_rank(rank), m_world_size(world_size), m_max_bytes(max_bytes) {
    ncclUniqueId id = get_uid(uid);
    ncclComm_t comm;
    NCCL_CHECK(nccl().CommInitRank(&comm, m_world_size, id, m_rank));
    m_comm = {comm, [](ncclComm_t c) { nccl().CommDestroy(c); }};

    // Skip symmetric-window registration when max_bytes == 0 (e.g. non-NVLink PCIe),
    // keeping ncclAllReduce on NCCL's topology-aware transport selection instead of
    // forcing symmetric P2P kernels across a congested PCIe host bridge.
    if (m_max_bytes > 0) {
      void *buf;
      NCCL_CHECK(nccl().MemAlloc(&buf, m_max_bytes));
      m_sym_mem = {buf, [](void *p) { nccl().MemFree(p); }};

      ncclWindow_t win;
      NCCL_CHECK(nccl().CommWindowRegister(comm, buf, m_max_bytes, &win,
                                          NCCL_WIN_COLL_SYMMETRIC));
      m_win = {win, [comm = m_comm](ncclWindow_t w) {
                 return NCCL_CHECK(nccl().CommWindowDeregister(comm.get(), w));
               }};
    }
  }

  auto all_reduce(tvm::ffi::TensorView t, std::string op) const -> void {
    using namespace host;
    RuntimeCheck(t.device().device_type == kDLCUDA,
                 "Tensor must be on CUDA device");
    RuntimeCheck(t.is_contiguous(), "Tensor must be contiguous");
    const auto size_dim = static_cast<size_t>(t.shape().Product());
    const auto dtype = kNCCLDtypeMap.at(t.dtype());
    const auto size_bytes = size_dim * (t.dtype().bits / 8);
    const auto data_ptr = t.data_ptr();
    const auto reduce_op = kNCCLReduceOPMap.at(op);
    const auto stream = LaunchKernel::resolve_device(t.device());

    if (m_max_bytes > 0 && size_bytes <= m_max_bytes) { // use internal buffer
      const auto buf_ptr = m_sym_mem.get();
      const auto need_memcpy = (buf_ptr != data_ptr);
      if (need_memcpy) {
        CUDA_CHECK(::cudaMemcpyAsync(buf_ptr, data_ptr, size_bytes,
                                     ::cudaMemcpyDeviceToDevice, stream));
      }
      NCCL_CHECK(nccl().AllReduce(
          /*sendbuff=*/buf_ptr,
          /*recvbuff=*/buf_ptr,
          /*count=*/size_dim,
          /*datatype=*/dtype,
          /*op=*/reduce_op,
          /*comm=*/m_comm.get(),
          /*stream=*/stream));
      if (need_memcpy) {
        CUDA_CHECK(::cudaMemcpyAsync(data_ptr, buf_ptr, size_bytes,
                                     ::cudaMemcpyDeviceToDevice, stream));
      }
    } else {
      NCCL_CHECK(nccl().AllReduce(
          /*sendbuff=*/data_ptr,
          /*recvbuff=*/data_ptr,
          /*count=*/size_dim,
          /*datatype=*/dtype,
          /*op=*/reduce_op,
          /*comm=*/m_comm.get(),
          /*stream=*/stream));
    }
  }

  auto all_gather(tvm::ffi::TensorView dst, tvm::ffi::TensorView src) const
      -> void {
    using namespace host;
    RuntimeCheck(src.device().device_type == kDLCUDA,
                 "Tensor must be on CUDA device");
    RuntimeCheck(src.is_contiguous(), "Tensor must be contiguous");
    RuntimeCheck(dst.device().device_type == kDLCUDA,
                 "Tensor must be on CUDA device");
    RuntimeCheck(dst.is_contiguous(), "Tensor must be contiguous");
    RuntimeCheck(dst.size(0) == src.size(0) * m_world_size,
                 "Destination tensor has incorrect size");
    const auto size_dim = static_cast<size_t>(src.shape().Product());
    const auto dtype = kNCCLDtypeMap.at(src.dtype());
    const auto src_ptr = src.data_ptr();
    const auto dst_ptr = dst.data_ptr();
    const auto stream = LaunchKernel::resolve_device(src.device());
    // do not use internal buffer for all_gather, directly gather to output
    // tensor
    NCCL_CHECK(nccl().AllGather(
        /*sendbuff=*/src_ptr,
        /*recvbuff=*/dst_ptr,
        /*sendcount=*/size_dim,
        /*datatype=*/dtype,
        /*comm=*/m_comm.get(),
        /*stream=*/stream));
  }

  auto get_buffer() const -> void * { return m_sym_mem.get(); }

  TVM_FFI_DECLARE_OBJECT_INFO_FINAL("freetoken.NCCLWrapper", NCCLWrapper,
                                    tvm::ffi::Object);

private:
  int m_rank;
  int m_world_size;
  size_t m_max_bytes;
  shared_obj<ncclComm_t> m_comm;
  shared_ptr<void> m_sym_mem;
  shared_obj<ncclWindow_t> m_win;
};

TVM_FFI_STATIC_INIT_BLOCK() {
  namespace refl = tvm::ffi::reflection;
  refl::ObjectDef<NCCLWrapper>()
      .def(refl::init<int, int, size_t, NCCLIDList>(), "__init__")
      .def("all_reduce", &NCCLWrapper::all_reduce)
      .def("all_gather", &NCCLWrapper::all_gather)
      .def("get_buffer", &NCCLWrapper::get_buffer);
}

auto load_nccl() -> void { nccl(); }

TVM_FFI_DLL_EXPORT_TYPED_FUNC(create_nccl_uid, &create_uid);
TVM_FFI_DLL_EXPORT_TYPED_FUNC(load_nccl, &load_nccl);

} // namespace

#endif
