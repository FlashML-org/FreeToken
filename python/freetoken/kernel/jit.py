"""Compile device-only kernels at runtime and load them through the prebuilt host module."""

from __future__ import annotations

import functools
import hashlib
import importlib.util
import json
import os
import pathlib
import shutil
import struct
import subprocess
import tempfile
from typing import TYPE_CHECKING, List, Tuple

from .utils import KERNEL_PATH, _is_rocm, _rocm_arch_list, _rocm_homes

if TYPE_CHECKING:
    from tvm_ffi import Module

JIT_PATH = KERNEL_PATH / "jit"
INCLUDE_PATH = KERNEL_PATH / "include"
CACHE_DIR_ENV = "FREETOKEN_JIT_CACHE_DIR"
COMPILER_ENV = "FREETOKEN_JIT_COMPILER"

# NVRTC has no C++ standard library; map the headers device code uses onto libcu++.
_STD_SHIM = "#pragma once\n#include <cuda/std/{0}>\nnamespace std {{ using namespace cuda::std; }}\n"
_NVRTC_HEADERS = {h: _STD_SHIM.format(h) for h in ("bit", "concepts", "cstddef", "cstdint", "limits", "type_traits", "utility")}
# glibc's <cstdint> also declares the fixed-width types at global scope
_NVRTC_HEADERS["cstdint"] += "".join(
    f"using cuda::std::{t}int{n}_t;\n" for t in ("", "u") for n in (8, 16, 32, 64)
)


@functools.cache
def host() -> Module:
    """The prebuilt host module with the checks and launches of the JIT kernels."""
    import tvm_ffi

    return tvm_ffi.load_module(importlib.util.find_spec("freetoken.kernel._host").origin)


def load(path: str, names: List[str]) -> List[int]:
    """Kernel handles of the template instances ``names`` defined in ``csrc/jit/<path>``; compiled on first use, then read from the disk cache.

    Every kernel in a JIT source must be a template: hipcc and nvcc build one binary per explicit instantiation.
    """
    source = (JIT_PATH / path).read_text(encoding="utf-8")
    compiler = _hipcc if _is_rocm() else {"nvrtc": _nvrtc, "nvcc": _nvcc}[os.getenv(COMPILER_ENV, "nvrtc")]
    return [handle for image, symbols in _cached(compiler, path, source, names) for handle in host().load_kernels(image, symbols)]


def _cache_dir() -> pathlib.Path:
    path = os.getenv(CACHE_DIR_ENV)
    return pathlib.Path(path) if path else pathlib.Path.home() / ".cache" / "freetoken" / "jit"


@functools.cache
def _headers_digest() -> str:
    """One hash over every header a JIT kernel may include, so any header edit invalidates the cache."""
    digest = hashlib.sha256()
    for header in sorted(p for p in INCLUDE_PATH.rglob("*") if p.is_file()):
        digest.update(str(header.relative_to(KERNEL_PATH)).encode())
        digest.update(header.read_bytes())
    return digest.hexdigest()


def _cached(compiler, path: str, source: str, names: List[str]) -> List[Tuple[bytes, List[str]]]:
    """(image, kernel symbols) groups that together hold ``names``, in order."""
    target, compile_fn = compiler()
    key = hashlib.sha256(json.dumps([target, path, source, names, _headers_digest()]).encode()).hexdigest()
    entry = _cache_dir() / key
    # entries are immutable once renamed into place, so a hit needs no lock and works on a read-only cache
    if not entry.exists():
        from filelock import FileLock

        entry.parent.mkdir(parents=True, exist_ok=True)
        with FileLock(f"{entry}.lock"):
            if not entry.exists():
                groups = compile_fn(path, source, names)
                tmp = pathlib.Path(tempfile.mkdtemp(dir=entry.parent))
                # mkdtemp makes the directory owner-only; a cache warmed by one user must stay readable by others
                tmp.chmod(0o755)
                for i, (image, _) in enumerate(groups):
                    (tmp / f"{i}.bin").write_bytes(image)
                (tmp / "symbols.json").write_text(json.dumps([symbols for _, symbols in groups]), encoding="utf-8")
                os.replace(tmp, entry)
    symbols = json.loads((entry / "symbols.json").read_text(encoding="utf-8"))
    return [((entry / f"{i}.bin").read_bytes(), group) for i, group in enumerate(symbols)]


@functools.cache
def _nvrtc():
    """(cache target, compile function) for the current CUDA device."""
    import torch
    from cuda.bindings import nvrtc
    from cuda.pathfinder import find_nvidia_header_directory

    major, minor = torch.cuda.get_device_capability()
    cc = major * 10 + minor
    _, supported = nvrtc.nvrtcGetSupportedArchs()
    # a GPU newer than this NVRTC gets PTX of the newest arch it knows, which the driver compiles at load
    arch = f"sm_{cc}" if cc in supported else f"compute_{max(a for a in supported if a <= cc)}"
    _, nvrtc_major, nvrtc_minor = nvrtc.nvrtcVersion()
    cudart, cccl = find_nvidia_header_directory("cudart"), find_nvidia_header_directory("cccl")
    flags = [f"--gpu-architecture={arch}", "-std=c++20", "-default-device"]
    options = [*flags, f"-I{INCLUDE_PATH}", f"-I{cudart}", f"-I{cccl}"]
    # key on the toolkit header versions, not their paths, so venvs share entries and an upgrade misses
    toolkit = hashlib.sha256(
        pathlib.Path(cudart, "cuda_runtime_api.h").read_bytes() + pathlib.Path(cccl, "cuda/std/__cccl/version.h").read_bytes()
    ).hexdigest()

    def check(result):
        err, *values = result
        if err != nvrtc.nvrtcResult.NVRTC_SUCCESS:
            raise RuntimeError(f"NVRTC error {err}")
        return values[0] if len(values) == 1 else values

    def compile_fn(path: str, source: str, names: List[str]) -> List[Tuple[bytes, List[str]]]:
        program = check(nvrtc.nvrtcCreateProgram(
            # relative: nvrtcGetLoweredName fails when the program name holds non-UTF-8 bytes
            source.encode(), path.encode(), len(_NVRTC_HEADERS),
            [v.encode() for v in _NVRTC_HEADERS.values()], [k.encode() for k in _NVRTC_HEADERS],
        ))
        try:
            for name in names:
                check(nvrtc.nvrtcAddNameExpression(program, name.encode()))
            (err,) = nvrtc.nvrtcCompileProgram(program, len(options), [o.encode() for o in options])
            if err != nvrtc.nvrtcResult.NVRTC_SUCCESS:
                log = bytearray(check(nvrtc.nvrtcGetProgramLogSize(program)))
                check(nvrtc.nvrtcGetProgramLog(program, log))
                raise RuntimeError(f"NVRTC failed to compile {path}:\n{log.decode(errors='replace')}")
            if arch.startswith("sm_"):
                image = bytearray(check(nvrtc.nvrtcGetCUBINSize(program)))
                check(nvrtc.nvrtcGetCUBIN(program, image))
            else:
                image = bytearray(check(nvrtc.nvrtcGetPTXSize(program)))
                check(nvrtc.nvrtcGetPTX(program, image))
            symbols = [check(nvrtc.nvrtcGetLoweredName(program, name.encode())).decode() for name in names]
        finally:
            nvrtc.nvrtcDestroyProgram(program)
        return [(bytes(image), symbols)]

    return ["nvrtc", nvrtc_major, nvrtc_minor, toolkit, _NVRTC_HEADERS, *flags], compile_fn


@functools.cache
def _nvcc():
    """(cache target, compile function) for the current CUDA device with the CUDA toolkit's nvcc; opt in with FREETOKEN_JIT_COMPILER=nvcc."""
    import torch
    from torch.utils.cpp_extension import CUDA_HOME

    nvcc = shutil.which("nvcc") or str(pathlib.Path(CUDA_HOME or "/usr/local/cuda") / "bin" / "nvcc")
    version = subprocess.run([nvcc, "--version"], capture_output=True, text=True, check=True).stdout
    major, minor = torch.cuda.get_device_capability()
    flags = ["-cubin", f"-arch=sm_{major}{minor}", "-O3", "-std=c++20", "--expt-relaxed-constexpr"]
    return ["nvcc", version, *flags], _per_instance(nvcc, [*flags, f"-I{INCLUDE_PATH}"], ".cu")


@functools.cache
def _hipcc():
    """(cache target, compile function) for the current ROCm device with hipcc."""
    # ROCm home before PATH, like the host build: a pip ROCm SDK's hipcc on PATH may miss the device libraries
    hipcc = next(
        (str(p) for p in (home / "bin" / "hipcc" for home in _rocm_homes()) if p.exists()), None
    ) or shutil.which("hipcc") or "hipcc"
    version = subprocess.run([hipcc, "--version"], capture_output=True, text=True, check=True).stdout
    # device.cuh needs this macro to include the HIP runtime; hipcc may not predefine it.
    flags = ["--genco", "--no-gpu-bundle-output", f"--offload-arch={_rocm_arch_list()[0]}", "-O3", "-std=c++20", "-D__HIP_PLATFORM_AMD__=1"]
    return ["hipcc", version, *flags], _per_instance(hipcc, [*flags, f"-I{INCLUDE_PATH}"], ".hip")


def _per_instance(compiler: str, options: List[str], suffix: str):
    """Compile function that builds one binary per template instance and reads its kernel symbol from the ELF."""

    def compile_fn(path: str, source: str, names: List[str]) -> List[Tuple[bytes, List[str]]]:
        groups = []
        with tempfile.TemporaryDirectory() as tmp:
            for i, name in enumerate(names):
                src, out = pathlib.Path(tmp) / f"{i}{suffix}", pathlib.Path(tmp) / f"{i}.bin"
                src.write_text(f'#include "{JIT_PATH / path}"\ntemplate __global__ decltype({name}) {name};\n', encoding="utf-8")
                result = subprocess.run([compiler, *options, str(src), "-o", str(out)], capture_output=True, text=True)
                if result.returncode != 0:
                    raise RuntimeError(
                        f"{compiler} failed to compile {name} from {path}:\nstdout:\n{result.stdout}\nstderr:\n{result.stderr}"
                    )
                image = out.read_bytes()
                groups.append((image, [_elf_kernel(image)]))
        return groups

    return compile_fn


def _elf_kernel(image: bytes) -> str:
    """The one kernel defined in a single-instance ELF64 image: a cubin or an AMDGPU code object."""
    (machine,) = struct.unpack_from("<H", image, 0x12)
    (shoff,) = struct.unpack_from("<Q", image, 0x28)
    shentsize, shnum = struct.unpack_from("<HH", image, 0x3A)
    sections = [struct.unpack_from("<IIQQQQIIQQ", image, shoff + i * shentsize) for i in range(shnum)]
    symbols = []
    for _, sh_type, _, _, offset, size, link, _, _, entsize in sections:
        if sh_type != 2:  # SHT_SYMTAB
            continue
        strtab = sections[link][4]
        for j in range(size // entsize):
            st_name, st_info, st_other, st_shndx, _, _ = struct.unpack_from("<IBBHQQ", image, offset + j * entsize)
            start = strtab + st_name
            symbols.append((image[start:image.index(b"\0", start)].decode(), st_info, st_other, st_shndx))
    names = {name for name, *_ in symbols}
    # global or weak defined functions; nvcc also emits non-kernel helpers, so keep CUDA entries (STO_CUDA_ENTRY)
    # and AMDGPU kernels (those with a kernel descriptor "<name>.kd")
    kernels = [
        name for name, info, other, shndx in symbols
        if info in (0x12, 0x22) and shndx != 0 and (other & 0x10 if machine == 190 else f"{name}.kd" in names)
    ]
    if len(kernels) != 1:
        raise RuntimeError(f"expected one kernel in the code object, found {kernels}")
    return kernels[0]
