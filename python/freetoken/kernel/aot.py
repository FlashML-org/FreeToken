from __future__ import annotations

import concurrent.futures
import contextlib
import os
import pathlib
import shutil
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from typing import Callable

from .utils import (
    DISABLE_JIT_ENV,
    DISABLE_KERNEL_CACHE_ENV,
    _make_name,
    load_aot,
)

BuildFn = Callable[[pathlib.Path], object]


@dataclass(frozen=True)
class KernelSpec:
    name: str
    build: BuildFn


def _radix_spec() -> KernelSpec:
    def build(build_directory: pathlib.Path) -> object:
        return load_aot("radix", cpp_files=["radix.cpp"], build_directory=str(build_directory))

    return KernelSpec(name=_make_name("radix"), build=build)


def _ggml_spec() -> KernelSpec:
    def build(build_directory: pathlib.Path) -> object:
        from .ggml import load_module

        return load_module(str(build_directory))

    return KernelSpec(name=_make_name("ggml"), build=build)


def default_kernel_specs() -> tuple[KernelSpec, ...]:
    specs: list[KernelSpec] = []
    specs.append(_radix_spec())
    specs.append(_ggml_spec())

    names = [spec.name for spec in specs]
    duplicates = {name for name in names if names.count(name) > 1}
    if duplicates:
        raise RuntimeError(f"Duplicate kernel cache specs: {sorted(duplicates)}")
    return tuple(specs)


@contextlib.contextmanager
def _force_source_build() -> Iterator[None]:
    old_disable_cache = os.environ.get(DISABLE_KERNEL_CACHE_ENV)
    old_disable_jit = os.environ.get(DISABLE_JIT_ENV)
    os.environ[DISABLE_KERNEL_CACHE_ENV] = "1"
    os.environ.pop(DISABLE_JIT_ENV, None)
    try:
        yield
    finally:
        if old_disable_cache is None:
            os.environ.pop(DISABLE_KERNEL_CACHE_ENV, None)
        else:
            os.environ[DISABLE_KERNEL_CACHE_ENV] = old_disable_cache
        if old_disable_jit is None:
            os.environ.pop(DISABLE_JIT_ENV, None)
        else:
            os.environ[DISABLE_JIT_ENV] = old_disable_jit


def _resolve_specs(specs: Iterable[KernelSpec | str] | None) -> tuple[KernelSpec, ...]:
    default_specs = default_kernel_specs()
    if specs is None:
        return default_specs

    by_name = {spec.name: spec for spec in default_specs}
    resolved: list[KernelSpec] = []
    for spec in specs:
        if isinstance(spec, KernelSpec):
            resolved.append(spec)
            continue
        try:
            resolved.append(by_name[spec])
        except KeyError as exc:
            raise KeyError(f"Unknown default kernel spec {spec!r}") from exc
    return tuple(resolved)


def _built_shared_object(build_dir: pathlib.Path, name: str) -> pathlib.Path:
    candidates = [
        path
        for path in build_dir.rglob(f"{name}.so")
        if path.parent.name == name or path.parent.name.startswith(f"{name}_")
    ]
    if not candidates:
        raise RuntimeError(f"Compiled kernel {name!r} was not found under {build_dir}")
    return max(candidates, key=lambda path: path.stat().st_mtime_ns)


def _copy_kernel(build_dir: pathlib.Path, out_dir: pathlib.Path, name: str) -> pathlib.Path:
    src = _built_shared_object(build_dir, name)
    dst_dir = out_dir / name
    if dst_dir.exists():
        shutil.rmtree(dst_dir)
    dst_dir.mkdir(parents=True, exist_ok=True)
    dst = dst_dir / f"{name}.so"
    shutil.copy2(src, dst)
    return dst


KERNEL_CACHE_JOBS_ENV = "FREETOKEN_KERNEL_CACHE_JOBS"


def _default_jobs(num_specs: int) -> int:
    raw = os.getenv(KERNEL_CACHE_JOBS_ENV, "").strip()
    if raw:
        return max(1, int(raw))
    return max(1, min(num_specs, os.cpu_count() or 1))


def compile_and_package_kernels(
    *,
    out_dir: str | os.PathLike[str],
    build_dir: str | os.PathLike[str],
    specs: Iterable[KernelSpec | str] | None = None,
    clean: bool = True,
    verbose: bool = False,
    jobs: int | None = None,
) -> list[pathlib.Path]:
    out_path = pathlib.Path(out_dir)
    build_path = pathlib.Path(build_dir)
    selected_specs = _resolve_specs(specs)
    if jobs is None:
        jobs = _default_jobs(len(selected_specs))

    if clean and out_path.exists():
        shutil.rmtree(out_path)
    out_path.mkdir(parents=True, exist_ok=True)
    build_path.mkdir(parents=True, exist_ok=True)

    def _build_one(spec: KernelSpec) -> pathlib.Path:
        spec_build_dir = build_path / spec.name
        if clean and spec_build_dir.exists():
            shutil.rmtree(spec_build_dir)
        spec_build_dir.mkdir(parents=True, exist_ok=True)
        if verbose:
            print(f"Building {spec.name}", flush=True)
        spec.build(spec_build_dir)
        return _copy_kernel(spec_build_dir, out_path, spec.name)

    # Specs are independent (each compiles in its own build directory), so they can
    # build concurrently; the compilers run as subprocesses, so threads suffice.
    with _force_source_build():
        if jobs <= 1:
            copied = [_build_one(spec) for spec in selected_specs]
        else:
            with concurrent.futures.ThreadPoolExecutor(max_workers=jobs) as pool:
                copied = list(pool.map(_build_one, selected_specs))

    if not copied:
        raise RuntimeError("No kernels were packaged")
    return copied


__all__ = [
    "KernelSpec",
    "compile_and_package_kernels",
    "default_kernel_specs",
]
