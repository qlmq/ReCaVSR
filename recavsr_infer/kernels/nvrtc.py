# Added in this fork (2026-12-31). Licensed under the Apache License, Version 2.0,
# like the rest of ReCaVSR (see LICENSE). Adapted from the RelayVSR fork's
# refvsr_inference/kernels/nvrtc.py (Apache License 2.0).
"""CUDA C kernels, compiled for this GPU with NVRTC (which PyTorch installs) and started on
PyTorch's current stream through the CUDA driver. No compiler and no build step is needed."""

from __future__ import annotations

import ctypes
import glob
import hashlib
import os
import tempfile
from functools import lru_cache
from pathlib import Path

import torch


def _load(patterns):
    for pattern in patterns:
        for path in sorted(glob.glob(pattern), reverse=True):
            try:
                return ctypes.CDLL(path)
            except OSError:
                continue
    raise RuntimeError(f"Cannot load {patterns[0]}")


@lru_cache(maxsize=None)
def _nvrtc():
    lib = Path(torch.__file__).parent / "lib"
    nvidia = Path(torch.__file__).parents[1] / "nvidia" / f"cu{torch.version.cuda.split('.')[0]}"
    if os.name == "nt":
        return _load([str(nvidia / "bin/x86_64/nvrtc64_*.dll"), str(lib / "nvrtc64_*.dll")])
    return _load([str(nvidia / "lib/libnvrtc.so*"), str(lib / "libnvrtc*.so*")])


@lru_cache(maxsize=None)
def _driver():
    return ctypes.CDLL("nvcuda.dll" if os.name == "nt" else "libcuda.so.1")


def _check(code, what):
    if code:
        raise RuntimeError(f"CUDA driver error {code} in {what}")


def _cache_folder():
    """Where the compiled kernels stay: with Triton's."""
    folder = os.environ.get("TRITON_CACHE_DIR")
    return Path(folder) if folder else Path.home() / ".triton" / "cache"


def _compiled(source, options):
    """The machine code of a CUDA C source, from the cache on disk if it is there."""
    nvrtc = _nvrtc()
    version = (ctypes.c_int * 2)()
    nvrtc.nvrtcVersion(version, ctypes.byref(version, 4))
    key = hashlib.sha256("\0".join([source, *options, *map(str, version)]).encode())
    path = _cache_folder() / f"nvrtc-{key.hexdigest()[:32]}.cubin"
    try:
        return path.read_bytes()
    except OSError:
        pass
    program = ctypes.c_void_p()

    def check(code):
        if code:
            size = ctypes.c_size_t()
            nvrtc.nvrtcGetProgramLogSize(program, ctypes.byref(size))
            log = ctypes.create_string_buffer(size.value + 1)
            nvrtc.nvrtcGetProgramLog(program, log)
            raise RuntimeError(f"NVRTC error {code}: " + log.value.decode(errors="replace"))

    check(nvrtc.nvrtcCreateProgram(ctypes.byref(program), source.encode(), b"kernels.cu", 0, None,
                                   None))
    array = (ctypes.c_char_p * len(options))(*(option.encode() for option in options))
    check(nvrtc.nvrtcCompileProgram(program, len(options), array))
    size = ctypes.c_size_t()
    check(nvrtc.nvrtcGetCUBINSize(program, ctypes.byref(size)))
    binary = ctypes.create_string_buffer(size.value)
    check(nvrtc.nvrtcGetCUBIN(program, binary))
    nvrtc.nvrtcDestroyProgram(ctypes.byref(program))
    try:  # the cache only saves time: a run works without it
        path.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as file:
            file.write(binary.raw)
        os.replace(file.name, path)
    except OSError:
        pass
    return binary.raw


LATER = object()  # an argument of bind() that each launch gets


class Pointers:
    """An argument of bind() that each launch gets as a list of tensors: a struct of ``count``
    pointers, the last ones null."""

    def __init__(self, count):
        self.count = count


def stream():
    """PyTorch's current stream, for the launches of bind()."""
    return ctypes.c_void_p(torch.cuda.current_stream().cuda_stream)


class Kernels:
    """The kernels of CUDA C files next to this one, compiled together with ``macros``."""

    def __init__(self, files, **macros):
        torch.zeros(1, device="cuda")  # makes PyTorch's CUDA context current
        major, minor = torch.cuda.get_device_capability()
        folder = Path(__file__).parent
        source = "".join((folder / name).read_text(encoding="utf-8") for name in files)
        options = [f"-arch=sm_{major}{minor}", "-std=c++17", "-default-device"]
        options += [f"-D{name}={value}" for name, value in macros.items()]
        self.module, self.functions = ctypes.c_void_p(), {}
        _check(_driver().cuModuleLoadData(ctypes.byref(self.module), _compiled(source, options)),
               "a module")

    def bind(self, name, blocks, threads, arguments, shared=0):
        """A launch of the kernel ``name``, prepared once to be called often:
        launch(stream(), *the tensors for the arguments that are LATER). ``blocks`` (up to
        three dimensions) of ``threads``, ``shared`` bytes of dynamic shared memory. Tensors
        and None go as pointers, ints and floats as int and float."""
        driver = _driver()
        if name not in self.functions:
            function = ctypes.c_void_p()
            _check(driver.cuModuleGetFunction(ctypes.byref(function), self.module, name.encode()),
                   name)
            if shared:  # CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES
                _check(driver.cuFuncSetAttribute(function, 8, shared), name)
            self.functions[name] = function
        values, later = [], []
        for argument in arguments:
            if isinstance(argument, float):
                values.append(ctypes.c_float(argument))
            elif isinstance(argument, int):
                values.append(ctypes.c_int(argument))
            elif argument is LATER or isinstance(argument, Pointers):
                several = argument is not LATER
                values.append((ctypes.c_void_p * argument.count)() if several else ctypes.c_void_p(0))
                later.append(values[-1])
            else:
                values.append(ctypes.c_void_p(_address(argument)))
        pointers = (ctypes.c_void_p * len(values))(*map(ctypes.addressof, values))
        function, size = self.functions[name], (*blocks, 1, 1)[:3]
        start = driver.cuLaunchKernel

        def launch(stream, *tensors, _kept=(values, arguments)):  # they live as long as this
            for value, tensor in zip(later, tensors, strict=True):
                if isinstance(tensor, list):
                    value[:] = [_address(one) for one in tensor] + [0] * (len(value) - len(tensor))
                else:
                    value.value = _address(tensor)
            code = start(function, *size, threads, 1, 1, shared, stream, pointers, None)
            if code:
                _check(code, name)

        return launch


def _address(tensor):
    return 0 if tensor is None else tensor.data_ptr()
