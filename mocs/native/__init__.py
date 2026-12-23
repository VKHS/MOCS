"""Loader of the compiled kernel, built on first use with the system C++ compiler.

The kernel is optional: without a compiler the package runs on its Python reference, which returns the same results.
Set ``MOCS_NATIVE=0`` to force the reference.
"""

from __future__ import annotations

import ctypes
import hashlib
import os
import shutil
import subprocess
import tempfile
import threading
import warnings
from pathlib import Path

import numpy as np

SOURCE = Path(__file__).with_name("kernel.cpp")
FLAGS = ("-O3", "-std=c++17", "-shared", "-fPIC")
VERDICTS = {0: "search", 1: "one_object", 2: "one_run", 3: "nested", 4: "forced"}

_lock = threading.Lock()
_library: ctypes.CDLL | None = None
_tried = False


def _cache_dirs() -> list[Path]:
    home = os.environ.get("MOCS_CACHE") or os.path.join(os.path.expanduser("~"), ".cache", "mocs")
    return [Path(home), Path(tempfile.gettempdir()) / f"mocs-{os.getuid() if hasattr(os, 'getuid') else 'user'}"]


def build() -> Path:
    """Compile the kernel into the user cache, once per source version, and return the library path."""
    digest = hashlib.sha256(SOURCE.read_bytes() + " ".join(FLAGS).encode()).hexdigest()[:16]
    name = f"kernel-{digest}.so"
    compiler = os.environ.get("CXX") or shutil.which("c++") or shutil.which("g++") or shutil.which("clang++")
    for folder in _cache_dirs():
        target = folder / name
        if target.exists():
            return target
        if compiler is None:
            continue
        try:
            folder.mkdir(parents=True, exist_ok=True)
            scratch = folder / f"{name}.{os.getpid()}"
            subprocess.run([compiler, *FLAGS, str(SOURCE), "-o", str(scratch)], check=True, capture_output=True, text=True)
            os.replace(scratch, target)
            return target
        except OSError:
            continue
        except subprocess.CalledProcessError as error:
            raise RuntimeError(f"building the kernel failed:\n{error.stderr}") from error
    raise RuntimeError("no C++ compiler found")


def library() -> ctypes.CDLL | None:
    """The loaded kernel, or None when it is disabled or cannot be built."""
    global _library, _tried
    if _tried:
        return _library
    with _lock:
        if _tried:
            return _library
        if os.environ.get("MOCS_NATIVE", "1") != "0":
            try:
                handle = ctypes.CDLL(str(build()))
                pointer = np.ctypeslib.ndpointer
                handle.mocs_label.restype = ctypes.c_int32
                handle.mocs_label.argtypes = [
                    ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
                    pointer(np.int64), pointer(np.int32), pointer(np.uint8), pointer(np.int32), ctypes.c_int32,
                    pointer(np.int32), pointer(np.int32), pointer(np.uint8), pointer(np.int32), pointer(np.int32),
                    pointer(np.int32),
                ]  # fmt: skip
                handle.mocs_presolve.restype = None
                handle.mocs_presolve.argtypes = [
                    ctypes.c_int32, ctypes.c_int32, pointer(np.uint8), pointer(np.int32), pointer(np.uint8),
                ]  # fmt: skip
                handle.mocs_hits.restype = None
                handle.mocs_hits.argtypes = [
                    ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
                    pointer(np.int64), pointer(np.int32), pointer(np.uint8), pointer(np.float64), pointer(np.int32),
                    ctypes.c_int32, ctypes.c_int32, pointer(np.uint8),
                ]  # fmt: skip
                handle.mocs_shareable.restype = None
                handle.mocs_shareable.argtypes = [
                    ctypes.c_int64, pointer(np.float64), pointer(np.float64), pointer(np.float64), ctypes.c_int64,
                    pointer(np.int32), pointer(np.float64), pointer(np.int64),
                ]  # fmt: skip
                _library = handle
            except (RuntimeError, OSError) as error:
                warnings.warn(f"running on the Python reference: {error}", RuntimeWarning, stacklevel=2)
        _tried = True
    return _library


def available() -> bool:
    return library() is not None
