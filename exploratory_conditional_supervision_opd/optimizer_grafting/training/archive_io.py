"""Lossless compressed chunks for full-precision FSDP snapshots."""

import ctypes
import hashlib
import struct
import numpy as np

lib = ctypes.CDLL("libzstd.so.1")
for name, args in [
    ("ZSTD_compressBound", [ctypes.c_size_t]),
    (
        "ZSTD_compress",
        [
            ctypes.c_void_p,
            ctypes.c_size_t,
            ctypes.c_void_p,
            ctypes.c_size_t,
            ctypes.c_int,
        ],
    ),
    (
        "ZSTD_decompress",
        [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p, ctypes.c_size_t],
    ),
    ("ZSTD_isError", [ctypes.c_size_t]),
]:
    fn = getattr(lib, name)
    fn.argtypes = args
    fn.restype = ctypes.c_size_t


def put(f, x):
    raw = x.view(np.uint8).reshape(-1, 4).T.copy().tobytes()
    cap = lib.ZSTD_compressBound(len(raw))
    out = ctypes.create_string_buffer(cap)
    n = lib.ZSTD_compress(out, cap, raw, len(raw), 2)
    assert not lib.ZSTD_isError(n)
    f.write(struct.pack("<II", len(raw), n))
    f.write(out.raw[:n])


def get(f):
    size, n = struct.unpack("<II", f.read(8))
    out = ctypes.create_string_buffer(size)
    assert lib.ZSTD_decompress(out, size, f.read(n), n) == size
    return (
        np.frombuffer(out.raw, np.uint8)
        .reshape(4, -1)
        .T.copy()
        .view(np.uint32)
        .reshape(-1)
    )
