"""Minimal PNG encoder (grey or RGB, 8-bit), standard library only.

The console pulls frames as PNG. Encoding happens only when a browser asks,
at the browser's pace, so an unwatched device spends nothing on it.
Compression level 1 keeps the CPU cost to a fraction of a millisecond for
work-grid layers and a few milliseconds for a VGA frame.
"""
from __future__ import annotations

import struct
import zlib

import numpy as np


def _chunk(kind: bytes, data: bytes) -> bytes:
    return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data) & 0xFFFFFFFF)


def encode_png(img: np.ndarray, level: int = 1) -> bytes:
    a = np.ascontiguousarray(img)
    if a.dtype != np.uint8:
        raise ValueError("encode_png expects uint8 pixels")
    if a.ndim == 2:
        color = 0
    elif a.ndim == 3 and a.shape[2] == 3:
        color = 2
    else:
        raise ValueError("encode_png expects an H×W or H×W×3 array")
    h, w = a.shape[:2]
    rows = a.reshape(h, -1)
    raw = np.empty((h, rows.shape[1] + 1), np.uint8)
    raw[:, 0] = 0                       # filter type "None" per scanline
    raw[:, 1:] = rows
    header = struct.pack(">IIBBBBB", w, h, 8, color, 0, 0, 0)
    return (b"\x89PNG\r\n\x1a\n" + _chunk(b"IHDR", header)
            + _chunk(b"IDAT", zlib.compress(raw.tobytes(), level)) + _chunk(b"IEND", b""))
