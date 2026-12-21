"""Minimal PNG encode / decode without dependencies: 8-bit RGB, 8- or 16-bit grey, all five row filters on read.
Enough for the native renderer's frames, depth and segmentation maps, and for checking a generated frame's pixels."""

from __future__ import annotations

import struct
import zlib


def _chunk(kind: bytes, data: bytes) -> bytes:
    return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data) & 0xFFFFFFFF)


def encode(w: int, h: int, pixels, channels: int = 3, depth: int = 8) -> bytes:
    """``pixels``: a flat sequence of w*h*channels ints (row-major). channels 3 = RGB, 1 = grey; depth 8 or 16."""
    ctype = {3: 2, 1: 0}[channels]
    raw = bytearray()
    row = w * channels
    for y in range(h):
        raw.append(0)
        vals = pixels[y * row : (y + 1) * row]
        raw += bytes(vals) if depth == 8 else b"".join(struct.pack(">H", v) for v in vals)
    ihdr = struct.pack(">IIBBBBB", w, h, depth, ctype, 0, 0, 0)
    return b"\x89PNG\r\n\x1a\n" + _chunk(b"IHDR", ihdr) + _chunk(b"IDAT", zlib.compress(bytes(raw), 6)) + _chunk(b"IEND", b"")


def decode(png: bytes) -> tuple[int, int, list[tuple[int, int, int]]]:
    """(width, height, RGB pixels) of an 8-bit RGB / RGBA / grey PNG (non-interlaced)."""
    assert png[:8] == b"\x89PNG\r\n\x1a\n", "not a PNG"
    i, idat, w, h, ctype = 8, bytearray(), 0, 0, 2
    while i < len(png):
        n = struct.unpack(">I", png[i : i + 4])[0]
        kind, data = png[i + 4 : i + 8], png[i + 8 : i + 8 + n]
        if kind == b"IHDR":
            w, h, bit, ctype, _, _, inter = struct.unpack(">IIBBBBB", data)
            if bit != 8 or inter:
                raise ValueError("only 8-bit non-interlaced PNGs")
        elif kind == b"IDAT":
            idat += data
        i += 12 + n
    ch = {2: 3, 6: 4, 0: 1, 4: 2}[ctype]
    raw = zlib.decompress(bytes(idat))
    stride = w * ch
    out, prev = [], bytearray(stride)
    pos = 0
    for _ in range(h):
        f, line = raw[pos], bytearray(raw[pos + 1 : pos + 1 + stride])
        pos += 1 + stride
        for x in range(stride):
            a = line[x - ch] if x >= ch else 0
            b = prev[x]
            c = prev[x - ch] if x >= ch else 0
            if f == 1:
                line[x] = (line[x] + a) & 255
            elif f == 2:
                line[x] = (line[x] + b) & 255
            elif f == 3:
                line[x] = (line[x] + (a + b) // 2) & 255
            elif f == 4:
                p = a + b - c
                pa, pb, pc = abs(p - a), abs(p - b), abs(p - c)
                line[x] = (line[x] + (a if pa <= pb and pa <= pc else b if pb <= pc else c)) & 255
        for x in range(0, stride, ch):
            out.append((line[x],) * 3 if ch <= 2 else (line[x], line[x + 1], line[x + 2]))
        prev = line
    return w, h, out
