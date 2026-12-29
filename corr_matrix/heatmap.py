"""CSV and dependency-free PNG heatmap exporter for correlation matrices."""

from __future__ import annotations

import os
import struct
import zlib
import numpy as np
import pandas as pd

# Minimal 5x7 bitmap font for uppercase letters, digits, '.', '-', ' '
_FONT_5X7: dict[str, list[str]] = {
    "0": ["01110", "10001", "10011", "10101", "11001", "10001", "01110"],
    "1": ["00100", "01100", "00100", "00100", "00100", "00100", "01110"],
    "2": ["01110", "10001", "00001", "00110", "01000", "10000", "11111"],
    "3": ["11110", "00001", "00001", "01110", "00001", "00001", "11110"],
    "4": ["00010", "00110", "01010", "10010", "11111", "00010", "00010"],
    "5": ["11111", "10000", "11110", "00001", "00001", "10001", "01110"],
    "6": ["01110", "10000", "11110", "10001", "10001", "10001", "01110"],
    "7": ["11111", "00001", "00010", "00100", "01000", "01000", "01000"],
    "8": ["01110", "10001", "10001", "01110", "10001", "10001", "01110"],
    "9": ["01110", "10001", "10001", "01111", "00001", "00001", "01110"],
    ".": ["00000", "00000", "00000", "00000", "00000", "01100", "01100"],
    "-": ["00000", "00000", "00000", "11111", "00000", "00000", "00000"],
    " ": ["00000", "00000", "00000", "00000", "00000", "00000", "00000"],
    "A": ["01110", "10001", "10001", "11111", "10001", "10001", "10001"],
    "B": ["11110", "10001", "10001", "11110", "10001", "10001", "11110"],
    "C": ["01110", "10001", "10000", "10000", "10000", "10001", "01110"],
    "D": ["11100", "10010", "10001", "10001", "10001", "10010", "11100"],
    "E": ["11111", "10000", "10000", "11110", "10000", "10000", "11111"],
    "F": ["11111", "10000", "10000", "11110", "10000", "10000", "10000"],
    "G": ["01110", "10001", "10000", "10111", "10001", "10001", "01110"],
    "H": ["10001", "10001", "10001", "11111", "10001", "10001", "10001"],
    "I": ["01110", "00100", "00100", "00100", "00100", "00100", "01110"],
    "J": ["00111", "00010", "00010", "00010", "10010", "10010", "01100"],
    "K": ["10001", "10010", "10100", "11000", "10100", "10010", "10001"],
    "L": ["10000", "10000", "10000", "10000", "10000", "10000", "11111"],
    "M": ["10001", "11011", "10101", "10101", "10001", "10001", "10001"],
    "N": ["10001", "11001", "10101", "10011", "10001", "10001", "10001"],
    "O": ["01110", "10001", "10001", "10001", "10001", "10001", "01110"],
    "P": ["11110", "10001", "10001", "11110", "10000", "10000", "10000"],
    "Q": ["01110", "10001", "10001", "10001", "10101", "10010", "01101"],
    "R": ["11110", "10001", "10001", "11110", "10100", "10010", "10001"],
    "S": ["01111", "10000", "10000", "01110", "00001", "00001", "11110"],
    "T": ["11111", "00100", "00100", "00100", "00100", "00100", "00100"],
    "U": ["10001", "10001", "10001", "10001", "10001", "10001", "01110"],
    "V": ["10001", "10001", "10001", "10001", "10001", "01010", "00100"],
    "W": ["10001", "10001", "10001", "10101", "10101", "11011", "10001"],
    "X": ["10001", "10001", "01010", "00100", "01010", "10001", "10001"],
    "Y": ["10001", "10001", "01010", "00100", "00100", "00100", "00100"],
    "Z": ["11111", "00001", "00010", "00100", "01000", "10000", "11111"],
}


def _corr_to_rgb(val: float) -> tuple[int, int, int]:
    """Diverging dark-slate colormap: -1 (crimson) -> 0 (slate) -> +1 (emerald)."""
    v = float(np.clip(val, -1.0, 1.0))
    if v >= 0.0:
        r = int(30 + (16 - 30) * v)
        g = int(41 + (185 - 41) * v)
        b = int(59 + (129 - 59) * v)
    else:
        t = -v
        r = int(30 + (225 - 30) * t)
        g = int(41 + (29 - 41) * t)
        b = int(59 + (72 - 59) * t)
    return (r, g, b)


def _draw_text(canvas: np.ndarray, text: str, x: int, y: int, color: tuple[int, int, int], scale: int = 2) -> None:
    h, w, _ = canvas.shape
    cx = x
    for ch in text.upper():
        glyph = _FONT_5X7.get(ch, _FONT_5X7[" "])
        for gy, row in enumerate(glyph):
            for gx, bit in enumerate(row):
                if bit == "1":
                    y0, y1 = y + gy * scale, y + (gy + 1) * scale
                    x0, x1 = cx + gx * scale, cx + (gx + 1) * scale
                    if 0 <= y0 and y1 <= h and 0 <= x0 and x1 <= w:
                        canvas[y0:y1, x0:x1] = color
        cx += 6 * scale


def _write_png(path: str, rgb: np.ndarray) -> None:
    h, w, _ = rgb.shape
    raw = b"".join(b"\x00" + rgb[y].tobytes() for y in range(h))

    def chunk(tag: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)

    ihdr = struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0)
    png = b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr) + chunk(b"IDAT", zlib.compress(raw, 9)) + chunk(b"IEND", b"")
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "wb") as f:
        f.write(png)


def save_correlation_csv(corr: pd.DataFrame, path: str) -> str:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    corr.round(4).to_csv(path)
    return path


def save_heatmap_png(corr: pd.DataFrame, path: str, cell_px: int = 84) -> str:
    """Render a crisp dark-themed PNG correlation heatmap with zero external plotting deps."""
    n = len(corr)
    left_pad = 120
    top_pad = 72
    pad = 24
    width = left_pad + n * cell_px + pad
    height = top_pad + n * cell_px + pad
    canvas = np.full((height, width, 3), (15, 23, 42), dtype=np.uint8)

    _draw_text(canvas, "CRYPTO CORRELATION MATRIX", pad, 20, (241, 245, 249), scale=2)
    labels = [c.replace("USDT", "")[:6] for c in corr.columns]

    for j, lbl in enumerate(labels):
        tx = left_pad + j * cell_px + 12
        _draw_text(canvas, lbl, tx, top_pad - 22, (203, 213, 225), scale=2)

    for i, lbl in enumerate(labels):
        ty = top_pad + i * cell_px + cell_px // 2 - 7
        _draw_text(canvas, lbl, pad, ty, (203, 213, 225), scale=2)
        for j in range(n):
            val = float(corr.iloc[i, j])
            x0 = left_pad + j * cell_px + 2
            y0 = top_pad + i * cell_px + 2
            x1 = left_pad + (j + 1) * cell_px - 2
            y1 = top_pad + (i + 1) * cell_px - 2
            canvas[y0:y1, x0:x1] = _corr_to_rgb(val)
            txt = f"{val:.2f}"
            _draw_text(canvas, txt, x0 + 16, y0 + cell_px // 2 - 9, (248, 250, 252), scale=2)

    _write_png(path, canvas)
    return path
