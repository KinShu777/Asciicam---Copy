"""
Dither mode: ordered (Bayer) dithering rather than Floyd-Steinberg
error diffusion. Error diffusion is inherently sequential - each
output pixel's error correction depends on already-processed
neighbors - which makes it a poor fit for a real-time video pipeline
that needs every frame fully vectorized. Bayer dithering achieves a
similar goal (simulate more shades than the palette actually has) with
a single tiled-matrix comparison, at zero extra per-frame cost.
"""

from __future__ import annotations

import numpy as np

from core.config import DITHER_CHARSETS
from core.renderers.base_renderer import BaseRenderer, FrameBundle, RenderResult

_BAYER_2X2 = np.array([[0, 2], [3, 1]], dtype=np.float32) / 4.0
_BAYER_4X4 = np.array(
    [[0, 8, 2, 10], [12, 4, 14, 6], [3, 11, 1, 9], [15, 7, 13, 5]], dtype=np.float32
) / 16.0
_BAYER_8X8 = np.array(
    [
        [0, 32, 8, 40, 2, 34, 10, 42],
        [48, 16, 56, 24, 50, 18, 58, 26],
        [12, 44, 4, 36, 14, 46, 6, 38],
        [60, 28, 52, 20, 62, 30, 54, 22],
        [3, 35, 11, 43, 1, 33, 9, 41],
        [51, 19, 59, 27, 49, 17, 57, 25],
        [15, 47, 7, 39, 13, 45, 5, 37],
        [63, 31, 55, 23, 61, 29, 53, 21],
    ],
    dtype=np.float32,
) / 64.0

_MATRICES = {"2x2": _BAYER_2X2, "4x4": _BAYER_4X4, "8x8": _BAYER_8X8}


def _tiled_threshold(matrix: np.ndarray, rows: int, cols: int) -> np.ndarray:
    reps_r = rows // matrix.shape[0] + 1
    reps_c = cols // matrix.shape[1] + 1
    tiled = np.tile(matrix, (reps_r, reps_c))
    return tiled[:rows, :cols]


class DitherRenderer(BaseRenderer):
    subpixel_rows = 1
    subpixel_cols = 1

    def render(self, frame: FrameBundle, cols: int, rows: int, settings) -> RenderResult:
        gray = frame.gray.astype(np.float32) / 255.0
        matrix = _MATRICES.get(settings.dither_pattern, _BAYER_4X4)
        threshold = _tiled_threshold(matrix, rows, cols)

        ramp = np.array(list(DITHER_CHARSETS.get(settings.dither_charset, " ░▒█")))
        levels = len(ramp)

        # Ordered dithering: scale brightness by (levels - 1), compare
        # the fractional remainder against the tiled Bayer threshold to
        # decide whether this cell rounds up or down - the standard
        # ordered-dither formulation, generalized from binary (levels=2)
        # to an arbitrary small palette.
        scaled = gray * (levels - 1)
        base_level = np.floor(scaled)
        frac = scaled - base_level
        level = base_level + (frac > threshold)
        level = np.clip(level, 0, levels - 1).astype(np.intp)

        chars = ramp[level]
        return RenderResult(chars=chars, color_rgb=frame.color_rgb)