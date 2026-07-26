"""
Braille art mode. Unicode Braille characters (U+2800-U+28FF) encode an
independent on/off state for each of 8 dot positions arranged in a
2-column x 4-row grid:

    dot 1  dot 4
    dot 2  dot 5
    dot 3  dot 6
    dot 7  dot 8

Each dot maps to one bit of the character's offset from U+2800, at a
FIXED bit position (this is the actual Unicode Braille Pattern
encoding, not an arbitrary choice):

    bit 0 (0x01) -> dot 1   bit 3 (0x08) -> dot 4
    bit 1 (0x02) -> dot 2   bit 4 (0x10) -> dot 5
    bit 2 (0x04) -> dot 3   bit 5 (0x20) -> dot 6
    bit 6 (0x40) -> dot 7   bit 7 (0x80) -> dot 8

Because each character represents a 2x4 pixel block instead of 1x1,
this mode requests a source grid 4 rows and 2 cols finer than the
character grid (subpixel_rows=4, subpixel_cols=2) - see
core/pipeline.py, which resizes the camera frame to that finer
resolution before handing it to this renderer.
"""

from __future__ import annotations

import numpy as np

from core.renderers.base_renderer import BaseRenderer, FrameBundle, RenderResult

BRAILLE_BASE = 0x2800

# (row_within_cell, col_within_cell, bit) per the Unicode Braille
# Pattern dot-to-bit mapping described above.
_DOT_BITS = [
    (0, 0, 0x01), (1, 0, 0x02), (2, 0, 0x04),
    (0, 1, 0x08), (1, 1, 0x10), (2, 1, 0x20),
    (3, 0, 0x40), (3, 1, 0x80),
]


class BrailleRenderer(BaseRenderer):
    subpixel_rows = 4
    subpixel_cols = 2

    def render(self, frame: FrameBundle, cols: int, rows: int, settings) -> RenderResult:
        gray = frame.gray  # shape (rows*4, cols*2)
        threshold = settings.braille_threshold
        lit = gray > threshold
        if settings.braille_invert:
            lit = ~lit

        # Fold the (rows*4, cols*2) boolean grid into (rows, cols) 8-bit
        # codes by OR-ing in each dot's bit at its (dr, dc) offset -
        # eight vectorized slice+shift operations, no per-cell Python
        # loop over rows*cols cells.
        codes = np.zeros((rows, cols), dtype=np.uint8)
        for dr, dc, bit in _DOT_BITS:
            sub = lit[dr::4, dc::2][:rows, :cols]
            codes |= np.where(sub, bit, 0).astype(np.uint8)

        chars = np.vectorize(lambda c: chr(BRAILLE_BASE + int(c)))(codes)

        color_rgb = None
        if frame.color_rgb is not None:
            # Average each character's 2x4 source block down to one
            # color per character, same technique as the fine-to-coarse
            # fold above but averaging instead of OR-ing.
            color_rgb = _downsample_color(frame.color_rgb, rows, cols, 4, 2)

        return RenderResult(chars=chars, color_rgb=color_rgb)


def _downsample_color(
    color_rgb: np.ndarray, rows: int, cols: int, block_rows: int, block_cols: int
) -> np.ndarray:
    """Average a (rows*block_rows, cols*block_cols, 3) array down to
    (rows, cols, 3) by reshaping into blocks and taking the mean -
    fully vectorized, no Python-level loop over cells."""
    h, w = rows * block_rows, cols * block_cols
    cropped = color_rgb[:h, :w]
    reshaped = cropped.reshape(rows, block_rows, cols, block_cols, 3)
    return reshaped.mean(axis=(1, 3)).astype(np.uint8)