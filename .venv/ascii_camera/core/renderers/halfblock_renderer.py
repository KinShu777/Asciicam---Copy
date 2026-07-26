"""
Half-block mode. Each character cell represents TWO vertically-stacked
source pixels using U+2580 UPPER HALF BLOCK (▀), U+2584 LOWER HALF
BLOCK (▄), or U+2588 FULL BLOCK (█) - the classic terminal trick for
doubling vertical resolution.

In color mode this goes further: ▀ is drawn with the TOP pixel's color
as the glyph's foreground and the BOTTOM pixel's color as the cell's
background fill, so a single character conveys two independent colors
at once. That needs a background color grid in addition to the usual
foreground one - see RenderResult.bg_color_rgb and
ui/ascii_display.py's compositing, which draws that as a base layer
before the glyph.
"""

from __future__ import annotations

import numpy as np

from core.renderers.base_renderer import BaseRenderer, FrameBundle, RenderResult

UPPER_HALF = "\u2580"
LOWER_HALF = "\u2584"
FULL_BLOCK = "\u2588"
EMPTY = " "


class HalfBlockRenderer(BaseRenderer):
    subpixel_rows = 2
    subpixel_cols = 1

    def render(self, frame: FrameBundle, cols: int, rows: int, settings) -> RenderResult:
        gray = frame.gray  # shape (rows*2, cols)
        top_gray = gray[0::2, :][:rows, :cols]
        bottom_gray = gray[1::2, :][:rows, :cols]

        if frame.color_rgb is not None:
            color = frame.color_rgb  # shape (rows*2, cols, 3)
            top_color = color[0::2, :, :][:rows, :cols]
            bottom_color = color[1::2, :, :][:rows, :cols]
            # ▀ everywhere: top pixel = foreground, bottom pixel =
            # background. This gives full per-pixel color regardless
            # of brightness, unlike the monochrome silhouette below.
            chars = np.full((rows, cols), UPPER_HALF)
            return RenderResult(
                chars=chars,
                color_rgb=np.ascontiguousarray(top_color),
                bg_color_rgb=np.ascontiguousarray(bottom_color),
            )

        # Monochrome: pick a glyph representing which half(s) are
        # bright, giving a 2x-vertical-resolution silhouette instead
        # of plain per-character brightness.
        top_bright = top_gray > 127
        bottom_bright = bottom_gray > 127
        chars = np.select(
            [top_bright & bottom_bright, top_bright, bottom_bright],
            [FULL_BLOCK, UPPER_HALF, LOWER_HALF],
            default=EMPTY,
        )
        return RenderResult(chars=chars, color_rgb=None)