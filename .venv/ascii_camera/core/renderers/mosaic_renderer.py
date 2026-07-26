"""
Symbol Mosaic mode: brightness -> symbol, same vectorized ramp-lookup
mechanic as ASCII/Halftone modes, just with a different glyph set
(geometric shapes / blocks / lines - see core/config.py's
MOSAIC_SYMBOL_SETS for why emoji were deliberately not used here).
"""

from __future__ import annotations

import numpy as np

from core.config import MOSAIC_SYMBOL_SETS
from core.renderers.base_renderer import BaseRenderer, FrameBundle, RenderResult


class MosaicRenderer(BaseRenderer):
    subpixel_rows = 1
    subpixel_cols = 1

    def render(self, frame: FrameBundle, cols: int, rows: int, settings) -> RenderResult:
        ramp = np.array(list(MOSAIC_SYMBOL_SETS.get(settings.mosaic_symbol_set, " .·▫▪□■◇◆○●")))
        gray = frame.gray
        indices = (gray.astype(np.uint16) * (len(ramp) - 1) // 255).astype(np.intp)
        chars = ramp[indices]
        return RenderResult(chars=chars, color_rgb=frame.color_rgb)