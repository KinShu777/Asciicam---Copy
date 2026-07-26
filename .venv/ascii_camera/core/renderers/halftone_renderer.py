"""
Halftone mode: brightness maps to dot size/density using a small,
round-dot-shaped character progression (as opposed to ASCII mode's
much longer, stroke-shaped ramp), giving a newspaper/dot-matrix look.
`halftone_density` pushes the brightness curve before mapping, so it
behaves like a dedicated "dot contrast" control independent of the
main Contrast slider.
"""

from __future__ import annotations

import numpy as np

from core.config import HALFTONE_STYLES
from core.renderers.base_renderer import BaseRenderer, FrameBundle, RenderResult


class HalftoneRenderer(BaseRenderer):
    subpixel_rows = 1
    subpixel_cols = 1

    def render(self, frame: FrameBundle, cols: int, rows: int, settings) -> RenderResult:
        ramp = np.array(list(HALFTONE_STYLES.get(settings.halftone_style, " .·•●")))
        gray = frame.gray.astype(np.float32)

        density = max(settings.halftone_density, 0.05)
        # Pivot the density adjustment around mid-gray (128) so it
        # behaves like a contrast control centered on the dot
        # progression rather than just uniformly brightening/darkening.
        adjusted = np.clip((gray - 128.0) * density + 128.0, 0, 255).astype(np.uint8)

        indices = (adjusted.astype(np.uint16) * (len(ramp) - 1) // 255).astype(np.intp)
        chars = ramp[indices]
        return RenderResult(chars=chars, color_rgb=frame.color_rgb)