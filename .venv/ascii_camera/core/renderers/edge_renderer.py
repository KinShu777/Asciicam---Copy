"""
Edge Sketch mode: a live line-art interpretation rather than a
brightness map. Glyph choice is driven by gradient magnitude and
orientation (both precomputed by core/processor.py using whichever
edge_method the user picked - Sobel/Canny/Laplacian all ultimately
produce the same magnitude+angle shape this renderer consumes, so it
doesn't need to know which one was used).

Three tiers, by design ("coherent rather than random edge noise"):
  - below edge_threshold:  faint brightness-based background texture
                            (so the sketch isn't a blank void)
  - edge_threshold..edge_strength: light directional glyph ( - | / \\ )
  - above edge_strength:   a single dense glyph (#), regardless of
                            orientation - "strong edge -> denser glyph"
"""

from __future__ import annotations

import numpy as np

from core.renderers.base_renderer import BaseRenderer, FrameBundle, RenderResult

STRONG_GLYPH = "#"
FAINT_DARK = "."
FAINT_LIGHT = " "


class EdgeSketchRenderer(BaseRenderer):
    subpixel_rows = 1
    subpixel_cols = 1
    needs_edges = True

    def render(self, frame: FrameBundle, cols: int, rows: int, settings) -> RenderResult:
        gray = frame.gray
        magnitude = frame.magnitude
        angle = frame.angle

        mid = (magnitude > settings.edge_threshold) & (magnitude <= settings.edge_strength)
        strong = magnitude > settings.edge_strength

        vertical_edge = (angle < 22.5) | (angle >= 157.5)     # gradient ~horizontal
        horizontal_edge = (angle >= 67.5) & (angle < 112.5)    # gradient ~vertical
        diag_down_edge = (angle >= 22.5) & (angle < 67.5)
        diag_up_edge = (angle >= 112.5) & (angle < 157.5)

        light_glyph = np.select(
            [vertical_edge, horizontal_edge, diag_down_edge, diag_up_edge],
            ["|", "-", "\\", "/"],
            default=" ",
        )
        faint = np.where(gray < 128, FAINT_DARK, FAINT_LIGHT)

        chars = np.where(strong, STRONG_GLYPH, np.where(mid, light_glyph, faint))
        return RenderResult(chars=chars, color_rgb=frame.color_rgb)