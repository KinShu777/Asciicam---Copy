"""
The common contract every visual mode implements. The key design
decision that keeps nine different visual modes from becoming one
giant conditional: every mode - even the animated ones (Particles,
Matrix) - ultimately produces the same two things:

  - a (rows, cols) grid of characters
  - an optional (rows, cols, 3) uint8 RGB color grid

That means ui/ascii_display.py's existing rendering strategy (one
QPainter.drawText() call for the whole block, plus one optional color
composite) never has to change per mode - only *what produces the
character grid* changes.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class FrameBundle:
    """Everything a renderer might need for one frame, pre-computed by
    the pipeline so no renderer has to reach back into cv2 itself.

    gray: brightness grid at the renderer's OWN requested resolution
          (see BaseRenderer.subpixel_rows/cols) - already resized,
          smoothed, and contrast/brightness/gamma-enhanced.
    color_rgb: same resolution as `gray`, RGB uint8, or None if color
               mode is off.
    magnitude / angle: gradient strength/orientation, always at plain
                       CHARACTER-grid resolution (cols x rows), not the
                       renderer's finer subpixel resolution - edge data
                       is inherently a per-cell concept here. None if
                       the active mode doesn't need edges.
    dt: seconds since the previous frame, for animated modes
        (Particles/Matrix) to make motion frame-rate independent.
    """

    gray: np.ndarray
    color_rgb: np.ndarray | None
    magnitude: np.ndarray | None
    angle: np.ndarray | None
    dt: float


@dataclass
class RenderResult:
    """What every renderer hands back to the pipeline, regardless of
    mode. `chars` is a (rows, cols) array of single characters (numpy
    '<U1' or plain object array of 1-char strings both work with
    ui/ascii_display.py, which only ever joins them into a string).
    """

    chars: np.ndarray
    color_rgb: np.ndarray | None = None      # (rows, cols, 3) foreground tint
    bg_color_rgb: np.ndarray | None = None   # (rows, cols, 3) background fill;
                                              # only Half-Block mode uses this


def chars_to_text(chars: np.ndarray) -> str:
    """Shared helper: join a (rows, cols) character array into the
    newline-joined string ui/ascii_display.py expects."""
    return "\n".join("".join(row) for row in chars)


class BaseRenderer:
    """Subclass this for each visual mode. Instances are long-lived
    (one per mode, kept by core/renderers/registry.py) specifically so
    animated modes can carry state (particle positions, falling-column
    heights) across frames - reset() is the hook to clear that state
    when it would otherwise be stale (mode switch, camera switch, grid
    resize).
    """

    # How many source pixel-rows/cols each single output character
    # packs. 1x1 for plain brightness-per-character modes (ASCII,
    # Edge Sketch, Halftone, Dither, Particles, Matrix, Mosaic).
    # Braille packs a 4-row x 2-col dot matrix per character; Half
    # Block packs 2 rows (top/bottom half) per character.
    subpixel_rows: int = 1
    subpixel_cols: int = 1

    # Whether this mode needs Sobel magnitude/angle computed for it.
    needs_edges: bool = False

    def reset(self) -> None:
        """Clear any cross-frame state. Called on mode switch, camera
        switch, or when the character grid size changes (stale particle
        positions/matrix columns from a differently-sized grid would
        otherwise index out of bounds or just look wrong)."""

    def render(self, frame: FrameBundle, cols: int, rows: int, settings) -> RenderResult:
        raise NotImplementedError