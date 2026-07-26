"""
The rendering engine, deliberately kept free of any GUI or camera
dependency. It only knows about:

  - numpy arrays (grayscale frames)
  - font cell metrics (width/height in pixels, measured by the UI)
  - character ramps (strings)

Everything here is pure and testable without a display or webcam.
"""

from __future__ import annotations

import numpy as np

from core.config import CHARACTER_SETS, FontMetrics


def compute_grid_size(
    available_width: int,
    available_height: int,
    font: FontMetrics,
    source_width: int,
    source_height: int,
    max_columns: int | None = None,
) -> tuple[int, int]:
    """Work out how many ASCII columns/rows fit the available display
    area *without distorting the source image*.

    This replaces the common "* 0.5" hack. Here is the actual geometry:

    A monospace character occupies `font.cell_width` x `font.cell_height`
    pixels on screen. If we lay out `cols` columns and `rows` rows of
    characters, the rendered block occupies:

        displayed_width  = cols * font.cell_width
        displayed_height = rows * font.cell_height

    We want that block's aspect ratio to match the source image's
    aspect ratio (source_width / source_height), otherwise the image
    looks stretched or squashed:

        (cols * cell_width) / (rows * cell_height) == source_width / source_height

    Solving for the cols/rows relationship:

        cols / rows = (source_width / source_height) * (cell_height / cell_width)

    We then fit the largest grid that satisfies this ratio while
    staying within the available_width x available_height pixel
    budget (i.e. within max_columns/max_rows that the display area
    permits at this font size).
    """
    if source_width <= 0 or source_height <= 0:
        return 1, 1

    cell_w = max(font.cell_width, 1e-6)
    cell_h = max(font.cell_height, 1e-6)

    max_cols_by_area = max(1, int(available_width // cell_w))
    max_rows_by_area = max(1, int(available_height // cell_h))

    if max_columns is not None:
        max_cols_by_area = min(max_cols_by_area, max_columns)

    source_aspect = source_width / source_height
    # cols/rows ratio derived above.
    cols_over_rows = source_aspect * (cell_h / cell_w)

    # Try fitting to the full available width first.
    cols = max_cols_by_area
    rows = max(1, round(cols / cols_over_rows))

    if rows > max_rows_by_area:
        # Width-first fit overflowed vertically -> fit to height instead.
        rows = max_rows_by_area
        cols = max(1, round(rows * cols_over_rows))
        # Guard against rounding pushing us back over the width budget.
        cols = min(cols, max_cols_by_area)

    return max(cols, 1), max(rows, 1)


class AsciiRenderer:
    """Converts a grayscale numpy frame into an ASCII string using a
    configurable character ramp."""

    def __init__(self, charset: str = CHARACTER_SETS["Detailed"], invert: bool = False):
        self.set_charset(charset, invert)

    def set_charset(self, charset: str, invert: bool = False) -> None:
        ramp = charset[::-1] if invert else charset
        self._ramp = np.array(list(ramp))
        self._ramp_len = len(self._ramp)

    def render(self, gray: np.ndarray, cols: int, rows: int) -> str:
        """gray: 2D uint8 numpy array (already enhanced/adjusted).
        Returns a single string with `rows` lines of `cols` characters
        each, joined by '\\n', ready to hand straight to a monospace
        text widget.
        """
        if cols <= 0 or rows <= 0:
            return ""

        # cv2.resize is done by the caller (processor) so this class
        # stays free of an OpenCV dependency; here we just require the
        # array to already be (rows, cols).
        if gray.shape != (rows, cols):
            raise ValueError(
                f"AsciiRenderer.render expected a ({rows}, {cols}) array, "
                f"got {gray.shape}. Resize before calling render()."
            )

        # Map [0, 255] brightness -> ramp index, vectorized (no Python
        # per-pixel loop, no per-character allocation).
        indices = (gray.astype(np.uint16) * (self._ramp_len - 1) // 255).astype(np.intp)
        chars = self._ramp[indices]  # shape (rows, cols), dtype '<U1'

        # Join columns into rows, then rows into the final block. This
        # is the fastest path numpy/Python offers for this shape of
        # problem - a handful of vectorized calls rather than
        # rows*cols Python-level operations.
        lines = ["".join(row) for row in chars]
        return "\n".join(lines)

    def render_edge_aware(
        self,
        gray: np.ndarray,
        magnitude: np.ndarray,
        angle: np.ndarray,
        cols: int,
        rows: int,
        edge_threshold: int = 60,
    ) -> str:
        """Like render(), but cells with a strong local gradient are
        drawn as a directional glyph (- | / \\) instead of a plain
        brightness character, giving edges (faces, object outlines) a
        noticeably sharper, more "traced" look.

        magnitude: 0..255 uint8 gradient strength per cell.
        angle: gradient direction in degrees, [0, 180), per cell.
               Bucketed into 4 orientations; note the glyph drawn is
               *perpendicular* to the gradient direction, since the
               gradient points across an edge, not along it (e.g. a
               vertical intensity gradient means a horizontal edge).
        """
        if cols <= 0 or rows <= 0:
            return ""
        if gray.shape != (rows, cols):
            raise ValueError(
                f"render_edge_aware expected a ({rows}, {cols}) array, got {gray.shape}."
            )

        indices = (gray.astype(np.uint16) * (self._ramp_len - 1) // 255).astype(np.intp)
        base_chars = self._ramp[indices]

        is_edge = magnitude > edge_threshold

        # Bucket gradient angle -> perpendicular edge orientation.
        vertical_edge = ((angle < 22.5) | (angle >= 157.5))   # gradient ~horizontal
        horizontal_edge = (angle >= 67.5) & (angle < 112.5)    # gradient ~vertical
        diag_down_edge = (angle >= 22.5) & (angle < 67.5)
        diag_up_edge = (angle >= 112.5) & (angle < 157.5)

        edge_chars = np.select(
            [vertical_edge, horizontal_edge, diag_down_edge, diag_up_edge],
            ["|", "-", "\\", "/"],
            default=" ",
        )

        chars = np.where(is_edge, edge_chars, base_chars)
        lines = ["".join(row) for row in chars]
        return "\n".join(lines)