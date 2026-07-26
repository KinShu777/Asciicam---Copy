"""
Font-metrics-aware grid fitting. Deliberately has no idea what
alphabet or rendering mode is in play - every visual mode (ASCII,
Braille, Particles, Matrix, ...) asks the same question here: "how
many character cells fit the available display without distorting the
source image?" What each mode then *does* with that many cells is a
separate, orthogonal concern (see core/renderers/base_renderer.py's
subpixel_rows/subpixel_cols).
"""

from __future__ import annotations

from core.config import FontMetrics


def compute_grid_size(
    available_width: int,
    available_height: int,
    font: FontMetrics,
    source_width: int,
    source_height: int,
    max_columns: int | None = None,
) -> tuple[int, int]:
    """Work out how many character columns/rows fit the available
    display area *without distorting the source image*.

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