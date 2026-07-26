"""
The widget that actually shows the ASCII art. This is the one place in
the whole app that touches QFont/QFontMetrics/QPainter - keeping that
concentrated here means every other module can work with plain
numbers (cell_width, cell_height) instead of Qt font objects.

Rendering strategy (monochrome): one QPainter.drawText() call per
frame for the *entire* ASCII block (not one call per character). Per-
character drawing was the main performance/quality problem in the
original prototype - it's slow, and it fights the font's own
kerning/hinting. Handing Qt a single multi-line string lets its text
layout engine do what it's already optimized for.

Rendering strategy (color mode): still just one drawText() call to
produce a white-on-transparent "glyph mask" image, plus one small
color image (one pixel per ASCII cell) smoothly upscaled to the same
size, composited together with CompositionMode_DestinationIn. This
keeps the "no per-character drawing" property while still giving
every cell its own color - and the smooth upscale even blends color
gently across neighbouring cells rather than looking blocky.
"""

from __future__ import annotations

import numpy as np
from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QColor, QFont, QFontMetricsF, QImage, QPainter
from PySide6.QtWidgets import QWidget

from core.config import FontMetrics


class AsciiDisplayWidget(QWidget):
    # Emitted whenever the true on-screen size of a character cell
    # changes (font size change). Plain floats, so the pipeline thread
    # never has to touch a Qt font object.
    font_metrics_changed = Signal(float, float)

    # Emitted on every resize so the pipeline can refit the grid to
    # the new available area.
    display_area_changed = Signal(int, int)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setAttribute(Qt.WA_OpaquePaintEvent, True)
        self.setMinimumSize(320, 240)

        self._text = ""
        self._cols = 0
        self._rows = 0
        self._color_grid: np.ndarray | None = None     # (rows, cols, 3) RGB uint8, fg tint
        self._bg_color_grid: np.ndarray | None = None   # (rows, cols, 3) RGB uint8, cell fill
                                                          # (Half Block mode only)

        self._bg_color = QColor("#05070a")
        self._fg_color = QColor("#5be37d")  # phosphor-green, classic
                                             # terminal look; swappable
                                             # via set_colors().

        self._font = QFont("Cascadia Mono")
        if not self._font.exactMatch():
            self._font = QFont("Consolas")
        if not self._font.exactMatch():
            self._font = QFont("Courier New")
        self._font.setStyleHint(QFont.Monospace)
        self._font.setFixedPitch(True)
        self.set_font_point_size(10)

    # -- public API ------------------------------------------------------

    def set_colors(self, fg: str, bg: str) -> None:
        self._fg_color = QColor(fg)
        self._bg_color = QColor(bg)
        self.update()

    def set_foreground_color(self, fg: str) -> None:
        """Change just the glyph color, leaving the background alone.
        This is what the control panel's color picker drives - it's
        the monochrome-mode text color, superseded per-cell whenever
        color mode is on (see _paint_colored).
        """
        self._fg_color = QColor(fg)
        self.update()

    def set_font_point_size(self, point_size: int) -> None:
        point_size = max(2, point_size)
        self._font.setPointSize(point_size)
        metrics = QFontMetricsF(self._font)
        # horizontalAdvance('M') is the standard way to measure a
        # monospace glyph's true rendered width - every character in
        # a fixed-pitch font advances by this same amount.
        cell_w = metrics.horizontalAdvance("M")
        cell_h = metrics.height()
        self.font_metrics_changed.emit(cell_w, cell_h)
        self.update()

    def current_font_metrics(self) -> FontMetrics:
        metrics = QFontMetricsF(self._font)
        return FontMetrics(
            cell_width=metrics.horizontalAdvance("M"),
            cell_height=metrics.height(),
        )

    def set_ascii_frame(
        self,
        text: str,
        cols: int,
        rows: int,
        color_grid: np.ndarray | None = None,
        bg_color_grid: np.ndarray | None = None,
    ) -> None:
        """color_grid, if given, is an (rows, cols, 3) uint8 RGB array -
        one averaged color per cell, used as the glyph's foreground
        tint. bg_color_grid, if given (Half Block mode only), is the
        same shape and gets painted as an opaque per-cell fill behind
        the glyph - that's how one character conveys two independent
        colors (its top and bottom source pixels) at once.
        """
        self._text = text
        self._cols = cols
        self._rows = rows
        self._color_grid = color_grid
        self._bg_color_grid = bg_color_grid
        self.update()

    def current_frame_text(self) -> str:
        """Used by the snapshot feature to save exactly what's on
        screen right now as plain text."""
        return self._text

    # -- Qt overrides ------------------------------------------------------

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        self.display_area_changed.emit(self.width(), self.height())

    def paintEvent(self, event) -> None:
        painter = QPainter(self)
        painter.fillRect(self.rect(), self._bg_color)

        if not self._text or self._cols <= 0 or self._rows <= 0:
            painter.end()
            return

        metrics = QFontMetricsF(self._font)
        block_w = metrics.horizontalAdvance("M") * self._cols
        block_h = metrics.height() * self._rows

        # Center the ASCII block inside whatever area is available -
        # compute_grid_size() already sized cols/rows to (almost)
        # fill it, so this is normally just a couple of pixels of
        # leftover slack from integer rounding, not a large gap.
        x = int((self.width() - block_w) / 2.0)
        y = int((self.height() - block_h) / 2.0)
        w = int(block_w) + 1
        h = int(block_h) + 1

        if self._bg_color_grid is not None and self._color_grid is not None:
            self._paint_dual_color(painter, x, y, w, h)
        elif self._color_grid is not None:
            self._paint_colored(painter, x, y, w, h)
        else:
            self._paint_monochrome(painter, x, y, w, h)

        painter.end()

    # -- internal painting helpers ------------------------------------------

    def _paint_monochrome(self, painter: QPainter, x: int, y: int, w: int, h: int) -> None:
        painter.setFont(self._font)
        painter.setPen(self._fg_color)
        # Disabling antialiasing for text keeps large character grids
        # fast and, subjectively, crisper for block/ASCII art - hinted
        # glyphs at small point sizes read better without AA blur.
        painter.setRenderHint(QPainter.TextAntialiasing, False)
        painter.drawText(x, y, w, h, Qt.TextDontClip, self._text)

    def _upscaled_color_image(self, grid: np.ndarray, w: int, h: int) -> QImage:
        """Turn a low-res per-cell color grid into a QImage smoothly
        upscaled to the full block size - this is what gives soft
        color blending between cells instead of a harsh, blocky look."""
        rgb = np.ascontiguousarray(grid)
        image = QImage(rgb.data, rgb.shape[1], rgb.shape[0], rgb.strides[0], QImage.Format_RGB888)
        return image.scaled(w, h, Qt.IgnoreAspectRatio, Qt.SmoothTransformation)

    def _glyph_mask(self, w: int, h: int) -> QImage:
        """Render the ASCII text as a white-on-transparent mask at the
        exact pixel size the block occupies - shared by both the
        single-color and dual-color (Half Block) paint paths."""
        mask = QImage(w, h, QImage.Format_ARGB32_Premultiplied)
        mask.fill(Qt.transparent)
        mask_painter = QPainter(mask)
        mask_painter.setFont(self._font)
        mask_painter.setPen(Qt.white)
        mask_painter.setRenderHint(QPainter.TextAntialiasing, False)
        mask_painter.drawText(0, 0, w, h, Qt.TextDontClip, self._text)
        mask_painter.end()
        return mask

    def _paint_colored(self, painter: QPainter, x: int, y: int, w: int, h: int) -> None:
        mask = self._glyph_mask(w, h)
        color_image = self._upscaled_color_image(self._color_grid, w, h)

        # Composite: draw the color image, then keep only the pixels
        # where the text mask has coverage.
        result = QImage(w, h, QImage.Format_ARGB32_Premultiplied)
        result.fill(Qt.transparent)
        result_painter = QPainter(result)
        result_painter.drawImage(0, 0, color_image)
        result_painter.setCompositionMode(QPainter.CompositionMode_DestinationIn)
        result_painter.drawImage(0, 0, mask)
        result_painter.end()

        painter.drawImage(x, y, result)

    def _paint_dual_color(self, painter: QPainter, x: int, y: int, w: int, h: int) -> None:
        """Half Block mode: paint the background grid as an opaque
        per-cell fill first, then the foreground-tinted glyph on top.
        Because the upper-half-block glyph itself is only "ink" over
        the top half of each cell, masking the foreground layer with
        CompositionMode_DestinationIn (same technique as
        _paint_colored) naturally leaves the bottom half showing
        exactly the background layer beneath it - no extra geometry
        needed to know where the "top" vs "bottom" pixel regions are.
        """
        bg_image = self._upscaled_color_image(self._bg_color_grid, w, h)
        mask = self._glyph_mask(w, h)
        fg_color_image = self._upscaled_color_image(self._color_grid, w, h)

        fg_layer = QImage(w, h, QImage.Format_ARGB32_Premultiplied)
        fg_layer.fill(Qt.transparent)
        fg_painter = QPainter(fg_layer)
        fg_painter.drawImage(0, 0, fg_color_image)
        fg_painter.setCompositionMode(QPainter.CompositionMode_DestinationIn)
        fg_painter.drawImage(0, 0, mask)
        fg_painter.end()

        result = QImage(w, h, QImage.Format_ARGB32_Premultiplied)
        result_painter = QPainter(result)
        result_painter.drawImage(0, 0, bg_image)
        result_painter.drawImage(0, 0, fg_layer)  # default SourceOver: overlays on top
        result_painter.end()

        painter.drawImage(x, y, result)