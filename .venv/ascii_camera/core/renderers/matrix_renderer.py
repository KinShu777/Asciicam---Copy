"""
Matrix mode: an animated falling-character field, not a static
brightness map. Each column has a persistent "head" position (the
brightest, leading edge of its falling trail) that advances every
frame; the trail behind it fades toward the tail.

State (per-column head position/speed) lives on the instance so it
persists and animates across frames - reset() (mode switch, camera
switch, grid resize) reinitializes it for the new column count.

Design note: this mode always outputs a per-cell color grid (green by
default, or camera-tinted if Color mode is also on), even though other
modes only do that when the global Color mode checkbox is enabled -
the falling-trail fade is inherently a per-cell brightness effect that
a single flat pen color can't represent, so it's a deliberate exception
rather than an oversight.
"""

from __future__ import annotations

import numpy as np

from core.config import MATRIX_CHARSETS
from core.renderers.base_renderer import BaseRenderer, FrameBundle, RenderResult

_MATRIX_GREEN = np.array([65, 255, 65], dtype=np.float32)


class MatrixRenderer(BaseRenderer):
    subpixel_rows = 1
    subpixel_cols = 1

    def __init__(self):
        self._head: np.ndarray | None = None   # (cols,) float, leading row
        self._speed: np.ndarray | None = None  # (cols,) float, rows/sec
        self._cols = None
        self._rng = np.random.default_rng()

    def reset(self) -> None:
        self._head = None
        self._speed = None
        self._cols = None

    def _ensure_columns(self, cols: int, rows: int) -> None:
        if self._cols != cols or self._head is None:
            self._head = self._rng.uniform(-rows, 0, size=cols).astype(np.float32)
            self._speed = self._rng.uniform(8.0, 20.0, size=cols).astype(np.float32)
            self._cols = cols

    def render(self, frame: FrameBundle, cols: int, rows: int, settings) -> RenderResult:
        self._ensure_columns(cols, rows)
        gray = frame.gray.astype(np.float32) / 255.0
        col_bright = gray.mean(axis=0)  # (cols,) average brightness per column

        dt = max(frame.dt, 1e-3)
        density = np.clip(settings.matrix_density, 0.0, 1.0)
        speed_mult = max(settings.matrix_speed, 0.05)
        trail_len = max(int(settings.matrix_trail), 1)

        self._head += self._speed * speed_mult * dt * (0.4 + col_bright)

        # A column that's fully scrolled off (head - trail_len > rows)
        # respawns above the top, with brighter camera columns spawning
        # sooner/more often - "camera image influences spawn probability".
        off_screen = self._head - trail_len > rows
        spawn_roll = self._rng.uniform(0.0, 1.0, size=cols)
        respawn = off_screen & (spawn_roll < (0.15 + 0.85 * density * col_bright))
        still_off = off_screen & ~respawn
        if np.any(respawn):
            self._head[respawn] = self._rng.uniform(-rows * 0.5, 0, size=int(respawn.sum()))
            self._speed[respawn] = self._rng.uniform(8.0, 20.0, size=int(respawn.sum()))
        if np.any(still_off):
            # Park fully-off, not-yet-respawned columns well above the
            # visible area so they don't paint a stray trail at row 0.
            self._head[still_off] = -trail_len - 1

        row_idx = np.arange(rows)[:, None]         # (rows, 1)
        head = self._head[None, :]                  # (1, cols)
        dist = head - row_idx                        # (rows, cols)
        active = (dist >= 0) & (dist <= trail_len)
        intensity = np.clip(1.0 - dist / trail_len, 0.0, 1.0)
        # Camera brightness at each cell modulates trail glow -
        # "camera image influences brightness/trail intensity".
        intensity = intensity * (0.5 + 0.5 * gray)

        charset = MATRIX_CHARSETS.get(settings.matrix_charset, "0123456789")
        symbol_pool = np.array(list(charset))
        random_chars = symbol_pool[self._rng.integers(0, len(symbol_pool), size=(rows, cols))]
        chars = np.where(active, random_chars, " ")

        if frame.color_rgb is not None:
            base = frame.color_rgb.astype(np.float32)
        else:
            base = np.broadcast_to(_MATRIX_GREEN, (rows, cols, 3)).astype(np.float32)
        color_rgb = (base * intensity[:, :, None]).astype(np.uint8)

        return RenderResult(chars=chars, color_rgb=color_rgb)