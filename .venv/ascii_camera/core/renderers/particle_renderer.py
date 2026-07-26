"""
Particle mode: not a per-cell brightness mapping like the other modes
- instead, a fixed pool of particles drifts around the character grid,
attracted toward bright/edge regions, and gets scatter-written into an
otherwise-blank character grid each frame.

Kept lightweight and fully vectorized (position/velocity arrays, no
per-particle Python loop) since this needs to stay real-time:
  - particle_density controls pool size
  - brightness at a particle's current cell biases both its "weight"
    (how likely it is to survive vs. respawn elsewhere) and its glyph
    size
  - a cheap one-cell finite-difference brightness gradient pulls
    particles toward brighter neighbors, approximating "edges attract
    particles" / "bright areas denser" without a real force simulation
  - particle_motion scales jitter + drift speed

State (positions/velocities) lives on the instance so it persists
across frames; reset() (called on mode switch, camera switch, or grid
resize) drops it so a differently-sized grid doesn't index out of
bounds with stale positions.
"""

from __future__ import annotations

import numpy as np

from core.config import PARTICLE_CHAR_RAMP
from core.renderers.base_renderer import BaseRenderer, FrameBundle, RenderResult

MAX_PARTICLES = 4000


class ParticleRenderer(BaseRenderer):
    subpixel_rows = 1
    subpixel_cols = 1
    needs_edges = True

    def __init__(self):
        self._positions: np.ndarray | None = None  # (N, 2) float32: row, col
        self._velocities: np.ndarray | None = None
        self._grid_shape: tuple[int, int] | None = None
        self._rng = np.random.default_rng()

    def reset(self) -> None:
        self._positions = None
        self._velocities = None
        self._grid_shape = None

    def _ensure_particles(self, rows: int, cols: int, density: float) -> None:
        target_n = int(np.clip(rows * cols * density * 0.3, 1, MAX_PARTICLES))
        if self._grid_shape != (rows, cols) or self._positions is None or len(self._positions) != target_n:
            self._positions = self._rng.uniform([0, 0], [rows, cols], size=(target_n, 2)).astype(np.float32)
            self._velocities = self._rng.uniform(-0.3, 0.3, size=(target_n, 2)).astype(np.float32)
            self._grid_shape = (rows, cols)

    def render(self, frame: FrameBundle, cols: int, rows: int, settings) -> RenderResult:
        self._ensure_particles(rows, cols, settings.particle_density)

        gray = frame.gray.astype(np.float32) / 255.0
        magnitude = (
            frame.magnitude.astype(np.float32) / 255.0
            if frame.magnitude is not None
            else np.zeros((rows, cols), dtype=np.float32)
        )

        pr = np.clip(self._positions[:, 0].astype(np.intp), 0, rows - 1)
        pc = np.clip(self._positions[:, 1].astype(np.intp), 0, cols - 1)
        local_bright = gray[pr, pc]
        local_edge = magnitude[pr, pc]
        weight = np.clip(local_bright + settings.particle_edge_attraction * local_edge, 0.0, 1.0)

        dt = max(frame.dt, 1e-3)
        speed = max(settings.particle_motion, 0.01)

        jitter = self._rng.uniform(-1, 1, size=self._velocities.shape).astype(np.float32)
        # One-cell finite-difference brightness gradient - a cheap
        # stand-in for "particles drift toward brighter/edgier areas"
        # without a real force/field simulation.
        pr_next = np.clip(pr + 1, 0, rows - 1)
        pc_next = np.clip(pc + 1, 0, cols - 1)
        grad_r = gray[pr_next, pc] - local_bright
        grad_c = gray[pr, pc_next] - local_bright

        self._velocities = self._velocities * 0.9 + jitter * speed * 0.5
        self._velocities[:, 0] += grad_r * speed * 2.0
        self._velocities[:, 1] += grad_c * speed * 2.0

        self._positions = self._positions + self._velocities * speed * dt * 10.0
        # Wrap around edges rather than clamping/dying at the border -
        # keeps the particle count visually stable.
        self._positions[:, 0] %= rows
        self._positions[:, 1] %= cols

        # Low-weight particles (dark, edge-less areas) periodically
        # respawn elsewhere at random, which over time biases the
        # population toward bright/edge regions without an explicit
        # per-particle "death" simulation.
        respawn_roll = self._rng.uniform(0.0, 1.0, size=weight.shape)
        respawn_mask = respawn_roll > (0.3 + 0.7 * weight)
        n_respawn = int(respawn_mask.sum())
        if n_respawn:
            self._positions[respawn_mask, 0] = self._rng.uniform(0, rows, size=n_respawn)
            self._positions[respawn_mask, 1] = self._rng.uniform(0, cols, size=n_respawn)
            self._velocities[respawn_mask] = self._rng.uniform(-0.3, 0.3, size=(n_respawn, 2))

        chars = np.full((rows, cols), " ")
        pr_i = np.clip(self._positions[:, 0].astype(np.intp), 0, rows - 1)
        pc_i = np.clip(self._positions[:, 1].astype(np.intp), 0, cols - 1)

        ramp = np.array(list(PARTICLE_CHAR_RAMP))
        sizes = np.clip(local_bright * settings.particle_size, 0.0, 0.999)
        idx = (sizes * (len(ramp) - 1)).astype(np.intp)
        glyphs = ramp[idx]
        # Scatter-write: duplicate landing cells just keep whichever
        # particle wrote last, which is fine for an artistic effect.
        chars[pr_i, pc_i] = glyphs

        color_rgb = None
        if frame.color_rgb is not None:
            color_rgb = np.zeros((rows, cols, 3), dtype=np.uint8)
            color_rgb[pr_i, pc_i] = frame.color_rgb[pr_i, pc_i]

        return RenderResult(chars=chars, color_rgb=color_rgb)