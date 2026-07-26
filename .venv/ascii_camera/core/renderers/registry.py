"""
Maps VisualMode names to renderer instances. Instances are created
once and kept for the lifetime of the app (not one-per-frame) so
animated modes (Particles, Matrix) can carry state between frames -
core/pipeline.py calls reset() on whichever renderer was active
whenever the mode changes, the camera changes, or the character grid
resizes, so stale state never leaks across those boundaries.
"""

from __future__ import annotations

from core.config import VisualMode
from core.renderers.ascii_renderer import AsciiRenderer
from core.renderers.base_renderer import BaseRenderer
from core.renderers.braille_renderer import BrailleRenderer
from core.renderers.dither_renderer import DitherRenderer
from core.renderers.edge_renderer import EdgeSketchRenderer
from core.renderers.halfblock_renderer import HalfBlockRenderer
from core.renderers.halftone_renderer import HalftoneRenderer
from core.renderers.matrix_renderer import MatrixRenderer
from core.renderers.mosaic_renderer import MosaicRenderer
from core.renderers.particle_renderer import ParticleRenderer


class RendererRegistry:
    def __init__(self):
        self._ascii = AsciiRenderer()
        self._instances: dict[str, BaseRenderer] = {
            VisualMode.ASCII.value: self._ascii,
            VisualMode.BRAILLE.value: BrailleRenderer(),
            VisualMode.HALF_BLOCK.value: HalfBlockRenderer(),
            VisualMode.EDGE_SKETCH.value: EdgeSketchRenderer(),
            VisualMode.HALFTONE.value: HalftoneRenderer(),
            VisualMode.DITHER.value: DitherRenderer(),
            VisualMode.PARTICLES.value: ParticleRenderer(),
            VisualMode.MATRIX.value: MatrixRenderer(),
            VisualMode.MOSAIC.value: MosaicRenderer(),
        }

    def get(self, mode_name: str) -> BaseRenderer:
        return self._instances.get(mode_name, self._ascii)

    def set_ascii_charset(self, charset: str, invert: bool) -> None:
        """ASCII mode is the only one with a user-editable character
        ramp - route charset/invert updates here rather than exposing
        renderer internals to the pipeline."""
        self._ascii.set_charset(charset, invert)

    def reset_all(self) -> None:
        for renderer in self._instances.values():
            renderer.reset()

    def reset(self, mode_name: str) -> None:
        self.get(mode_name).reset()