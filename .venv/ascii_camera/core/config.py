"""
Central configuration: character sets, dataclasses for tunable render
parameters, and small enums used across the app.

Keeping this isolated means the UI, the renderer, and the processor can
all import the same source of truth without depending on each other.
"""

from dataclasses import dataclass
from enum import Enum


class CharsetName(str, Enum):
    STANDARD = "Standard"
    DETAILED = "Detailed"
    DENSE = "Dense"
    MINIMAL = "Minimal"
    BLOCKS = "Blocks"
    CUSTOM = "Custom"


class VisualMode(str, Enum):
    """The nine real-time rendering modes. Each has its own renderer
    class in core/renderers/ - see core/renderers/registry.py for the
    name -> instance mapping."""

    ASCII = "ASCII"
    BRAILLE = "Braille"
    HALF_BLOCK = "Half Block"
    EDGE_SKETCH = "Edge Sketch"
    HALFTONE = "Halftone"
    DITHER = "Dither"
    PARTICLES = "Particles"
    MATRIX = "Matrix"
    MOSAIC = "Symbol Mosaic"


# Character sets for modes beyond plain ASCII. Same DARK -> LIGHT (or,
# for Mosaic/Matrix, "sparse -> dense") ordering convention as
# CHARACTER_SETS below.
HALFTONE_STYLES: dict[str, str] = {
    "Dots": " .·•●",
    "Circles": " .○◎●",
    "Newsprint": " ,;+*#@",
}

DITHER_CHARSETS: dict[str, str] = {
    "Binary (2 tone)": " █",
    "4 tone": " ░▒█",
    "ASCII binary": " #",
}

MATRIX_CHARSETS: dict[str, str] = {
    "Digits": "0123456789",
    "Alphanumeric": "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ",
    "Katakana-ish": "アイウエオカキクケコサシスセソ0123456789",
}

# Deliberately safe, broadly-monospaced Unicode geometric shapes
# rather than emoji: emoji glyphs are frequently NOT fixed-width in
# monospace fonts (they're often drawn at 2x cell width or pulled from
# a color emoji font entirely), which would break the character grid's
# alignment. This is the "sensible fallback" the mosaic mode spec asks
# for - geometric block/shape glyphs that every monospace font used
# elsewhere in this app (Consolas, Cascadia Mono, Courier New) renders
# consistently.
MOSAIC_SYMBOL_SETS: dict[str, str] = {
    "Geometric": " .·▫▪□■◇◆○●",
    "Blocks": " ░▒▓█",
    "Lines": " -=+#",
}

PARTICLE_CHAR_RAMP = ".:*oO@"  # sparse -> dense, brightness-driven size


# Every ramp below is ordered DARK -> LIGHT. Index 0 is used for black
# pixels, index -1 for white pixels. This ordering matters: it is the
# single source of truth for brightness-to-character mapping, so a
# ramp only needs to be defined once, here.
#
# "Custom" is intentionally absent here - it isn't a fixed ramp, it's
# whatever the user typed into the control panel's text field. See
# ui/control_panel.py's custom_charset_edit and main_window.py's
# wiring for how that string reaches the renderer.
CHARACTER_SETS: dict[str, str] = {
    CharsetName.STANDARD: " .:-=+*#%@",
    CharsetName.DETAILED: (
        " .'`^\",:;Il!i><~+_-?][}{1)(|\\/tfjrxnuvczXYUJCLQ0OZmwqpdbkhao*#MW&8%B@$"
    ),
    CharsetName.DENSE: " .,:;irsXA253hMHGS#9B&@",
    CharsetName.MINIMAL: " .:#",
    # Unicode block-shading characters. These give a much more
    # "solid"/pixel-art look since the glyphs themselves are filled
    # rectangles rather than sparse strokes.
    CharsetName.BLOCKS: " ░▒▓█",
}

# Directional glyphs used by edge-aware rendering, one per bucketed
# gradient orientation (see core/ascii_renderer.py:render_edge_aware).
EDGE_CHARACTERS = {
    "horizontal": "-",
    "vertical": "|",
    "diag_up": "/",
    "diag_down": "\\",
}

DEFAULT_CUSTOM_CHARSET = " .:-=+*#%@"


@dataclass
class RenderSettings:
    """All parameters a user can tweak live, gathered in one place so
    they can be passed around and copied atomically between threads."""

    # Detail is controlled through font point size, not a column
    # count directly: a smaller font packs more characters into the
    # same screen area, which is what actually increases detail while
    # still guaranteeing the grid fills the available display (see
    # ascii_renderer.compute_grid_size, which derives columns/rows
    # from the display area and this font size together). Columns and
    # rows are therefore always a *result*, never an independent
    # input, so they can never fight with full-screen scaling.
    font_point_size: int = 10  # smaller = higher detail

    contrast: float = 1.2      # multiplicative gain, 1.0 = unchanged
    brightness: int = 0        # additive offset, -100..100
    gamma: float = 1.0         # gamma correction, 1.0 = unchanged

    charset: str = CharsetName.DETAILED.value
    custom_charset: str = DEFAULT_CUSTOM_CHARSET
    invert: bool = False       # swap dark/light mapping (useful for
                               # light-on-dark vs dark-on-light themes)

    # Camera device index (as understood by cv2.VideoCapture).
    camera_index: int = 0
    mirror: bool = True  # flip horizontally - most people expect a
                         # "mirror" view of themselves, not a true
                         # camera view (like a laptop's built-in webcam
                         # app or a video call would show).

    # --- effects (apply across most modes) ---
    color_mode: bool = False        # sample per-cell average color
                                     # instead of a single fg color
    smoothing: float = 0.35         # 0 = no temporal smoothing,
                                     # close to 1 = very slow/laggy
    adaptive_detail: bool = False   # auto-increase font size (reduce
                                     # detail) if FPS drops too low

    # Foreground (glyph) color used in monochrome mode. Only relevant
    # when color_mode is False - in color mode, each cell's own
    # sampled camera color takes over. Stored as a "#rrggbb" hex
    # string so it round-trips through JSON persistence with zero
    # Qt dependency in core/.
    fg_color: str = "#5be37d"  # phosphor-green, classic terminal look

    # --- visual mode ---
    # Which of the nine renderers (core/renderers/) is active. The
    # previous standalone "edge_aware" ASCII toggle is superseded by
    # selecting the dedicated Edge Sketch mode below.
    visual_mode: str = VisualMode.ASCII.value

    # -- Braille mode --
    braille_threshold: int = 128    # 0-255; a source sub-pixel lights
                                     # up its Braille dot above this
    braille_invert: bool = False

    # -- Edge Sketch mode --
    edge_method: str = "Sobel"      # Sobel | Canny | Laplacian
    edge_threshold: int = 60        # magnitude above which a cell is
                                     # considered an edge at all
    edge_strength: int = 160        # magnitude above which the denser
                                     # "strong edge" glyph is used

    # -- Halftone mode --
    halftone_style: str = "Dots"    # key into HALFTONE_STYLES
    halftone_density: float = 1.0   # multiplies apparent dot size/contrast

    # -- Dither mode --
    dither_pattern: str = "4x4"     # 2x2 | 4x4 | 8x8 Bayer matrix size
    dither_charset: str = "4 tone"  # key into DITHER_CHARSETS

    # -- Particle mode --
    particle_density: float = 0.5   # 0..1, fraction of cells that can
                                     # hold a particle
    particle_size: float = 1.0      # scales how brightness maps to
                                     # particle glyph size
    particle_motion: float = 1.0    # speed multiplier for drift
    particle_edge_attraction: float = 0.5  # 0..1, how strongly
                                            # particles are pulled
                                            # toward strong edges

    # -- Matrix mode --
    matrix_density: float = 0.5     # 0..1, spawn probability scaling
    matrix_speed: float = 1.0       # fall speed multiplier
    matrix_trail: int = 8           # trail length in characters
    matrix_charset: str = "Digits"  # key into MATRIX_CHARSETS

    # -- Symbol Mosaic mode --
    mosaic_symbol_set: str = "Geometric"  # key into MOSAIC_SYMBOL_SETS


@dataclass
class FontMetrics:
    """Actual pixel measurements of the chosen monospace font, as
    reported by Qt (QFontMetrics), not guessed constants. cell_width
    and cell_height define the on-screen footprint of a single ASCII
    character, and everything downstream (grid sizing, aspect-ratio
    correction) is derived from these two numbers."""

    cell_width: float
    cell_height: float

    @property
    def aspect(self) -> float:
        """width / height of a single character cell in pixels.
        For a typical monospace font this is roughly 0.5-0.6 (glyphs
        are taller than they are wide) - but we measure it instead of
        assuming a fixed number."""
        return self.cell_width / self.cell_height