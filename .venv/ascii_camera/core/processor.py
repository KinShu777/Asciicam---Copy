"""
Frame processing: grayscale conversion, resize-to-grid, temporal
smoothing, edge detection, and contrast/brightness/gamma enhancement.
Kept separate from both camera capture and ASCII rendering so each
stage can be reasoned about (and unit-tested) independently.
"""

from __future__ import annotations

import cv2
import numpy as np


def to_grayscale(frame_bgr: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)


def resize_to_grid(gray: np.ndarray, cols: int, rows: int) -> np.ndarray:
    """Downsample a grayscale frame to exactly (rows, cols).
    INTER_AREA is the right choice here (not bilinear/nearest) because
    we are shrinking a large image down to a small grid and want each
    output cell to represent an *average* of the source pixels it
    covers - this is what keeps fine detail from turning into noise
    or vague blobs when detail level is high.
    """
    if cols <= 0 or rows <= 0:
        return np.zeros((max(rows, 1), max(cols, 1)), dtype=np.uint8)
    return cv2.resize(gray, (cols, rows), interpolation=cv2.INTER_AREA)


def resize_color_to_grid(frame_bgr: np.ndarray, cols: int, rows: int) -> np.ndarray:
    """Downsample a BGR frame to exactly (rows, cols, 3), one averaged
    color per ASCII cell. Deriving grayscale from *this* array (rather
    than resizing grayscale and color separately) guarantees the
    brightness used for character choice and the color used for
    painting always refer to exactly the same averaged pixels.
    """
    if cols <= 0 or rows <= 0:
        return np.zeros((max(rows, 1), max(cols, 1), 3), dtype=np.uint8)
    return cv2.resize(frame_bgr, (cols, rows), interpolation=cv2.INTER_AREA)


def enhance(
    gray: np.ndarray,
    contrast: float = 1.0,
    brightness: int = 0,
    gamma: float = 1.0,
) -> np.ndarray:
    """Apply contrast (multiplicative), brightness (additive), and
    gamma correction, in that order.

    contrast: 1.0 = unchanged, >1 increases contrast, <1 flattens it.
    brightness: -100..100, additive.
    gamma: 1.0 = unchanged. <1 brightens midtones, >1 darkens them.
           Applied via a lookup table so it's O(1) per pixel-value
           rather than O(1) per pixel with a pow() call.
    """
    out = cv2.convertScaleAbs(gray, alpha=contrast, beta=brightness)

    if gamma != 1.0:
        inv_gamma = 1.0 / max(gamma, 1e-6)
        lut = np.array(
            [((i / 255.0) ** inv_gamma) * 255 for i in range(256)], dtype=np.uint8
        )
        out = cv2.LUT(out, lut)

    return out


class TemporalSmoother:
    """Exponential moving average across frames, applied post-resize
    (i.e. on the small grid, which is cheap) to cut down on the
    flicker/shimmer common with webcam sensor noise in low light.

    smoothing=0.0 disables smoothing entirely (output == input).
    smoothing close to 1.0 makes the image change very slowly/laggily.
    Internally we keep `alpha`, the weight given to the *new* frame,
    so smoothing=0 -> alpha=1 (all new), smoothing near 1 -> alpha
    near a small floor (mostly history) - the floor keeps it from
    ever fully freezing on a stale frame.
    """

    def __init__(self):
        self._prev: np.ndarray | None = None

    def reset(self) -> None:
        self._prev = None

    def apply(self, grid: np.ndarray, smoothing: float) -> np.ndarray:
        smoothing = min(max(smoothing, 0.0), 0.95)
        if smoothing <= 0.0 or self._prev is None or self._prev.shape != grid.shape:
            self._prev = grid.astype(np.float32)
            return grid

        alpha = 1.0 - smoothing
        blended = alpha * grid.astype(np.float32) + (1.0 - alpha) * self._prev
        self._prev = blended
        return blended.astype(np.uint8)


def compute_edges(
    gray_full: np.ndarray, cols: int, rows: int, method: str = "Sobel"
) -> tuple[np.ndarray, np.ndarray]:
    """Compute gradient magnitude and orientation on the *full
    resolution* grayscale frame (before downsampling), then resize
    both down to the ASCII grid. Computing gradients at full
    resolution and then downsampling gives far cleaner edges than
    computing gradients directly on a tiny already-blocky grid.

    method selects how MAGNITUDE is computed - Sobel (gradient
    strength), Canny (binary edge map, treated as full-strength
    magnitude), or Laplacian (second-derivative "edginess"). Angle is
    always derived from the Sobel gradient regardless of method, since
    Canny/Laplacian don't produce a meaningful orientation on their
    own - Edge Sketch mode needs *some* direction to pick - | / \\, and
    Sobel's is the only one of the three that's actually directional.

    Returns (magnitude, angle_degrees), each shaped (rows, cols).
    magnitude is scaled to 0..255 uint8. angle_degrees is in [0, 180).
    """
    if cols <= 0 or rows <= 0:
        empty = np.zeros((max(rows, 1), max(cols, 1)), dtype=np.uint8)
        return empty, empty.astype(np.float32)

    gx = cv2.Sobel(gray_full, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray_full, cv2.CV_32F, 0, 1, ksize=3)
    angle = cv2.phase(gx, gy, angleInDegrees=True) % 180.0

    if method == "Canny":
        # Canny needs a blur first to avoid amplifying sensor noise
        # into a solid white frame of "edges".
        blurred = cv2.GaussianBlur(gray_full, (5, 5), 0)
        edges = cv2.Canny(blurred, 60, 150)
        magnitude = edges.astype(np.float32)  # already 0 or 255
    elif method == "Laplacian":
        lap = cv2.Laplacian(gray_full, cv2.CV_32F, ksize=3)
        magnitude = np.abs(lap)
    else:  # "Sobel" (default)
        magnitude = cv2.magnitude(gx, gy)

    mag_max = float(magnitude.max()) or 1.0
    magnitude = (magnitude / mag_max * 255.0).astype(np.uint8)

    magnitude_small = cv2.resize(magnitude, (cols, rows), interpolation=cv2.INTER_AREA)
    # Angle is not meaningfully "averaged" by INTER_AREA (180 wrapping
    # to 0 would blend badly), so a plain nearest-neighbor downsample
    # is actually more correct here - it just picks one representative
    # angle per cell instead of mixing incompatible angles together.
    angle_small = cv2.resize(angle, (cols, rows), interpolation=cv2.INTER_NEAREST)

    return magnitude_small, angle_small


def process_frame(
    frame_bgr: np.ndarray,
    cols: int,
    rows: int,
    contrast: float,
    brightness: int,
    gamma: float,
    color_mode: bool = False,
    smoother: TemporalSmoother | None = None,
    smoothing: float = 0.0,
) -> tuple[np.ndarray, np.ndarray | None]:
    """Convenience pipeline: (grayscale or color) -> resize to ASCII
    grid -> optional temporal smoothing -> enhance.

    Resizing *before* smoothing/enhancing is intentional: it's far
    cheaper to run these over a small (cols x rows) grid than over
    the full-resolution camera frame, and the visual result is the
    same since these are all pointwise/local operations.

    Returns (gray_enhanced, color_grid_or_None). color_grid is in BGR
    order (OpenCV convention) when color_mode is True, and the caller
    is responsible for converting to RGB before handing it to Qt.
    """
    if color_mode:
        color_grid = resize_color_to_grid(frame_bgr, cols, rows)
        gray = cv2.cvtColor(color_grid, cv2.COLOR_BGR2GRAY)
    else:
        color_grid = None
        gray = resize_to_grid(to_grayscale(frame_bgr), cols, rows)

    if smoother is not None and smoothing > 0.0:
        gray = smoother.apply(gray, smoothing)

    gray_enhanced = enhance(gray, contrast=contrast, brightness=brightness, gamma=gamma)
    return gray_enhanced, color_grid