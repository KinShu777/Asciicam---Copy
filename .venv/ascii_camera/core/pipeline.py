"""
Orchestrates camera capture, image processing, and rendering on a
single background QThread, so the GUI thread only ever has to receive
an already-finished character grid (as a string) plus optional
color/background-color grids, and paint it.

Why one background thread rather than three: capture, processing and
render are all cheap-per-frame CPU work (no I/O waits once the camera
is open besides the read() call itself), so pipelining them across
multiple worker threads would add synchronization overhead for no
real benefit. What matters is that none of it runs on the GUI thread.
The stages remain separate *modules/classes*, which is what actually
keeps the code maintainable - they just happen to execute sequentially
on the same worker thread.

Mode dispatch: which renderer runs is looked up from
core.renderers.registry each frame (cheap dict lookup, not a
re-instantiation), so animated modes (Particles, Matrix) keep their
persistent state across frames while everything else about this loop
- capture, mirror, resize, smoothing, enhancement, edge computation -
stays completely mode-agnostic.

Cross-thread communication of settings (font metrics, display size,
sliders) happens exclusively through Qt signals connected to slots
here; Qt auto-queues those calls onto this object's thread, so no
manual locking is required as long as we don't touch worker internals
directly from the GUI thread.
"""

from __future__ import annotations

import time

import cv2
import numpy as np
from PySide6.QtCore import QMetaObject, QObject, Qt, QThread, QTimer, Signal, Slot

from core.camera import CameraCapture
from core.config import CHARACTER_SETS, DEFAULT_CUSTOM_CHARSET, FontMetrics, RenderSettings
from core.grid_math import compute_grid_size
from core.processor import TemporalSmoother, compute_edges, process_frame, to_grayscale
from core.renderers.base_renderer import FrameBundle, chars_to_text
from core.renderers.registry import RendererRegistry

# Adaptive-detail tuning. Kept local to this module since it's purely
# an internal throttling behaviour, not something other modules need
# to know about.
ADAPTIVE_MAX_PT = 22          # matches control_panel.MAX_FONT_PT (least detail)
ADAPTIVE_LOW_FPS = 14.0
ADAPTIVE_COOLDOWN_SECONDS = 2.0


def _resolve_charset(settings: RenderSettings) -> str:
    if settings.charset == "Custom":
        return settings.custom_charset or DEFAULT_CUSTOM_CHARSET
    return CHARACTER_SETS.get(settings.charset, CHARACTER_SETS["Detailed"])


class PipelineWorker(QObject):
    # text, cols, rows, color_grid_rgb (np.ndarray or None), bg_color_grid_rgb (np.ndarray or None)
    ascii_ready = Signal(str, int, int, object, object)
    fps_updated = Signal(float)
    error = Signal(str)
    # Suggests a new (larger) font point size after sustained low FPS.
    # MainWindow applies this the same way a manual slider move would.
    adaptive_detail_suggested = Signal(int)

    def __init__(self, settings: RenderSettings):
        super().__init__()
        self._settings = settings
        self._camera = CameraCapture(settings.camera_index)
        self._registry = RendererRegistry()
        self._registry.set_ascii_charset(_resolve_charset(settings), settings.invert)
        self._smoother = TemporalSmoother()

        # Tracks whatever would make a mode's persistent state (mainly
        # Particles/Matrix) stale if left alone - see _maybe_reset_mode.
        self._last_mode: str | None = None
        self._last_grid: tuple[int, int] | None = None
        self._last_frame_time = time.perf_counter()

        # Display area / font metrics start at a sane placeholder and
        # are corrected almost immediately by the GUI on startup via
        # set_display_area()/set_font_metrics().
        self._display_w = 1280
        self._display_h = 720
        self._font = FontMetrics(cell_width=8.0, cell_height=16.0)

        self._running = False
        self._timer: QTimer | None = None
        self._frames_since_tick = 0
        self._last_fps_tick = time.perf_counter()
        self._last_adaptive_adjust = time.perf_counter()

    # -- lifecycle -----------------------------------------------------
    #
    # IMPORTANT: this worker must never block this thread's event loop
    # with a plain `while True` capture loop. If it did, Qt would never
    # get a chance to deliver the queued cross-thread signal/slot calls
    # that carry live settings updates (contrast, font metrics, stop(),
    # etc.) from the GUI thread - they would queue up forever and never
    # run. Instead we drive one frame per QTimer tick, so between ticks
    # the thread's event loop is free to process anything else pending.

    @Slot()
    def start(self) -> None:
        if not self._camera.open():
            self.error.emit(f"Could not open camera index {self._camera.index}")
            return

        self._running = True
        self._timer = QTimer()
        self._timer.setTimerType(Qt.PreciseTimer)
        self._timer.timeout.connect(self._tick)
        self._timer.start(1)  # tick as fast as the event loop allows;
                               # actual pace is capped by camera FPS
                               # and per-frame processing time.

    def _maybe_reset_mode(self, mode_name: str, grid: tuple[int, int]) -> None:
        """Animated modes (Particles/Matrix) keep positions/heads sized
        for a specific (rows, cols). If the mode just changed or the
        grid resized, clear that renderer's state rather than let it
        index against the wrong shape or show a stale frozen frame."""
        if self._last_mode != mode_name or self._last_grid != grid:
            self._registry.reset(mode_name)
            self._last_mode = mode_name
            self._last_grid = grid

    def _tick(self) -> None:
        if not self._running:
            return

        ok, frame = self._camera.read()
        if not ok or frame is None:
            self.error.emit("Camera read failed")
            return

        if self._settings.mirror:
            # Flip horizontally so the display matches what you'd see
            # in a mirror (left/right swapped), which is what people
            # expect from a webcam preview - applied once here, before
            # any resizing/analysis, so every downstream stage (grid
            # sizing, edge detection, color sampling, every renderer)
            # just sees an already-mirrored frame and stays none the
            # wiser.
            frame = cv2.flip(frame, 1)

        cols, rows = compute_grid_size(
            available_width=self._display_w,
            available_height=self._display_h,
            font=self._font,
            source_width=frame.shape[1],
            source_height=frame.shape[0],
        )

        mode_name = self._settings.visual_mode
        renderer = self._registry.get(mode_name)
        self._maybe_reset_mode(mode_name, (cols, rows))

        # Modes like Braille (4 rows x 2 cols of source pixel per
        # character) or Half Block (2 rows per character) need a finer
        # source grid than the character grid itself - subpixel_rows/
        # cols communicates exactly how much finer, so this stays a
        # one-line ask rather than a per-mode special case here.
        fine_rows = rows * renderer.subpixel_rows
        fine_cols = cols * renderer.subpixel_cols

        gray_enhanced, color_grid = process_frame(
            frame,
            fine_cols,
            fine_rows,
            contrast=self._settings.contrast,
            brightness=self._settings.brightness,
            gamma=self._settings.gamma,
            color_mode=self._settings.color_mode,
            smoother=self._smoother,
            smoothing=self._settings.smoothing,
        )

        magnitude = angle = None
        if renderer.needs_edges:
            # Edge data is always computed at plain CHARACTER-grid
            # resolution (cols x rows), never the finer subpixel grid -
            # gradient orientation is inherently a per-cell concept.
            gray_full = to_grayscale(frame)
            magnitude, angle = compute_edges(gray_full, cols, rows, method=self._settings.edge_method)

        color_rgb = None
        if color_grid is not None:
            color_rgb = np.ascontiguousarray(cv2.cvtColor(color_grid, cv2.COLOR_BGR2RGB))

        now = time.perf_counter()
        dt = max(now - self._last_frame_time, 1e-4)
        self._last_frame_time = now

        bundle = FrameBundle(gray=gray_enhanced, color_rgb=color_rgb, magnitude=magnitude, angle=angle, dt=dt)
        result = renderer.render(bundle, cols, rows, self._settings)
        text = chars_to_text(result.chars)

        self.ascii_ready.emit(text, cols, rows, result.color_rgb, result.bg_color_rgb)

        self._frames_since_tick += 1
        elapsed = now - self._last_fps_tick
        if elapsed >= 0.5:
            fps = self._frames_since_tick / elapsed
            self.fps_updated.emit(fps)
            self._maybe_adapt_detail(fps, now)
            self._frames_since_tick = 0
            self._last_fps_tick = now

    def _maybe_adapt_detail(self, fps: float, now: float) -> None:
        if not self._settings.adaptive_detail:
            return
        if fps >= ADAPTIVE_LOW_FPS:
            return
        if now - self._last_adaptive_adjust < ADAPTIVE_COOLDOWN_SECONDS:
            return
        if self._settings.font_point_size >= ADAPTIVE_MAX_PT:
            return

        new_size = min(self._settings.font_point_size + 1, ADAPTIVE_MAX_PT)
        self._settings.font_point_size = new_size
        self._last_adaptive_adjust = now
        self.adaptive_detail_suggested.emit(new_size)

    @Slot()
    def stop(self) -> None:
        self._running = False
        if self._timer is not None:
            self._timer.stop()
        self._camera.release()

    # -- live settings updates (invoked from the GUI thread; Qt queues
    #    these onto this worker's thread automatically) ---------------

    @Slot(int, int)
    def set_display_area(self, width: int, height: int) -> None:
        self._display_w = max(width, 1)
        self._display_h = max(height, 1)

    @Slot(float, float)
    def set_font_metrics(self, cell_width: float, cell_height: float) -> None:
        self._font = FontMetrics(cell_width=cell_width, cell_height=cell_height)

    @Slot(int)
    def set_font_point_size(self, size: int) -> None:
        self._settings.font_point_size = size
        # Note: point size itself doesn't feed the math directly - the
        # GUI recomputes cell_width/cell_height for the new point size
        # and calls set_font_metrics(); we keep the value here mainly
        # so adaptive-detail and settings persistence can read it back.

    @Slot(float)
    def set_contrast(self, value: float) -> None:
        self._settings.contrast = value

    @Slot(int)
    def set_brightness(self, value: int) -> None:
        self._settings.brightness = value

    @Slot(float)
    def set_gamma(self, value: float) -> None:
        self._settings.gamma = value

    @Slot(str, bool)
    def set_charset(self, name: str, invert: bool) -> None:
        self._settings.charset = name
        self._settings.invert = invert
        self._registry.set_ascii_charset(_resolve_charset(self._settings), invert)

    @Slot(str)
    def set_custom_charset(self, ramp: str) -> None:
        self._settings.custom_charset = ramp or DEFAULT_CUSTOM_CHARSET
        if self._settings.charset == "Custom":
            self._registry.set_ascii_charset(_resolve_charset(self._settings), self._settings.invert)

    @Slot(int)
    def set_camera_index(self, index: int) -> None:
        self._settings.camera_index = index
        if not self._camera.switch_to(index):
            self.error.emit(f"Could not open camera index {index}")
        # A different camera means an entirely different scene, so
        # every animated mode's persistent state (particle positions,
        # matrix columns) would otherwise carry over nonsensically.
        self._registry.reset_all()

    @Slot(bool)
    def set_mirror(self, enabled: bool) -> None:
        self._settings.mirror = enabled

    @Slot(bool)
    def set_color_mode(self, enabled: bool) -> None:
        self._settings.color_mode = enabled

    @Slot(float)
    def set_smoothing(self, value: float) -> None:
        self._settings.smoothing = value
        if value <= 0.0:
            self._smoother.reset()

    @Slot(bool)
    def set_adaptive_detail(self, enabled: bool) -> None:
        self._settings.adaptive_detail = enabled
        self._last_adaptive_adjust = time.perf_counter()

    # -- visual mode + per-mode settings ---------------------------------

    @Slot(str)
    def set_visual_mode(self, mode_name: str) -> None:
        self._settings.visual_mode = mode_name

    @Slot(int)
    def set_braille_threshold(self, value: int) -> None:
        self._settings.braille_threshold = value

    @Slot(bool)
    def set_braille_invert(self, enabled: bool) -> None:
        self._settings.braille_invert = enabled

    @Slot(str)
    def set_edge_method(self, method: str) -> None:
        self._settings.edge_method = method

    @Slot(int)
    def set_edge_threshold(self, value: int) -> None:
        self._settings.edge_threshold = value

    @Slot(int)
    def set_edge_strength(self, value: int) -> None:
        self._settings.edge_strength = value

    @Slot(str)
    def set_halftone_style(self, style: str) -> None:
        self._settings.halftone_style = style

    @Slot(float)
    def set_halftone_density(self, value: float) -> None:
        self._settings.halftone_density = value

    @Slot(str)
    def set_dither_pattern(self, pattern: str) -> None:
        self._settings.dither_pattern = pattern

    @Slot(str)
    def set_dither_charset(self, name: str) -> None:
        self._settings.dither_charset = name

    @Slot(float)
    def set_particle_density(self, value: float) -> None:
        self._settings.particle_density = value

    @Slot(float)
    def set_particle_size(self, value: float) -> None:
        self._settings.particle_size = value

    @Slot(float)
    def set_particle_motion(self, value: float) -> None:
        self._settings.particle_motion = value

    @Slot(float)
    def set_particle_edge_attraction(self, value: float) -> None:
        self._settings.particle_edge_attraction = value

    @Slot(float)
    def set_matrix_density(self, value: float) -> None:
        self._settings.matrix_density = value

    @Slot(float)
    def set_matrix_speed(self, value: float) -> None:
        self._settings.matrix_speed = value

    @Slot(int)
    def set_matrix_trail(self, value: int) -> None:
        self._settings.matrix_trail = value

    @Slot(str)
    def set_matrix_charset(self, name: str) -> None:
        self._settings.matrix_charset = name

    @Slot(str)
    def set_mosaic_symbol_set(self, name: str) -> None:
        self._settings.mosaic_symbol_set = name

    def current_settings(self) -> RenderSettings:
        """Read-only snapshot of the live settings object. Only safe to
        call after this worker's thread has been stopped and joined
        (e.g. during shutdown, for persistence) - while the thread is
        running, these attributes are only meant to be touched from
        inside the worker's own thread via the slots above.
        """
        return self._settings


class PipelineThread:
    """Owns the QThread + PipelineWorker pair, hiding moveToThread()
    boilerplate from main_window.py."""

    def __init__(self, settings: RenderSettings):
        self.thread = QThread()
        self.worker = PipelineWorker(settings)
        self.worker.moveToThread(self.thread)
        self.thread.started.connect(self.worker.start)

    def start(self) -> None:
        self.thread.start()

    def stop(self) -> None:
        # self.worker lives in a different (already-running) thread by
        # this point, so we must not call worker.stop() directly - a
        # plain Python method call would run synchronously on *this*
        # (GUI) thread and touch the worker's QTimer/camera from the
        # wrong thread. QMetaObject.invokeMethod with a queued
        # connection hands it to the worker's own thread safely.
        QMetaObject.invokeMethod(self.worker, "stop", Qt.QueuedConnection)
        self.thread.quit()
        self.thread.wait(2000)