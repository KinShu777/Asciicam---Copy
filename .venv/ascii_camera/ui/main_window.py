"""
Top-level window. Its only job is wiring: instantiate the display
widget, control panel, and pipeline thread, then connect their signals
together. No image processing or rendering logic lives here - the
snapshot/recording path helpers live in core/capture_export.py, and
settings persistence in core/settings_store.py.
"""

from __future__ import annotations

from PySide6.QtCore import Qt, QTimer
from PySide6.QtGui import QKeySequence, QShortcut
from PySide6.QtWidgets import QHBoxLayout, QMainWindow, QWidget

from core.camera import list_available_cameras
from core.capture_export import RecordingSession, snapshot_paths
from core.pipeline import PipelineThread
from core.settings_store import load_settings, save_settings
from ui.ascii_display import AsciiDisplayWidget
from ui.control_panel import STYLESHEET, ControlPanel, point_size_to_detail

# How often recorded frames are captured while "Recording" is active.
# Deliberately independent of the live preview's own frame rate -
# recording at the full preview rate would produce far more frames
# than useful and hammer the disk.
RECORD_INTERVAL_MS = 100  # 10 fps


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("ASCII Camera")
        self.resize(1440, 900)
        self.setStyleSheet(STYLESHEET)

        camera_indices = list_available_cameras()
        settings = load_settings()
        if settings.camera_index not in camera_indices:
            settings.camera_index = camera_indices[0]

        self.display = AsciiDisplayWidget()
        self.panel = ControlPanel(camera_indices, initial=settings)

        central = QWidget()
        layout = QHBoxLayout(central)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)
        layout.addWidget(self.display, stretch=1)
        layout.addWidget(self.panel)
        self.setCentralWidget(central)

        self.pipeline = PipelineThread(settings)

        self._recorder: RecordingSession | None = None
        self._record_timer = QTimer(self)
        self._record_timer.setInterval(RECORD_INTERVAL_MS)
        self._record_timer.timeout.connect(self._capture_record_frame)

        self._wire_signals()

        # Re-broadcast the panel's initial values now that the wiring
        # above actually connects them to somewhere. This happens
        # before pipeline.start(), so these are still plain,
        # same-thread calls - safe even though the eventual receivers
        # (worker slots) live on what will become a background thread.
        self.panel.emit_initial_state()

        QShortcut(QKeySequence(Qt.Key_F11), self, activated=self.toggle_fullscreen)
        QShortcut(QKeySequence(Qt.Key_Escape), self, activated=self._exit_fullscreen)
        QShortcut(QKeySequence(Qt.Key_F9), self, activated=self._on_snapshot_requested)
        QShortcut(
            QKeySequence(Qt.Key_F10), self,
            activated=lambda: self.panel.record_button.toggle(),
        )

        # Defer starting the capture thread until right after this
        # window has been shown and laid out at least once, so the
        # display widget's first real resizeEvent (with true window
        # dimensions) reaches the pipeline before any frames do,
        # instead of racing it with 1280x720 placeholder values.
        QTimer.singleShot(0, self.pipeline.start)

    # -- wiring --------------------------------------------------------

    def _wire_signals(self) -> None:
        d, p, w = self.display, self.panel, self.pipeline.worker

        # display -> pipeline (font metrics / available area)
        d.font_metrics_changed.connect(w.set_font_metrics)
        d.display_area_changed.connect(w.set_display_area)

        # control panel -> display (font size) and -> pipeline (everything else)
        p.detail_changed.connect(d.set_font_point_size)
        p.detail_changed.connect(w.set_font_point_size)
        p.contrast_changed.connect(w.set_contrast)
        p.brightness_changed.connect(w.set_brightness)
        p.gamma_changed.connect(w.set_gamma)
        p.charset_changed.connect(w.set_charset)
        p.custom_charset_changed.connect(w.set_custom_charset)
        p.camera_changed.connect(w.set_camera_index)
        p.color_mode_changed.connect(w.set_color_mode)
        p.smoothing_changed.connect(w.set_smoothing)
        p.adaptive_detail_changed.connect(w.set_adaptive_detail)
        p.fullscreen_toggled.connect(self.toggle_fullscreen)
        p.snapshot_requested.connect(self._on_snapshot_requested)
        p.record_toggled.connect(self._on_record_toggled)
        p.color_changed.connect(d.set_foreground_color)
        p.mirror_changed.connect(w.set_mirror)

        # visual mode + per-mode settings
        p.visual_mode_changed.connect(w.set_visual_mode)
        p.braille_threshold_changed.connect(w.set_braille_threshold)
        p.braille_invert_changed.connect(w.set_braille_invert)
        p.edge_method_changed.connect(w.set_edge_method)
        p.edge_threshold_changed.connect(w.set_edge_threshold)
        p.edge_strength_changed.connect(w.set_edge_strength)
        p.halftone_style_changed.connect(w.set_halftone_style)
        p.halftone_density_changed.connect(w.set_halftone_density)
        p.dither_pattern_changed.connect(w.set_dither_pattern)
        p.dither_charset_changed.connect(w.set_dither_charset)
        p.particle_density_changed.connect(w.set_particle_density)
        p.particle_size_changed.connect(w.set_particle_size)
        p.particle_motion_changed.connect(w.set_particle_motion)
        p.particle_edge_attraction_changed.connect(w.set_particle_edge_attraction)
        p.matrix_density_changed.connect(w.set_matrix_density)
        p.matrix_speed_changed.connect(w.set_matrix_speed)
        p.matrix_trail_changed.connect(w.set_matrix_trail)
        p.matrix_charset_changed.connect(w.set_matrix_charset)
        p.mosaic_symbol_set_changed.connect(w.set_mosaic_symbol_set)

        # pipeline -> display / control panel (results)
        w.ascii_ready.connect(self._on_ascii_ready)
        w.fps_updated.connect(p.update_fps)
        w.error.connect(self._on_pipeline_error)
        w.adaptive_detail_suggested.connect(self._on_adaptive_detail_suggested)

    def _on_ascii_ready(self, text: str, cols: int, rows: int, color_grid, bg_color_grid) -> None:
        self.display.set_ascii_frame(text, cols, rows, color_grid, bg_color_grid)
        self.panel.update_grid(cols, rows)

    def _on_pipeline_error(self, message: str) -> None:
        self.panel.fps_label.setText(f"FPS: -- ({message})")

    def _on_adaptive_detail_suggested(self, new_point_size: int) -> None:
        # The worker already lowered its own detail level; this just
        # makes the slider (and, via the normal signal chain, the
        # display's font) visually catch up to match.
        self.panel.set_detail_percent(point_size_to_detail(new_point_size))
        self.panel.show_status("Detail auto-reduced to keep FPS smooth")

    # -- snapshot / recording ------------------------------------------------

    def _on_snapshot_requested(self) -> None:
        png_path, txt_path = snapshot_paths()
        self.display.grab().save(str(png_path))
        txt_path.write_text(self.display.current_frame_text(), encoding="utf-8")
        self.panel.show_status(f"Saved snapshot: {png_path.name}")

    def _on_record_toggled(self, active: bool) -> None:
        if active:
            self._recorder = RecordingSession.start_new()
            self._record_timer.start()
            self.panel.show_status(f"Recording to {self._recorder.directory}")
        else:
            self._record_timer.stop()
            if self._recorder is not None:
                self.panel.show_status(
                    f"Saved {self._recorder.frame_count} frames to "
                    f"{self._recorder.directory}"
                )
            self._recorder = None

    def _capture_record_frame(self) -> None:
        if self._recorder is None:
            return
        path = self._recorder.next_frame_path()
        self.display.grab().save(str(path))

    # -- fullscreen ------------------------------------------------------

    def toggle_fullscreen(self) -> None:
        if self.isFullScreen():
            self._exit_fullscreen()
        else:
            self.panel.hide()
            self.showFullScreen()

    def _exit_fullscreen(self) -> None:
        if self.isFullScreen():
            self.showNormal()
            self.panel.show()

    # -- shutdown ------------------------------------------------------

    def closeEvent(self, event) -> None:
        self._record_timer.stop()
        # Stop and join the pipeline thread *before* reading its
        # settings back out - current_settings() is only safe to call
        # once the worker's thread is no longer running.
        self.pipeline.stop()
        save_settings(self.pipeline.worker.current_settings())
        super().closeEvent(event)