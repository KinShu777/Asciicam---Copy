"""
The control panel: every live-tunable parameter the user can touch,
laid out as a clean sidebar. Deliberately has no idea how the ASCII
renderer or camera pipeline work - it only emits signals with plain
values, which main_window.py wires up to the pipeline thread.

The Visual Mode section uses a QStackedWidget so only the settings
relevant to the active mode are ever visible - see _build_mode_pages().
"""

from __future__ import annotations

from PySide6.QtCore import QSize, Qt, Signal
from PySide6.QtGui import QColor, QIcon, QPixmap
from PySide6.QtWidgets import (
    QCheckBox,
    QColorDialog,
    QComboBox,
    QFrame,
    QLabel,
    QLineEdit,
    QPushButton,
    QScrollArea,
    QSlider,
    QStackedWidget,
    QVBoxLayout,
    QWidget,
)

from core.config import (
    CHARACTER_SETS,
    DEFAULT_CUSTOM_CHARSET,
    DITHER_CHARSETS,
    HALFTONE_STYLES,
    MATRIX_CHARSETS,
    MOSAIC_SYMBOL_SETS,
    RenderSettings,
    VisualMode,
)

# Detail is exposed to the user as an abstract 0-100 slider and mapped
# internally to a font point size range. Smaller font = more
# characters fit on screen = more detail.
MIN_FONT_PT = 4
MAX_FONT_PT = 22

# Preset glyph colors offered in the "Text Color" dropdown. "Custom…"
# always stays last and opens a QColorDialog instead of applying a
# fixed value.
COLOR_PRESETS: list[tuple[str, str]] = [
    ("Phosphor Green", "#5be37d"),
    ("Amber", "#ffb454"),
    ("Ice Blue", "#7ad7ff"),
    ("Crimson", "#ff6b6b"),
    ("Violet", "#c792ea"),
    ("Snow White", "#f2f5f7"),
]


def detail_to_point_size(detail_percent: int) -> int:
    """detail_percent: 0 (low detail) .. 100 (high detail)."""
    span = MAX_FONT_PT - MIN_FONT_PT
    return round(MAX_FONT_PT - (detail_percent / 100.0) * span)


def point_size_to_detail(point_size: int) -> int:
    """Inverse of detail_to_point_size, used when the pipeline's
    adaptive-detail feature changes the font size on its own and the
    slider needs to visually reflect that."""
    span = MAX_FONT_PT - MIN_FONT_PT
    if span <= 0:
        return 100
    pct = (MAX_FONT_PT - point_size) / span * 100.0
    return int(min(max(round(pct), 0), 100))


def _swatch_icon(hex_color: str) -> QIcon:
    pixmap = QPixmap(14, 14)
    pixmap.fill(QColor(hex_color))
    return QIcon(pixmap)


class _Section(QFrame):
    """A labeled group of controls, styled as a subtle card."""

    def __init__(self, title: str, parent=None):
        super().__init__(parent)
        self.setObjectName("section")
        self._layout = QVBoxLayout(self)
        self._layout.setContentsMargins(14, 12, 14, 14)
        self._layout.setSpacing(8)

        if title:
            label = QLabel(title.upper())
            label.setObjectName("sectionTitle")
            self._layout.addWidget(label)

    def add(self, widget: QWidget) -> None:
        self._layout.addWidget(widget)


class _SliderRow(QWidget):
    """A label + slider + live value readout, the pattern repeated by
    almost every numeric control in this panel. Bundled into one
    widget so mode-specific pages don't have to hand-roll it nine
    times over."""

    changed = Signal(float)  # always emits the TRANSFORMED value

    def __init__(
        self,
        label: str,
        minimum: int,
        maximum: int,
        initial: int,
        value_transform=lambda v: v,
        text_format: str = "{:.2f}",
        parent=None,
    ):
        super().__init__(parent)
        self._transform = value_transform
        self._format = text_format

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(4)
        layout.addWidget(QLabel(label))

        self.slider = QSlider(Qt.Horizontal)
        self.slider.setRange(minimum, maximum)
        self.slider.setValue(initial)
        self.slider.valueChanged.connect(self._on_value_changed)
        layout.addWidget(self.slider)

        self.value_label = QLabel()
        layout.addWidget(self.value_label)
        self._on_value_changed(initial)

    def _on_value_changed(self, raw: int) -> None:
        value = self._transform(raw)
        self.value_label.setText(self._format.format(value))
        self.changed.emit(value)

    def set_raw_value(self, raw: int) -> None:
        self.slider.setValue(raw)


class ControlPanel(QWidget):
    detail_changed = Signal(int)        # font point size, already mapped
    contrast_changed = Signal(float)
    brightness_changed = Signal(int)
    gamma_changed = Signal(float)
    charset_changed = Signal(str, bool)  # name, invert
    custom_charset_changed = Signal(str)
    camera_changed = Signal(int)
    fullscreen_toggled = Signal()

    color_mode_changed = Signal(bool)
    smoothing_changed = Signal(float)
    adaptive_detail_changed = Signal(bool)
    color_changed = Signal(str)   # "#rrggbb" glyph color
    mirror_changed = Signal(bool)

    snapshot_requested = Signal()
    record_toggled = Signal(bool)

    visual_mode_changed = Signal(str)
    braille_threshold_changed = Signal(int)
    braille_invert_changed = Signal(bool)
    edge_method_changed = Signal(str)
    edge_threshold_changed = Signal(int)
    edge_strength_changed = Signal(int)
    halftone_style_changed = Signal(str)
    halftone_density_changed = Signal(float)
    dither_pattern_changed = Signal(str)
    dither_charset_changed = Signal(str)
    particle_density_changed = Signal(float)
    particle_size_changed = Signal(float)
    particle_motion_changed = Signal(float)
    particle_edge_attraction_changed = Signal(float)
    matrix_density_changed = Signal(float)
    matrix_speed_changed = Signal(float)
    matrix_trail_changed = Signal(int)
    matrix_charset_changed = Signal(str)
    mosaic_symbol_set_changed = Signal(str)

    def __init__(self, camera_indices: list[int], initial: RenderSettings, parent=None):
        super().__init__(parent)
        self.setObjectName("controlPanel")
        self.setFixedWidth(320)
        self._initial = initial

        # The panel keeps growing new sections over time, and a plain
        # QVBoxLayout on a fixed-width sidebar has no way to overflow
        # gracefully - once content is taller than the window, Qt just
        # compresses every widget to fit, which is what produced
        # overlapping/garbled labels and blank buttons in earlier
        # builds. A QScrollArea gives the content its natural height
        # and scrolls instead of squashing anything.
        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)

        scroll = QScrollArea()
        scroll.setObjectName("controlScroll")
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.NoFrame)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        scroll.setVerticalScrollBarPolicy(Qt.ScrollBarAsNeeded)
        outer.addWidget(scroll)

        content = QWidget()
        content.setObjectName("controlContent")
        scroll.setWidget(content)

        root = QVBoxLayout(content)
        root.setContentsMargins(16, 20, 16, 16)
        root.setSpacing(14)

        title = QLabel("ASCII CAMERA")
        title.setObjectName("appTitle")
        root.addWidget(title)

        subtitle = QLabel("real-time visualizer")
        subtitle.setObjectName("appSubtitle")
        root.addWidget(subtitle)

        self._build_camera_section(root, camera_indices, initial)
        self._build_detail_section(root, initial)
        self._build_mode_section(root, initial)
        self._build_look_section(root, initial)
        self._build_image_section(root, initial)
        self._build_capture_section(root)

        self.status_label = QLabel("")
        self.status_label.setObjectName("statusLabel")
        self.status_label.setWordWrap(True)
        root.addWidget(self.status_label)

        root.addStretch(1)

        self.fps_label = QLabel("FPS: --")
        self.fps_label.setObjectName("fpsLabel")
        self.grid_label = QLabel("Grid: -- x --")
        self.grid_label.setObjectName("gridLabel")
        root.addWidget(self.fps_label)
        root.addWidget(self.grid_label)

    # -- section builders ------------------------------------------------

    def _build_camera_section(self, root, camera_indices, initial) -> None:
        cam_section = _Section("Camera")
        self.camera_combo = QComboBox()
        for idx in camera_indices:
            self.camera_combo.addItem(f"Camera {idx}", idx)
        start_cam_index = self.camera_combo.findData(initial.camera_index)
        if start_cam_index >= 0:
            self.camera_combo.setCurrentIndex(start_cam_index)
        self.camera_combo.currentIndexChanged.connect(
            lambda i: self.camera_changed.emit(self.camera_combo.itemData(i))
        )
        cam_section.add(self.camera_combo)

        self.mirror_checkbox = QCheckBox("Mirror (flip horizontally)")
        self.mirror_checkbox.setChecked(initial.mirror)
        self.mirror_checkbox.toggled.connect(self.mirror_changed.emit)
        cam_section.add(self.mirror_checkbox)

        root.addWidget(cam_section)

    def _build_detail_section(self, root, initial) -> None:
        detail_section = _Section("Detail")
        self.detail_value_label = QLabel()
        self.detail_slider = QSlider(Qt.Horizontal)
        self.detail_slider.setRange(0, 100)
        self.detail_slider.setValue(point_size_to_detail(initial.font_point_size))
        self.detail_slider.valueChanged.connect(self._on_detail_changed)
        detail_section.add(self.detail_slider)
        detail_section.add(self.detail_value_label)

        self.adaptive_checkbox = QCheckBox("Auto-reduce detail if FPS drops")
        self.adaptive_checkbox.setChecked(initial.adaptive_detail)
        self.adaptive_checkbox.toggled.connect(self.adaptive_detail_changed.emit)
        detail_section.add(self.adaptive_checkbox)

        root.addWidget(detail_section)
        self._on_detail_changed(self.detail_slider.value())

    def _build_mode_section(self, root, initial) -> None:
        mode_section = _Section("Visual Mode")
        self.mode_combo = QComboBox()
        for mode in VisualMode:
            self.mode_combo.addItem(mode.value)
        self.mode_combo.setCurrentText(initial.visual_mode)
        self.mode_combo.currentTextChanged.connect(self._on_mode_changed)
        mode_section.add(self.mode_combo)

        self.mode_stack = QStackedWidget()
        self._mode_pages: dict[str, int] = {}
        for mode in VisualMode:
            page = self._build_mode_page(mode.value, initial)
            self._mode_pages[mode.value] = self.mode_stack.addWidget(page)
        self.mode_stack.setCurrentIndex(self._mode_pages.get(initial.visual_mode, 0))
        mode_section.add(self.mode_stack)

        root.addWidget(mode_section)

    def _build_mode_page(self, mode_name: str, initial) -> QWidget:
        page = QWidget()
        layout = QVBoxLayout(page)
        layout.setContentsMargins(0, 4, 0, 0)
        layout.setSpacing(8)

        if mode_name == VisualMode.ASCII.value:
            self.style_combo = QComboBox()
            for name in CHARACTER_SETS:
                self.style_combo.addItem(name)
            self.style_combo.addItem("Custom")
            self.style_combo.setCurrentText(initial.charset)
            self.style_combo.currentTextChanged.connect(self._on_style_changed)
            layout.addWidget(QLabel("Character Style"))
            layout.addWidget(self.style_combo)

            self.custom_charset_edit = QLineEdit(initial.custom_charset or DEFAULT_CUSTOM_CHARSET)
            self.custom_charset_edit.setPlaceholderText("dark -> light, e.g.  .:-=+*#%@")
            self.custom_charset_edit.setVisible(self.style_combo.currentText() == "Custom")
            self.custom_charset_edit.textChanged.connect(self._on_custom_charset_changed)
            layout.addWidget(self.custom_charset_edit)

        elif mode_name == VisualMode.BRAILLE.value:
            self.braille_threshold_row = _SliderRow(
                "Threshold", 0, 255, initial.braille_threshold, text_format="{:.0f}"
            )
            self.braille_threshold_row.changed.connect(
                lambda v: self.braille_threshold_changed.emit(int(v))
            )
            layout.addWidget(self.braille_threshold_row)

            self.braille_invert_checkbox = QCheckBox("Invert")
            self.braille_invert_checkbox.setChecked(initial.braille_invert)
            self.braille_invert_checkbox.toggled.connect(self.braille_invert_changed.emit)
            layout.addWidget(self.braille_invert_checkbox)

        elif mode_name == VisualMode.HALF_BLOCK.value:
            note = QLabel(
                "Doubles vertical resolution using half-block glyphs. "
                "Turn on Color mode below for true independent top/bottom colors."
            )
            note.setWordWrap(True)
            layout.addWidget(note)

        elif mode_name == VisualMode.EDGE_SKETCH.value:
            self.edge_method_combo = QComboBox()
            self.edge_method_combo.addItems(["Sobel", "Canny", "Laplacian"])
            self.edge_method_combo.setCurrentText(initial.edge_method)
            self.edge_method_combo.currentTextChanged.connect(self.edge_method_changed.emit)
            layout.addWidget(QLabel("Edge Method"))
            layout.addWidget(self.edge_method_combo)

            self.edge_threshold_row = _SliderRow(
                "Edge Threshold", 0, 255, initial.edge_threshold, text_format="{:.0f}"
            )
            self.edge_threshold_row.changed.connect(
                lambda v: self.edge_threshold_changed.emit(int(v))
            )
            layout.addWidget(self.edge_threshold_row)

            self.edge_strength_row = _SliderRow(
                "Strong-Edge Threshold", 0, 255, initial.edge_strength, text_format="{:.0f}"
            )
            self.edge_strength_row.changed.connect(
                lambda v: self.edge_strength_changed.emit(int(v))
            )
            layout.addWidget(self.edge_strength_row)

        elif mode_name == VisualMode.HALFTONE.value:
            self.halftone_style_combo = QComboBox()
            self.halftone_style_combo.addItems(list(HALFTONE_STYLES.keys()))
            self.halftone_style_combo.setCurrentText(initial.halftone_style)
            self.halftone_style_combo.currentTextChanged.connect(self.halftone_style_changed.emit)
            layout.addWidget(QLabel("Dot Style"))
            layout.addWidget(self.halftone_style_combo)

            self.halftone_density_row = _SliderRow(
                "Density", 20, 300, round(initial.halftone_density * 100),
                value_transform=lambda v: v / 100.0, text_format="{:.2f}x",
            )
            self.halftone_density_row.changed.connect(self.halftone_density_changed.emit)
            layout.addWidget(self.halftone_density_row)

        elif mode_name == VisualMode.DITHER.value:
            self.dither_pattern_combo = QComboBox()
            self.dither_pattern_combo.addItems(["2x2", "4x4", "8x8"])
            self.dither_pattern_combo.setCurrentText(initial.dither_pattern)
            self.dither_pattern_combo.currentTextChanged.connect(self.dither_pattern_changed.emit)
            layout.addWidget(QLabel("Bayer Pattern"))
            layout.addWidget(self.dither_pattern_combo)

            self.dither_charset_combo = QComboBox()
            self.dither_charset_combo.addItems(list(DITHER_CHARSETS.keys()))
            self.dither_charset_combo.setCurrentText(initial.dither_charset)
            self.dither_charset_combo.currentTextChanged.connect(self.dither_charset_changed.emit)
            layout.addWidget(QLabel("Palette"))
            layout.addWidget(self.dither_charset_combo)

        elif mode_name == VisualMode.PARTICLES.value:
            self.particle_density_row = _SliderRow(
                "Density", 5, 100, round(initial.particle_density * 100),
                value_transform=lambda v: v / 100.0, text_format="{:.0%}",
            )
            self.particle_density_row.changed.connect(self.particle_density_changed.emit)
            layout.addWidget(self.particle_density_row)

            self.particle_size_row = _SliderRow(
                "Size", 20, 200, round(initial.particle_size * 100),
                value_transform=lambda v: v / 100.0, text_format="{:.2f}x",
            )
            self.particle_size_row.changed.connect(self.particle_size_changed.emit)
            layout.addWidget(self.particle_size_row)

            self.particle_motion_row = _SliderRow(
                "Motion", 10, 300, round(initial.particle_motion * 100),
                value_transform=lambda v: v / 100.0, text_format="{:.2f}x",
            )
            self.particle_motion_row.changed.connect(self.particle_motion_changed.emit)
            layout.addWidget(self.particle_motion_row)

            self.particle_edge_row = _SliderRow(
                "Edge Attraction", 0, 100, round(initial.particle_edge_attraction * 100),
                value_transform=lambda v: v / 100.0, text_format="{:.0%}",
            )
            self.particle_edge_row.changed.connect(self.particle_edge_attraction_changed.emit)
            layout.addWidget(self.particle_edge_row)

        elif mode_name == VisualMode.MATRIX.value:
            self.matrix_density_row = _SliderRow(
                "Density", 5, 100, round(initial.matrix_density * 100),
                value_transform=lambda v: v / 100.0, text_format="{:.0%}",
            )
            self.matrix_density_row.changed.connect(self.matrix_density_changed.emit)
            layout.addWidget(self.matrix_density_row)

            self.matrix_speed_row = _SliderRow(
                "Fall Speed", 20, 300, round(initial.matrix_speed * 100),
                value_transform=lambda v: v / 100.0, text_format="{:.2f}x",
            )
            self.matrix_speed_row.changed.connect(self.matrix_speed_changed.emit)
            layout.addWidget(self.matrix_speed_row)

            self.matrix_trail_row = _SliderRow(
                "Trail Length", 2, 30, initial.matrix_trail, text_format="{:.0f}"
            )
            self.matrix_trail_row.changed.connect(lambda v: self.matrix_trail_changed.emit(int(v)))
            layout.addWidget(self.matrix_trail_row)

            self.matrix_charset_combo = QComboBox()
            self.matrix_charset_combo.addItems(list(MATRIX_CHARSETS.keys()))
            self.matrix_charset_combo.setCurrentText(initial.matrix_charset)
            self.matrix_charset_combo.currentTextChanged.connect(self.matrix_charset_changed.emit)
            layout.addWidget(QLabel("Character Set"))
            layout.addWidget(self.matrix_charset_combo)

        elif mode_name == VisualMode.MOSAIC.value:
            self.mosaic_symbol_combo = QComboBox()
            self.mosaic_symbol_combo.addItems(list(MOSAIC_SYMBOL_SETS.keys()))
            self.mosaic_symbol_combo.setCurrentText(initial.mosaic_symbol_set)
            self.mosaic_symbol_combo.currentTextChanged.connect(self.mosaic_symbol_set_changed.emit)
            layout.addWidget(QLabel("Symbol Set"))
            layout.addWidget(self.mosaic_symbol_combo)

        layout.addStretch(1)
        return page

    def _build_look_section(self, root, initial) -> None:
        look_section = _Section("Look")
        self.color_checkbox = QCheckBox("Color mode")
        self.color_checkbox.setChecked(initial.color_mode)
        self.color_checkbox.toggled.connect(self.color_mode_changed.emit)
        look_section.add(self.color_checkbox)

        self._custom_item_index: int | None = None
        self._fg_color = initial.fg_color

        look_section.add(QLabel("Text Color (used when Color mode is off)"))
        self.color_combo = QComboBox()
        self.color_combo.setIconSize(QSize(14, 14))
        for name, hex_color in COLOR_PRESETS:
            self.color_combo.addItem(_swatch_icon(hex_color), name, hex_color)
        self.color_combo.addItem("Custom…", None)
        self.color_combo.setCurrentIndex(self._index_for_color(initial.fg_color))
        self.color_combo.setEnabled(not initial.color_mode)
        self.color_combo.currentIndexChanged.connect(self._on_color_combo_changed)
        look_section.add(self.color_combo)
        # Text color only affects monochrome rendering - while camera
        # color mode is on, per-cell colors take over completely, so
        # disable the control rather than leave it silently ignored.
        self.color_checkbox.toggled.connect(lambda checked: self.color_combo.setEnabled(not checked))

        self.smoothing_label = QLabel()
        self.smoothing_slider = QSlider(Qt.Horizontal)
        self.smoothing_slider.setRange(0, 90)
        self.smoothing_slider.setValue(round(initial.smoothing * 100))
        self.smoothing_slider.valueChanged.connect(self._on_smoothing_changed)
        look_section.add(QLabel("Smoothing"))
        look_section.add(self.smoothing_slider)
        look_section.add(self.smoothing_label)
        self._on_smoothing_changed(self.smoothing_slider.value())

        root.addWidget(look_section)

    def _build_image_section(self, root, initial) -> None:
        enhance_section = _Section("Image")
        self.contrast_label = QLabel()
        self.contrast_slider = QSlider(Qt.Horizontal)
        self.contrast_slider.setRange(50, 300)   # -> 0.5x .. 3.0x
        self.contrast_slider.setValue(round(initial.contrast * 100))
        self.contrast_slider.valueChanged.connect(self._on_contrast_changed)
        enhance_section.add(QLabel("Contrast"))
        enhance_section.add(self.contrast_slider)
        enhance_section.add(self.contrast_label)
        self._on_contrast_changed(self.contrast_slider.value())

        self.brightness_label = QLabel()
        self.brightness_slider = QSlider(Qt.Horizontal)
        self.brightness_slider.setRange(-100, 100)
        self.brightness_slider.setValue(initial.brightness)
        self.brightness_slider.valueChanged.connect(self._on_brightness_changed)
        enhance_section.add(QLabel("Brightness"))
        enhance_section.add(self.brightness_slider)
        enhance_section.add(self.brightness_label)
        self._on_brightness_changed(self.brightness_slider.value())

        self.gamma_label = QLabel()
        self.gamma_slider = QSlider(Qt.Horizontal)
        self.gamma_slider.setRange(20, 300)      # -> 0.2 .. 3.0
        self.gamma_slider.setValue(round(initial.gamma * 100))
        self.gamma_slider.valueChanged.connect(self._on_gamma_changed)
        enhance_section.add(QLabel("Gamma"))
        enhance_section.add(self.gamma_slider)
        enhance_section.add(self.gamma_label)
        self._on_gamma_changed(self.gamma_slider.value())

        root.addWidget(enhance_section)

    def _build_capture_section(self, root) -> None:
        display_section = _Section("Display && Capture")
        self.fullscreen_button = QPushButton("Toggle Fullscreen  (F11)")
        self.fullscreen_button.clicked.connect(self.fullscreen_toggled.emit)
        display_section.add(self.fullscreen_button)

        self.snapshot_button = QPushButton("Save Snapshot  (F9)")
        self.snapshot_button.clicked.connect(self.snapshot_requested.emit)
        display_section.add(self.snapshot_button)

        self.record_button = QPushButton("Start Recording  (F10)")
        self.record_button.setCheckable(True)
        self.record_button.toggled.connect(self._on_record_toggled)
        display_section.add(self.record_button)

        root.addWidget(display_section)

    # -- mode / color combo handlers ------------------------------------

    def _on_mode_changed(self, mode_name: str) -> None:
        self.mode_stack.setCurrentIndex(self._mode_pages.get(mode_name, 0))
        self.visual_mode_changed.emit(mode_name)

    def _index_for_color(self, hex_color: str) -> int:
        """Find (or create) the combo index representing hex_color.
        Presets match by value; anything else gets inserted as a
        single "Custom (#rrggbb)" slot just before the "Custom…"
        trigger entry, replacing any previous custom slot so the list
        doesn't grow unbounded as the user picks different colors.
        """
        for i, (_, val) in enumerate(COLOR_PRESETS):
            if val.lower() == hex_color.lower():
                return i
        return self._set_custom_color_item(hex_color)

    def _set_custom_color_item(self, hex_color: str) -> int:
        label = f"Custom ({hex_color})"
        insert_at = (
            len(COLOR_PRESETS) if self._custom_item_index is None else self._custom_item_index
        )
        if self._custom_item_index is not None:
            self.color_combo.removeItem(self._custom_item_index)
        self.color_combo.insertItem(insert_at, _swatch_icon(hex_color), label, hex_color)
        self._custom_item_index = insert_at
        return insert_at

    def _on_color_combo_changed(self, index: int) -> None:
        data = self.color_combo.itemData(index)
        if data is None:
            # "Custom…" trigger selected - open a real color picker
            # instead of applying a value directly.
            chosen = QColorDialog.getColor(QColor(self._fg_color), self, "Choose Text Color")
            if chosen.isValid():
                hex_color = chosen.name()
                new_index = self._set_custom_color_item(hex_color)
                self.color_combo.blockSignals(True)
                self.color_combo.setCurrentIndex(new_index)
                self.color_combo.blockSignals(False)
                self._fg_color = hex_color
                self.color_changed.emit(hex_color)
            else:
                # Cancelled - snap the combo back to whatever color is
                # actually still active, rather than leaving it on
                # "Custom…" with no color behind it.
                self.color_combo.blockSignals(True)
                self.color_combo.setCurrentIndex(self._index_for_color(self._fg_color))
                self.color_combo.blockSignals(False)
            return

        self._fg_color = data
        self.color_changed.emit(data)

    # -- slot handlers that translate raw slider ints into real units ------

    def _on_detail_changed(self, value: int) -> None:
        pt = detail_to_point_size(value)
        self.detail_value_label.setText(f"{value}%  ({pt}pt font)")
        self.detail_changed.emit(pt)

    def _on_style_changed(self, name: str) -> None:
        self.custom_charset_edit.setVisible(name == "Custom")
        self.charset_changed.emit(name, False)

    def _on_custom_charset_changed(self, text: str) -> None:
        self.custom_charset_changed.emit(text)
        if self.style_combo.currentText() == "Custom":
            self.charset_changed.emit("Custom", False)

    def _on_smoothing_changed(self, value: int) -> None:
        amount = value / 100.0
        self.smoothing_label.setText("Off" if value == 0 else f"{value}%")
        self.smoothing_changed.emit(amount)

    def _on_contrast_changed(self, value: int) -> None:
        factor = value / 100.0
        self.contrast_label.setText(f"{factor:.2f}x")
        self.contrast_changed.emit(factor)

    def _on_brightness_changed(self, value: int) -> None:
        self.brightness_label.setText(f"{value:+d}")
        self.brightness_changed.emit(value)

    def _on_gamma_changed(self, value: int) -> None:
        gamma = value / 100.0
        self.gamma_label.setText(f"{gamma:.2f}")
        self.gamma_changed.emit(gamma)

    def _on_record_toggled(self, checked: bool) -> None:
        self.record_button.setText("Stop Recording  (F10)" if checked else "Start Recording  (F10)")
        self.record_toggled.emit(checked)

    # -- external updates ---------------------------------------------------

    def emit_initial_state(self) -> None:
        """Re-broadcast every current control value. Called once by
        MainWindow right after wiring signals, since the values set
        during __init__ (before any connections existed) were never
        actually delivered anywhere.
        """
        self._on_detail_changed(self.detail_slider.value())
        self._on_contrast_changed(self.contrast_slider.value())
        self._on_brightness_changed(self.brightness_slider.value())
        self._on_gamma_changed(self.gamma_slider.value())
        self._on_smoothing_changed(self.smoothing_slider.value())
        self.custom_charset_changed.emit(self.custom_charset_edit.text())
        self.charset_changed.emit(self.style_combo.currentText(), False)
        self.camera_changed.emit(self.camera_combo.currentData())
        self.color_mode_changed.emit(self.color_checkbox.isChecked())
        self.adaptive_detail_changed.emit(self.adaptive_checkbox.isChecked())
        self.color_changed.emit(self._fg_color)
        self.mirror_changed.emit(self.mirror_checkbox.isChecked())

        self.visual_mode_changed.emit(self.mode_combo.currentText())
        self.braille_threshold_changed.emit(self.braille_threshold_row.slider.value())
        self.braille_invert_changed.emit(self.braille_invert_checkbox.isChecked())
        self.edge_method_changed.emit(self.edge_method_combo.currentText())
        self.edge_threshold_changed.emit(self.edge_threshold_row.slider.value())
        self.edge_strength_changed.emit(self.edge_strength_row.slider.value())
        self.halftone_style_changed.emit(self.halftone_style_combo.currentText())
        self.halftone_density_row.changed.emit(self.halftone_density_row.slider.value() / 100.0)
        self.dither_pattern_changed.emit(self.dither_pattern_combo.currentText())
        self.dither_charset_changed.emit(self.dither_charset_combo.currentText())
        self.particle_density_row.changed.emit(self.particle_density_row.slider.value() / 100.0)
        self.particle_size_row.changed.emit(self.particle_size_row.slider.value() / 100.0)
        self.particle_motion_row.changed.emit(self.particle_motion_row.slider.value() / 100.0)
        self.particle_edge_row.changed.emit(self.particle_edge_row.slider.value() / 100.0)
        self.matrix_density_row.changed.emit(self.matrix_density_row.slider.value() / 100.0)
        self.matrix_speed_row.changed.emit(self.matrix_speed_row.slider.value() / 100.0)
        self.matrix_trail_changed.emit(self.matrix_trail_row.slider.value())
        self.matrix_charset_changed.emit(self.matrix_charset_combo.currentText())
        self.mosaic_symbol_set_changed.emit(self.mosaic_symbol_combo.currentText())

    def set_detail_percent(self, value: int) -> None:
        """Used by the adaptive-detail feature to move the slider to
        reflect a font-size change the pipeline made on its own."""
        self.detail_slider.blockSignals(True)
        self.detail_slider.setValue(value)
        self.detail_slider.blockSignals(False)
        self._on_detail_changed(value)

    def current_settings_snapshot(self) -> dict:
        """Everything needed to persist the panel's current state."""
        return dict(
            font_point_size=detail_to_point_size(self.detail_slider.value()),
            contrast=self.contrast_slider.value() / 100.0,
            brightness=self.brightness_slider.value(),
            gamma=self.gamma_slider.value() / 100.0,
            charset=self.style_combo.currentText(),
            custom_charset=self.custom_charset_edit.text(),
            camera_index=self.camera_combo.currentData(),
            color_mode=self.color_checkbox.isChecked(),
            smoothing=self.smoothing_slider.value() / 100.0,
            adaptive_detail=self.adaptive_checkbox.isChecked(),
            fg_color=self._fg_color,
            mirror=self.mirror_checkbox.isChecked(),
            visual_mode=self.mode_combo.currentText(),
            braille_threshold=self.braille_threshold_row.slider.value(),
            braille_invert=self.braille_invert_checkbox.isChecked(),
            edge_method=self.edge_method_combo.currentText(),
            edge_threshold=self.edge_threshold_row.slider.value(),
            edge_strength=self.edge_strength_row.slider.value(),
            halftone_style=self.halftone_style_combo.currentText(),
            halftone_density=self.halftone_density_row.slider.value() / 100.0,
            dither_pattern=self.dither_pattern_combo.currentText(),
            dither_charset=self.dither_charset_combo.currentText(),
            particle_density=self.particle_density_row.slider.value() / 100.0,
            particle_size=self.particle_size_row.slider.value() / 100.0,
            particle_motion=self.particle_motion_row.slider.value() / 100.0,
            particle_edge_attraction=self.particle_edge_row.slider.value() / 100.0,
            matrix_density=self.matrix_density_row.slider.value() / 100.0,
            matrix_speed=self.matrix_speed_row.slider.value() / 100.0,
            matrix_trail=self.matrix_trail_row.slider.value(),
            matrix_charset=self.matrix_charset_combo.currentText(),
            mosaic_symbol_set=self.mosaic_symbol_combo.currentText(),
        )

    def update_fps(self, fps: float) -> None:
        self.fps_label.setText(f"FPS: {fps:5.1f}")

    def update_grid(self, cols: int, rows: int) -> None:
        self.grid_label.setText(f"Grid: {cols} x {rows}")

    def show_status(self, message: str) -> None:
        self.status_label.setText(message)


STYLESHEET = """
#controlPanel {
    background-color: #101418;
    border-right: 1px solid #22282f;
}
#appTitle {
    color: #eef2f5;
    font-size: 18px;
    font-weight: 600;
    letter-spacing: 1px;
}
#appSubtitle {
    color: #6b7480;
    font-size: 11px;
    margin-bottom: 6px;
}
#section {
    background-color: #161b20;
    border: 1px solid #232a31;
    border-radius: 10px;
}
#sectionTitle {
    color: #7fd99a;
    font-size: 10px;
    font-weight: 700;
    letter-spacing: 1.2px;
}
QLabel {
    color: #c7cdd3;
    font-size: 12px;
}
QCheckBox {
    color: #c7cdd3;
    font-size: 12px;
}
QLineEdit {
    background-color: #1b2127;
    color: #e6eaee;
    border: 1px solid #2b323a;
    border-radius: 6px;
    padding: 5px 7px;
    font-family: "Consolas", monospace;
}
#fpsLabel, #gridLabel {
    color: #5be37d;
    font-family: "Consolas", monospace;
    font-size: 12px;
}
#statusLabel {
    color: #8a94a0;
    font-size: 11px;
}
#controlScroll, #controlContent {
    background-color: transparent;
    border: none;
}
QScrollBar:vertical {
    background: transparent;
    width: 8px;
    margin: 0;
}
QScrollBar::handle:vertical {
    background: #2b323a;
    border-radius: 4px;
    min-height: 24px;
}
QScrollBar::handle:vertical:hover {
    background: #3a4652;
}
QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical {
    height: 0;
}
QScrollBar::add-page:vertical, QScrollBar::sub-page:vertical {
    background: transparent;
}
QComboBox, QPushButton {
    background-color: #1b2127;
    color: #e6eaee;
    border: 1px solid #2b323a;
    border-radius: 6px;
    padding: 6px 8px;
}
QPushButton:hover {
    background-color: #232b33;
    border-color: #3a4652;
}
QPushButton:pressed {
    background-color: #2b3540;
}
QPushButton:checked {
    background-color: #3d1f1f;
    border-color: #6b2c2c;
    color: #ffb3b3;
}
QStackedWidget {
    background-color: transparent;
}
QSlider::groove:horizontal {
    height: 4px;
    background: #2a323a;
    border-radius: 2px;
}
QSlider::handle:horizontal {
    background: #5be37d;
    width: 14px;
    height: 14px;
    margin: -6px 0;
    border-radius: 7px;
}
QSlider::sub-page:horizontal {
    background: #3d8a57;
    border-radius: 2px;
}
"""