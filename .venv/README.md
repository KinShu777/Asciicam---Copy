# ASCII Camera

Real-time webcam-to-ASCII visualizer with a PySide6 UI.

## Setup (Windows)

```
pip install -r requirements.txt
python main.py
```

## Layout

```
ascii_camera/
├── main.py                 entry point
├── core/
│   ├── config.py            settings dataclass, character sets, visual-mode defaults
│   ├── grid_math.py          font-metrics-aware grid fitting (mode-independent)
│   ├── camera.py             thin cv2.VideoCapture wrapper (no threading)
│   ├── processor.py          grayscale/color resize, smoothing, edges, enhancement
│   ├── pipeline.py           QThread worker: capture -> process -> render (mode-dispatching)
│   ├── capture_export.py     snapshot/recording path helpers
│   ├── settings_store.py     JSON persistence of your last-used settings
│   └── renderers/
│       ├── base_renderer.py       shared interface + FrameBundle/RenderResult
│       ├── registry.py            mode name -> persistent renderer instance
│       ├── ascii_renderer.py      brightness -> character ramp
│       ├── braille_renderer.py    2x4 dot-matrix Unicode Braille
│       ├── halfblock_renderer.py  2x vertical resolution, dual fg/bg color
│       ├── edge_renderer.py       Edge Sketch: orientation-aware line art
│       ├── halftone_renderer.py   dot-density newspaper-style shading
│       ├── dither_renderer.py     ordered (Bayer) dithering
│       ├── particle_renderer.py   brightness/edge-driven particle field
│       ├── matrix_renderer.py     animated falling-character rain
│       └── mosaic_renderer.py     geometric symbol mosaic
└── ui/
    ├── ascii_display.py     paints the block (real font metrics, color + dual-color compositing)
    ├── control_panel.py     sliders / combo boxes / per-mode settings pages
    └── main_window.py       wires everything together
```

**Architecture note:** every visual mode - even the animated ones - produces the same two things: a `(rows, cols)` character grid and an optional `(rows, cols, 3)` color grid. That's what lets nine very different rendering styles share one efficient paint path (`ui/ascii_display.py`'s single `drawText()` call) instead of needing per-mode display code.

## Visual Modes

Pick one from the **Visual Mode** dropdown; its settings appear in the page right below it.

- **ASCII** - classic brightness-to-character ramp (Standard/Detailed/Dense/Minimal/Blocks/Custom).
- **Braille** - packs a 2x4 sub-pixel block into each Unicode Braille character for much higher spatial detail than plain ASCII. Adjustable brightness threshold + invert.
- **Half Block** - doubles vertical resolution using `▀ ▄ █`. In Color mode, the top and bottom source pixels get genuinely independent foreground/background colors in a single glyph.
- **Edge Sketch** - a live line-art interpretation, not a brightness map. Choose Sobel/Canny/Laplacian for the edge detector; orientation drives glyph choice (`- | / \`), strength drives density.
- **Halftone** - brightness maps to round-dot symbols (Dots/Circles/Newsprint) for a newspaper/dot-matrix look; Density acts like a dedicated dot-contrast control.
- **Dither** - ordered Bayer dithering (2x2/4x4/8x8) simulates more shades than the tiny character palette actually has. (Floyd-Steinberg error diffusion isn't implemented - it's inherently sequential and a poor fit for a real-time, fully-vectorized pipeline.)
- **Particles** - a lightweight, fully-vectorized particle field: brightness and edge strength bias where particles cluster and how large they render; no per-particle Python loop.
- **Matrix** - animated falling-character rain per column, with brightness/edge data from the camera influencing spawn rate, speed, and trail glow.
- **Symbol Mosaic** - brightness-driven geometric/block/line symbols. Deliberately not emoji - many emoji glyphs aren't fixed-width in monospace fonts and would break the character grid's alignment.

## Controls

- **Detail** slider: maps to the ASCII font's point size (smaller font
  = more characters fit on screen = more detail). Columns/rows are
  always *derived* from font size + window size, so detail and
  full-screen fit never fight each other.
  - **Auto-reduce detail if FPS drops**: if the pipeline sustains low
    FPS, it nudges the font size up (fewer characters) on its own and
    the slider follows along. One-directional by design - it won't
    silently creep back up to a level you didn't choose.
- **Style**: Standard / Detailed / Dense / Minimal / Blocks, or
  **Custom** (type your own dark→light character ramp in the text
  field that appears).
- **Look**
  - **Color mode**: samples each cell's average color from the
    webcam frame and tints its character instead of using a flat
    foreground color.
  - **Smoothing**: exponential blend across frames to cut sensor-noise
    flicker. 0 = off.
- **Contrast / Brightness / Gamma**: applied to the already-downsampled
  ASCII grid (cheap, and visually identical to applying it at full
  camera resolution).
- **Display & Capture**
  - **Toggle Fullscreen** (F11), **Esc** to exit.
  - **Save Snapshot** (F9): saves both a `.png` (exactly what's on
    screen) and a `.txt` (raw characters) into
    `~/Pictures/AsciiCamera/snapshots/` (falls back to your home
    folder if there's no Pictures directory).
  - **Start/Stop Recording** (F10): saves a PNG sequence at 10 fps into
    a timestamped folder under `~/Pictures/AsciiCamera/recordings/`.
    To turn a sequence into a video afterward (requires ffmpeg):
    ```
    ffmpeg -framerate 10 -i frame_%06d.png -pix_fmt yuv420p out.mp4
    ```

Your last-used settings (detail, contrast, style, camera, etc.) are
saved to `~/.ascii_camera/settings.json` on exit and restored on the
next launch.

## Notes

- Camera capture, image processing, and ASCII rendering are separate
  classes/modules by design, but all run sequentially on one
  background `QThread` (`core/pipeline.py`) - there's no per-frame I/O
  wait once the camera is open, so splitting them across multiple
  threads would only add synchronization overhead.
- That thread is driven by a `QTimer` tick, not a blocking `while`
  loop, specifically so Qt's event loop stays free to deliver queued
  cross-thread slot calls (slider changes, camera switch, shutdown).
- `ui/ascii_display.py` is the only file that touches `QFont` /
  `QFontMetricsF` - real, measured cell width/height are pushed to the
  pipeline as plain floats, never a hardcoded aspect-ratio constant.
- Color rendering draws the ASCII text once as a white-on-transparent
  mask, composites it against a smoothly-upscaled low-res color image
  (`CompositionMode_DestinationIn`), and blits the result - so color
  mode still costs only a couple of `QPainter` calls per frame, not
  one draw call per character.