"""
Small, dependency-free helpers for where snapshots and recording
sessions get written to disk. No Qt, no numpy - just paths and
directory bookkeeping, so it's trivial to test and easy to swap out
(e.g. for a "choose folder" dialog later) without touching the UI.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path


def _base_dir() -> Path:
    """Prefer the user's Pictures folder (so snapshots show up
    somewhere they'd naturally look), falling back to a dotfolder in
    the home directory if Pictures doesn't exist on this system."""
    pictures = Path.home() / "Pictures"
    base = pictures if pictures.is_dir() else Path.home()
    return base / "AsciiCamera"


def snapshot_paths(base_dir: Path | None = None) -> tuple[Path, Path]:
    """Returns (png_path, txt_path) for a single snapshot, both sharing
    the same timestamped filename stem, created inside base_dir/snapshots.
    """
    directory = (base_dir or _base_dir()) / "snapshots"
    directory.mkdir(parents=True, exist_ok=True)
    stem = datetime.now().strftime("ascii_%Y%m%d_%H%M%S")
    return directory / f"{stem}.png", directory / f"{stem}.txt"


@dataclass
class RecordingSession:
    """Owns one timestamped output folder for a recording session and
    hands out sequential frame paths inside it. Frames are saved as a
    PNG sequence (no video encoding dependency); the README notes how
    to turn that into a video with ffmpeg if wanted.
    """

    directory: Path
    _frame_index: int = field(default=0, init=False)

    @classmethod
    def start_new(cls, base_dir: Path | None = None) -> "RecordingSession":
        stem = datetime.now().strftime("session_%Y%m%d_%H%M%S")
        directory = (base_dir or _base_dir()) / "recordings" / stem
        directory.mkdir(parents=True, exist_ok=True)
        return cls(directory=directory)

    def next_frame_path(self) -> Path:
        self._frame_index += 1
        return self.directory / f"frame_{self._frame_index:06d}.png"

    @property
    def frame_count(self) -> int:
        return self._frame_index