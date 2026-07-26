"""
Tiny JSON-backed persistence for the control panel's settings, so the
app remembers your last camera/detail/contrast/etc. between launches.
Deliberately dependency-free (stdlib json only) and tolerant of a
missing or corrupt file - a fresh install should never crash here, it
should just fall back to defaults.
"""

from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path

from core.config import RenderSettings

SETTINGS_PATH = Path.home() / ".ascii_camera" / "settings.json"


def save_settings(settings: RenderSettings) -> None:
    try:
        SETTINGS_PATH.parent.mkdir(parents=True, exist_ok=True)
        SETTINGS_PATH.write_text(json.dumps(asdict(settings), indent=2))
    except OSError:
        # Persisting preferences is a nice-to-have, not something
        # that should ever interrupt shutdown or startup.
        pass


def load_settings() -> RenderSettings:
    defaults = RenderSettings()
    try:
        data = json.loads(SETTINGS_PATH.read_text())
    except (OSError, json.JSONDecodeError):
        return defaults

    # Only accept keys RenderSettings actually has, so an old settings
    # file from a previous version of the app can't crash a newer one.
    valid_keys = defaults.__dataclass_fields__.keys()
    filtered = {k: v for k, v in data.items() if k in valid_keys}
    try:
        return RenderSettings(**{**asdict(defaults), **filtered})
    except (TypeError, ValueError):
        return defaults