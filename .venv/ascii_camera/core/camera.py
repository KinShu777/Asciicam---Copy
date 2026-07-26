"""
Thin wrapper around cv2.VideoCapture. Deliberately has zero Qt
dependency - it is pure "get a frame from a webcam" logic, which makes
it trivial to test on its own and keeps threading concerns entirely
inside core/pipeline.py.
"""

from __future__ import annotations

import cv2
import numpy as np


def list_available_cameras(max_index: int = 8) -> list[int]:
    """Probe camera indices 0..max_index-1 and return the ones that
    actually open. This is a one-off startup probe, not something run
    per-frame.
    """
    available = []
    for i in range(max_index):
        cap = cv2.VideoCapture(i, cv2.CAP_DSHOW)
        if cap.isOpened():
            available.append(i)
        cap.release()
    return available or [0]


class CameraCapture:
    """Owns a single cv2.VideoCapture device and knows how to (re)open,
    read, and release it. No frames are buffered beyond what OpenCV
    itself buffers - each read() call blocks until a fresh frame is
    available, which is fine since this object is only ever driven
    from a background QThread (see PipelineWorker).
    """

    def __init__(self, index: int = 0):
        self._index = index
        self._cap: cv2.VideoCapture | None = None

    @property
    def index(self) -> int:
        return self._index

    def open(self) -> bool:
        self.release()
        # CAP_DSHOW avoids the multi-second MSMF backend startup delay
        # that's common on Windows.
        self._cap = cv2.VideoCapture(self._index, cv2.CAP_DSHOW)
        return self._cap.isOpened()

    def switch_to(self, index: int) -> bool:
        self._index = index
        return self.open()

    def read(self) -> tuple[bool, np.ndarray | None]:
        if self._cap is None:
            return False, None
        return self._cap.read()

    def release(self) -> None:
        if self._cap is not None:
            self._cap.release()
            self._cap = None

    def is_open(self) -> bool:
        return self._cap is not None and self._cap.isOpened()