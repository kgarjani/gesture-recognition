"""
Webcam capture with frame timing and error recovery.

Wraps OpenCV VideoCapture with:
- Configurable resolution and FPS
- Horizontal mirroring
- FPS measurement
- Graceful handling of camera loss
"""

from __future__ import annotations

import time
from typing import Optional, Tuple

import cv2
import numpy as np

from .config import CameraConfig


class Camera:
    """Manages webcam capture and frame timing."""

    def __init__(self, config: CameraConfig) -> None:
        self._config = config
        self._cap: Optional[cv2.VideoCapture] = None
        self._frame_times: list[float] = []
        self._max_time_samples = 30

    def open(self) -> bool:
        """Open the webcam. Returns True on success."""
        self._cap = cv2.VideoCapture(self._config.device_index)
        if not self._cap.isOpened():
            self._cap = None
            return False

        self._cap.set(cv2.CAP_PROP_FRAME_WIDTH, self._config.width)
        self._cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self._config.height)
        self._cap.set(cv2.CAP_PROP_FPS, self._config.fps)
        return True

    def read(self) -> Tuple[bool, Optional[np.ndarray]]:
        """
        Read one frame from the webcam.

        Returns:
            (success, frame) where frame is BGR numpy array or None.
            Frame is horizontally flipped if mirror=True.
        """
        if self._cap is None:
            return False, None

        ok, frame = self._cap.read()
        if not ok or frame is None:
            return False, None

        if self._config.mirror:
            frame = cv2.flip(frame, 1)

        # Track frame timing
        now = time.perf_counter()
        self._frame_times.append(now)
        if len(self._frame_times) > self._max_time_samples:
            self._frame_times.pop(0)

        return True, frame

    @property
    def fps(self) -> float:
        """Measured frames per second over recent frames."""
        if len(self._frame_times) < 2:
            return 0.0
        elapsed = self._frame_times[-1] - self._frame_times[0]
        if elapsed <= 0:
            return 0.0
        return (len(self._frame_times) - 1) / elapsed

    @property
    def is_open(self) -> bool:
        return self._cap is not None and self._cap.isOpened()

    def release(self) -> None:
        """Release the webcam."""
        if self._cap is not None:
            self._cap.release()
            self._cap = None

    def __del__(self) -> None:
        self.release()
