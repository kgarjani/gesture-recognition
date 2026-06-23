"""Control-mode selection using the non-dominant hand as a modifier."""

from __future__ import annotations

import time
from dataclasses import dataclass
from enum import Enum
from typing import Optional


class ControlMode(str, Enum):
    POINTER = "pointer"
    WINDOW = "window"
    MEDIA = "media"
    EDITING = "editing"
    SYSTEM = "system"


MODIFIER_GESTURE_TO_MODE = {
    "open_palm": ControlMode.WINDOW,
    "fist": ControlMode.MEDIA,
    "peace": ControlMode.EDITING,
    "three_fingers": ControlMode.SYSTEM,
}


@dataclass(frozen=True)
class ModeUpdate:
    mode: ControlMode
    changed: bool
    modifier_gesture: Optional[str]


class ControlModeManager:
    """Select a mode after the left-hand modifier pose is stable."""

    def __init__(
        self,
        stable_frames: int = 5,
        release_grace_seconds: float = 0.20,
    ) -> None:
        self.stable_frames = max(1, int(stable_frames))
        self.release_grace_seconds = max(
            0.0,
            float(release_grace_seconds),
        )

        self.mode = ControlMode.POINTER
        self._candidate: Optional[ControlMode] = None
        self._candidate_frames = 0
        self._last_confirmed_time = float("-inf")

    def update(
        self,
        modifier_gesture: Optional[str],
        modifier_visible: bool,
        now: Optional[float] = None,
    ) -> ModeUpdate:
        now = time.monotonic() if now is None else now

        target = (
            MODIFIER_GESTURE_TO_MODE.get(modifier_gesture)
            if modifier_visible
            else None
        )

        changed = False

        if target is not None:
            if target == self._candidate:
                self._candidate_frames += 1
            else:
                self._candidate = target
                self._candidate_frames = 1

            if self._candidate_frames >= self.stable_frames:
                self._last_confirmed_time = now

                if self.mode != target:
                    self.mode = target
                    changed = True
        else:
            self._candidate = None
            self._candidate_frames = 0

            if (
                self.mode != ControlMode.POINTER
                and now - self._last_confirmed_time
                >= self.release_grace_seconds
            ):
                self.mode = ControlMode.POINTER
                changed = True

        return ModeUpdate(
            mode=self.mode,
            changed=changed,
            modifier_gesture=modifier_gesture,
        )

    def reset(self) -> None:
        self.mode = ControlMode.POINTER
        self._candidate = None
        self._candidate_frames = 0
        self._last_confirmed_time = float("-inf")


def normalize_mode_gesture(gesture: str) -> str:
    """Collapse pose-specific swipes into mode-level commands."""

    suffixes = (
        "swipe_left",
        "swipe_right",
        "swipe_up",
        "swipe_down",
    )

    for suffix in suffixes:
        if gesture.endswith(suffix):
            return suffix

    return gesture