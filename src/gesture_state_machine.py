"""State machines for click, drag, and hold-to-confirm gestures."""

from __future__ import annotations

import time
from dataclasses import dataclass
from enum import Enum
from typing import Optional


class PointerGestureEventType(str, Enum):
    LEFT_CLICK = "left_click"
    DRAG_START = "drag_start"
    DRAG_END = "drag_end"


@dataclass(frozen=True)
class PointerGestureEvent:
    event_type: PointerGestureEventType
    duration_seconds: float


class PointerGestureController:
    """Interpret a right-hand pinch as a click or drag."""

    def __init__(
        self,
        pinch_gesture: str = "pinch",
        drag_hold_seconds: float = 0.40,
    ) -> None:
        self.pinch_gesture = pinch_gesture
        self.drag_hold_seconds = max(
            0.05,
            float(drag_hold_seconds),
        )

        self.pinch_started_at: Optional[float] = None
        self.dragging = False

    def update(
        self,
        gesture: str,
        now: Optional[float] = None,
    ) -> list[PointerGestureEvent]:
        now = time.monotonic() if now is None else now

        events: list[PointerGestureEvent] = []
        pinching = gesture == self.pinch_gesture

        if pinching and self.pinch_started_at is None:
            self.pinch_started_at = now

        if pinching and self.pinch_started_at is not None:
            duration = now - self.pinch_started_at

            if (
                duration >= self.drag_hold_seconds
                and not self.dragging
            ):
                self.dragging = True
                events.append(
                    PointerGestureEvent(
                        event_type=PointerGestureEventType.DRAG_START,
                        duration_seconds=duration,
                    )
                )

            return events

        if not pinching and self.pinch_started_at is not None:
            duration = now - self.pinch_started_at

            if self.dragging:
                events.append(
                    PointerGestureEvent(
                        event_type=PointerGestureEventType.DRAG_END,
                        duration_seconds=duration,
                    )
                )
            else:
                events.append(
                    PointerGestureEvent(
                        event_type=PointerGestureEventType.LEFT_CLICK,
                        duration_seconds=duration,
                    )
                )

            self.pinch_started_at = None
            self.dragging = False

        return events

    def reset(self) -> list[PointerGestureEvent]:
        events: list[PointerGestureEvent] = []

        if self.dragging:
            events.append(
                PointerGestureEvent(
                    event_type=PointerGestureEventType.DRAG_END,
                    duration_seconds=0.0,
                )
            )

        self.pinch_started_at = None
        self.dragging = False

        return events


@dataclass
class _HoldState:
    started_at: float
    fired: bool = False


class HoldGestureTracker:
    """Fire named hold conditions once per continuous hold."""

    def __init__(self) -> None:
        self._states: dict[str, _HoldState] = {}

    def update(
        self,
        name: str,
        active: bool,
        hold_seconds: float,
        now: Optional[float] = None,
    ) -> bool:
        now = time.monotonic() if now is None else now
        hold_seconds = max(0.0, float(hold_seconds))

        if not active:
            self._states.pop(name, None)
            return False

        state = self._states.get(name)

        if state is None:
            self._states[name] = _HoldState(started_at=now)
            return hold_seconds == 0.0

        if state.fired:
            return False

        if now - state.started_at >= hold_seconds:
            state.fired = True
            return True

        return False

    def reset(self, name: Optional[str] = None) -> None:
        if name is None:
            self._states.clear()
        else:
            self._states.pop(name, None)