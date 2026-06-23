"""
Event system for gesture recognition.

Provides a structured GestureEvent dataclass and a simple event bus
that supports both callbacks and a polling queue.
"""

from __future__ import annotations

import time
import queue
from dataclasses import dataclass, field, asdict
from typing import Callable, Optional


@dataclass(frozen=True)
class GestureEvent:
    """Immutable record of a recognized gesture."""
    timestamp: float
    gesture: str
    hand_index: int
    handedness: str  # "Left" or "Right"
    confidence: float
    landmarks_normalized: Optional[tuple] = None  # optional raw data

    def to_dict(self) -> dict:
        """Serialize to a plain dict (excluding bulky landmarks by default)."""
        d = asdict(self)
        d.pop("landmarks_normalized", None)
        return d


class EventBus:
    """
    Simple event dispatcher.

    Supports two consumption modes:
    1. Register callbacks that fire on every event.
    2. Poll a thread-safe queue for events.
    """

    def __init__(self, max_queue_size: int = 1000) -> None:
        self._callbacks: list[Callable[[GestureEvent], None]] = []
        self._queue: queue.Queue[GestureEvent] = queue.Queue(maxsize=max_queue_size)

    def register(self, callback: Callable[[GestureEvent], None]) -> None:
        """Register a callback that receives every gesture event."""
        self._callbacks.append(callback)

    def unregister(self, callback: Callable[[GestureEvent], None]) -> None:
        """Remove a previously registered callback."""
        self._callbacks = [cb for cb in self._callbacks if cb is not callback]

    def emit(self, event: GestureEvent) -> None:
        """Dispatch an event to all callbacks and enqueue it."""
        for cb in self._callbacks:
            try:
                cb(event)
            except Exception:
                pass  # Don't let a bad callback crash the pipeline
        try:
            self._queue.put_nowait(event)
        except queue.Full:
            # Drop oldest event to make room
            try:
                self._queue.get_nowait()
            except queue.Empty:
                pass
            try:
                self._queue.put_nowait(event)
            except queue.Full:
                pass

    def poll(self, timeout: float = 0.0) -> Optional[GestureEvent]:
        """Non-blocking poll for the next event. Returns None if empty."""
        try:
            return self._queue.get(timeout=timeout)
        except queue.Empty:
            return None

    def drain(self) -> list[GestureEvent]:
        """Drain all pending events from the queue."""
        events = []
        while True:
            try:
                events.append(self._queue.get_nowait())
            except queue.Empty:
                break
        return events
