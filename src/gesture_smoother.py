"""
Temporal smoothing for gesture predictions.

Uses a sliding window majority vote with debounce to prevent
flickering gesture labels. Maintains per-hand state.
"""

from __future__ import annotations

from collections import Counter, deque
from dataclasses import dataclass
from typing import Dict, Optional, Tuple

from .config import SmootherConfig


@dataclass
class SmoothedResult:
    """Output of the smoother for one hand."""
    gesture: str
    confidence: float
    raw_gesture: str  # The unsmoothed prediction for this frame
    stable: bool  # Whether the prediction has been stable long enough


class _HandState:
    """Internal state for smoothing one hand's predictions."""

    def __init__(self, window_size: int, debounce_frames: int) -> None:
        self._window: deque[Tuple[str, float]] = deque(maxlen=window_size)
        self._debounce = debounce_frames
        self._current_gesture: str = "unknown"
        self._current_confidence: float = 0.0
        self._frames_at_current: int = 0

    def update(self, gesture: str, confidence: float) -> SmoothedResult:
        """
        Add a new prediction and return the smoothed result.

        The smoothing logic:
        1. Add the new prediction to the sliding window.
        2. Find the majority gesture in the window.
        3. If the majority is different from the current stable gesture,
           only switch after it has been the majority for debounce_frames.
        """
        self._window.append((gesture, confidence))

        # Majority vote
        gesture_counts = Counter(g for g, _ in self._window)
        majority_gesture, majority_count = gesture_counts.most_common(1)[0]
        total = len(self._window)

        # Average confidence for the majority gesture
        majority_confs = [c for g, c in self._window if g == majority_gesture]
        avg_confidence = sum(majority_confs) / len(majority_confs) if majority_confs else 0.0

        # Check if majority is different from current
        if majority_gesture != self._current_gesture:
            self._frames_at_current += 1
            if self._frames_at_current >= self._debounce:
                # Switch to the new gesture
                self._current_gesture = majority_gesture
                self._current_confidence = avg_confidence
                self._frames_at_current = 0
                return SmoothedResult(
                    gesture=majority_gesture,
                    confidence=avg_confidence,
                    raw_gesture=gesture,
                    stable=True,
                )
            else:
                # Not enough frames yet — keep current
                return SmoothedResult(
                    gesture=self._current_gesture,
                    confidence=self._current_confidence,
                    raw_gesture=gesture,
                    stable=False,
                )
        else:
            # Same gesture — reset debounce counter and update confidence
            self._frames_at_current = 0
            self._current_confidence = avg_confidence
            return SmoothedResult(
                gesture=self._current_gesture,
                confidence=avg_confidence,
                raw_gesture=gesture,
                stable=True,
            )

    def reset(self) -> None:
        """Clear all state."""
        self._window.clear()
        self._current_gesture = "unknown"
        self._current_confidence = 0.0
        self._frames_at_current = 0


class GestureSmoother:
    """
    Manages temporal smoothing for multiple hands.

    Each detected hand gets its own sliding window and debounce state.
    """

    def __init__(self, config: SmootherConfig) -> None:
        self._config = config
        self._hand_states: Dict[int, _HandState] = {}

    def smooth(
        self, hand_index: int, gesture: str, confidence: float,
    ) -> SmoothedResult:
        """
        Apply smoothing to a gesture prediction for one hand.

        Args:
            hand_index: The hand's index (0 or 1).
            gesture: Raw gesture name from the classifier.
            confidence: Raw confidence from the classifier.

        Returns:
            SmoothedResult with the stabilized prediction.
        """
        if hand_index not in self._hand_states:
            self._hand_states[hand_index] = _HandState(
                self._config.window_size,
                self._config.debounce_frames,
            )
        return self._hand_states[hand_index].update(gesture, confidence)

    def reset(self, hand_index: Optional[int] = None) -> None:
        """Reset smoothing state for one or all hands."""
        if hand_index is not None:
            if hand_index in self._hand_states:
                self._hand_states[hand_index].reset()
        else:
            for state in self._hand_states.values():
                state.reset()
            self._hand_states.clear()
