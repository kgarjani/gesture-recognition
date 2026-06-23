"""Recognition of synchronized two-handed gestures."""

from __future__ import annotations

import math
import time
from collections import deque
from dataclasses import dataclass
from typing import Deque, Optional

import numpy as np

from .config import BimanualConfig
from .hand_tracker import HandData, LM


@dataclass(frozen=True)
class BimanualResult:
    gesture: str
    confidence: float
    is_hold: bool = False


@dataclass
class _BimanualFrame:
    left_center: np.ndarray
    right_center: np.ndarray
    left_pose: str
    right_pose: str
    scale: float
    distance: float
    angle_deg: float


class BimanualGestureClassifier:
    """
    Detect synchronized two-hand gestures.

    Supported gestures:

    - two_hand_spread
    - two_hand_pinch
    - two_hand_swipe_up
    - two_hand_swipe_down
    - two_fist_spread
    - two_fist_compress
    - two_hand_rotate_clockwise
    - two_hand_rotate_counterclockwise
    - two_open_palms_hold
    - frame_gesture
    """

    def __init__(
        self,
        config: BimanualConfig,
    ) -> None:
        self._cfg = config

        self._history: Deque[_BimanualFrame] = deque(
            maxlen=config.history_frames,
        )

        self._cooldown = 0

        self._open_hold_started_at: Optional[float] = None
        self._frame_hold_started_at: Optional[float] = None

        self._open_hold_fired = False
        self._frame_hold_fired = False

    def update(
        self,
        left: Optional[HandData],
        right: Optional[HandData],
        left_pose: Optional[str],
        right_pose: Optional[str],
        now: Optional[float] = None,
    ) -> Optional[BimanualResult]:
        now = time.monotonic() if now is None else now

        if self._cooldown > 0:
            self._cooldown -= 1

        if (
            left is None
            or right is None
            or left_pose is None
            or right_pose is None
        ):
            self._clear_holds()
            self._history.clear()
            return None

        hold_result = self._detect_holds(
            left_pose,
            right_pose,
            now,
        )

        if hold_result is not None:
            self._fire()
            return hold_result

        left_center = self._palm_center(left)
        right_center = self._palm_center(right)

        vector = right_center - left_center

        scale = max(
            (left.palm_size + right.palm_size) / 2.0,
            1e-6,
        )

        self._history.append(
            _BimanualFrame(
                left_center=left_center,
                right_center=right_center,
                left_pose=left_pose,
                right_pose=right_pose,
                scale=scale,
                distance=float(
                    np.linalg.norm(vector)
                ),
                angle_deg=float(
                    math.degrees(
                        math.atan2(
                            vector[1],
                            vector[0],
                        )
                    )
                ),
            )
        )

        if (
            self._cooldown > 0
            or len(self._history) < self._cfg.min_frames
        ):
            return None

        if (
            self._pose_agreement(
                "open_palm",
                "open_palm",
            )
            >= self._cfg.pose_agreement
        ):
            result = self._detect_open_hand_motion()

            if result is not None:
                self._fire()
                return result

        if (
            self._pose_agreement(
                "fist",
                "fist",
            )
            >= self._cfg.pose_agreement
        ):
            result = self._detect_fist_motion()

            if result is not None:
                self._fire()
                return result

        return None

    def _detect_holds(
        self,
        left_pose: str,
        right_pose: str,
        now: float,
    ) -> Optional[BimanualResult]:
        both_open = (
            left_pose == "open_palm"
            and right_pose == "open_palm"
        )

        if both_open:
            if self._open_hold_started_at is None:
                self._open_hold_started_at = now
                self._open_hold_fired = False
            elif (
                not self._open_hold_fired
                and now - self._open_hold_started_at
                >= self._cfg.emergency_hold_seconds
            ):
                self._open_hold_fired = True

                return BimanualResult(
                    gesture="two_open_palms_hold",
                    confidence=1.0,
                    is_hold=True,
                )
        else:
            self._open_hold_started_at = None
            self._open_hold_fired = False

        both_frame = (
            left_pose == "l_shape"
            and right_pose == "l_shape"
        )

        if both_frame:
            if self._frame_hold_started_at is None:
                self._frame_hold_started_at = now
                self._frame_hold_fired = False
            elif (
                not self._frame_hold_fired
                and now - self._frame_hold_started_at
                >= self._cfg.frame_hold_seconds
            ):
                self._frame_hold_fired = True

                return BimanualResult(
                    gesture="frame_gesture",
                    confidence=1.0,
                    is_hold=True,
                )
        else:
            self._frame_hold_started_at = None
            self._frame_hold_fired = False

        return None

    def _detect_open_hand_motion(
        self,
    ) -> Optional[BimanualResult]:
        start = self._history[0]
        end = self._history[-1]

        scale = max(end.scale, 1e-6)

        distance_delta_ratio = (
            end.distance - start.distance
        ) / scale

        if (
            abs(distance_delta_ratio)
            >= self._cfg.spread_min_ratio
        ):
            gesture = (
                "two_hand_spread"
                if distance_delta_ratio > 0
                else "two_hand_pinch"
            )

            confidence = min(
                1.0,
                abs(distance_delta_ratio)
                / self._cfg.spread_min_ratio,
            )

            return BimanualResult(
                gesture=gesture,
                confidence=confidence,
            )

        left_delta = (
            end.left_center - start.left_center
        )
        right_delta = (
            end.right_center - start.right_center
        )

        same_vertical_direction = (
            left_delta[1] * right_delta[1] > 0
        )

        average_delta = (
            left_delta + right_delta
        ) / 2.0

        vertical_ratio = (
            abs(float(average_delta[1])) / scale
        )

        horizontal_ratio = (
            abs(float(average_delta[0])) / scale
        )

        if (
            same_vertical_direction
            and vertical_ratio
            >= self._cfg.vertical_swipe_min_ratio
            and horizontal_ratio
            <= vertical_ratio
            * self._cfg.max_orthogonal_ratio
        ):
            gesture = (
                "two_hand_swipe_down"
                if average_delta[1] > 0
                else "two_hand_swipe_up"
            )

            confidence = min(
                1.0,
                vertical_ratio
                / self._cfg.vertical_swipe_min_ratio,
            )

            return BimanualResult(
                gesture=gesture,
                confidence=confidence,
            )

        total_rotation = (
            self._accumulated_rotation()
        )

        if (
            abs(total_rotation)
            >= self._cfg.rotation_min_degrees
            and abs(distance_delta_ratio)
            <= self._cfg.rotation_max_spread_ratio
        ):
            gesture = (
                "two_hand_rotate_clockwise"
                if total_rotation > 0
                else "two_hand_rotate_counterclockwise"
            )

            confidence = min(
                1.0,
                abs(total_rotation)
                / self._cfg.rotation_min_degrees,
            )

            return BimanualResult(
                gesture=gesture,
                confidence=confidence,
            )

        return None

    def _detect_fist_motion(
        self,
    ) -> Optional[BimanualResult]:
        start = self._history[0]
        end = self._history[-1]

        ratio = (
            end.distance - start.distance
        ) / max(end.scale, 1e-6)

        if (
            abs(ratio)
            < self._cfg.fist_spread_min_ratio
        ):
            return None

        gesture = (
            "two_fist_spread"
            if ratio > 0
            else "two_fist_compress"
        )

        confidence = min(
            1.0,
            abs(ratio)
            / self._cfg.fist_spread_min_ratio,
        )

        return BimanualResult(
            gesture=gesture,
            confidence=confidence,
        )

    def _pose_agreement(
        self,
        left_pose: str,
        right_pose: str,
    ) -> float:
        matches = sum(
            1
            for frame in self._history
            if (
                frame.left_pose == left_pose
                and frame.right_pose == right_pose
            )
        )

        return matches / len(self._history)

    def _accumulated_rotation(self) -> float:
        frames = list(self._history)
        total = 0.0

        for previous, current in zip(
            frames,
            frames[1:],
        ):
            delta = (
                current.angle_deg
                - previous.angle_deg
            )

            while delta > 180.0:
                delta -= 360.0

            while delta < -180.0:
                delta += 360.0

            total += delta

        return total

    @staticmethod
    def _palm_center(
        hand: HandData,
    ) -> np.ndarray:
        indices = [
            LM.WRIST,
            LM.INDEX_MCP,
            LM.MIDDLE_MCP,
            LM.RING_MCP,
            LM.PINKY_MCP,
        ]

        return np.mean(
            hand.landmarks_raw[indices, :2],
            axis=0,
        ).astype(float)

    def _fire(self) -> None:
        self._history.clear()
        self._cooldown = (
            self._cfg.cooldown_frames
        )

    def _clear_holds(self) -> None:
        self._open_hold_started_at = None
        self._frame_hold_started_at = None
        self._open_hold_fired = False
        self._frame_hold_fired = False

    def reset(self) -> None:
        self._history.clear()
        self._cooldown = 0
        self._clear_holds()