"""
Rule-based gesture classifier.

Classifies hand poses from normalized landmarks using geometric rules:
- Finger extension via joint angles
- Thumb extension via lateral displacement
- Pinch via thumb-index tip distance
- Pose-gated motion gestures via short landmark histories

Each gesture returns a name and a confidence score (0-1).
"""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass
from typing import Deque, Dict, Optional, Tuple

import numpy as np

from .config import GestureConfig
from .hand_tracker import HandData, LM


# ---------------------------------------------------------------------------
# Geometry helpers
# ---------------------------------------------------------------------------


def angle_3pts(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> float:
    """
    Angle (in degrees) at point b formed by segments b→a and b→c.

    Args:
        a, b, c: 3D points as numpy arrays.

    Returns:
        Angle in degrees [0, 180].
    """
    ba = a - b
    bc = c - b
    dot = np.dot(ba, bc)
    mag_ba = np.linalg.norm(ba)
    mag_bc = np.linalg.norm(bc)
    if mag_ba < 1e-8 or mag_bc < 1e-8:
        return 0.0
    cos_angle = np.clip(dot / (mag_ba * mag_bc), -1.0, 1.0)
    return float(np.degrees(np.arccos(cos_angle)))


def distance(a: np.ndarray, b: np.ndarray) -> float:
    """Euclidean distance between two points."""
    return float(np.linalg.norm(a - b))


def signed_angle_delta_deg(prev: float, curr: float) -> float:
    """Smallest signed angle change from prev to curr in degrees."""
    return (curr - prev + 180.0) % 360.0 - 180.0


# ---------------------------------------------------------------------------
# Finger state detection
# ---------------------------------------------------------------------------

# Finger definitions: (MCP, PIP, DIP, TIP) landmark indices
FINGER_LANDMARKS = {
    "index": (LM.INDEX_MCP, LM.INDEX_PIP, LM.INDEX_DIP, LM.INDEX_TIP),
    "middle": (LM.MIDDLE_MCP, LM.MIDDLE_PIP, LM.MIDDLE_DIP, LM.MIDDLE_TIP),
    "ring": (LM.RING_MCP, LM.RING_PIP, LM.RING_DIP, LM.RING_TIP),
    "pinky": (LM.PINKY_MCP, LM.PINKY_PIP, LM.PINKY_DIP, LM.PINKY_TIP),
}


@dataclass
class FingerState:
    """Whether each finger is extended."""

    thumb: bool = False
    index: bool = False
    middle: bool = False
    ring: bool = False
    pinky: bool = False

    def count_extended(self) -> int:
        return sum([self.thumb, self.index, self.middle, self.ring, self.pinky])

    def as_tuple(self) -> Tuple[bool, bool, bool, bool, bool]:
        return (self.thumb, self.index, self.middle, self.ring, self.pinky)


def detect_finger_extended(
    lm: np.ndarray,
    mcp: int,
    pip: int,
    dip: int,
    tip: int,
    threshold: float,
) -> bool:
    """
    Determine if a non-thumb finger is extended.

    Uses the angle at the PIP joint. A straight finger has ~180°.
    """
    ang = angle_3pts(lm[mcp], lm[pip], lm[tip])
    return ang > threshold


def detect_thumb_extended(
    lm: np.ndarray,
    handedness: str,
    threshold_ratio: float,
) -> bool:
    """
    Determine if the thumb is extended.

    For the thumb, we check if the tip is significantly lateral to the CMC
    relative to palm width. Direction depends weakly on camera mirroring, so
    this rule intentionally uses absolute lateral displacement.
    """
    palm_width = distance(lm[LM.INDEX_MCP], lm[LM.PINKY_MCP])
    if palm_width < 1e-6:
        return False

    thumb_lateral = lm[LM.THUMB_TIP][0] - lm[LM.THUMB_CMC][0]
    displacement_ratio = abs(thumb_lateral) / palm_width
    return displacement_ratio > threshold_ratio


def get_finger_state(lm: np.ndarray, handedness: str, cfg: GestureConfig) -> FingerState:
    """Compute the extension state of all five fingers."""
    state = FingerState()

    state.thumb = detect_thumb_extended(lm, handedness, cfg.thumb_extended_ratio)

    for name, (mcp, pip, dip, tip) in FINGER_LANDMARKS.items():
        extended = detect_finger_extended(
            lm,
            mcp,
            pip,
            dip,
            tip,
            cfg.finger_extended_angle_threshold,
        )
        setattr(state, name, extended)

    return state


# ---------------------------------------------------------------------------
# Gesture classification result
# ---------------------------------------------------------------------------


@dataclass
class GestureResult:
    """Result of gesture classification for one hand."""

    gesture: str
    confidence: float
    finger_state: FingerState
    is_motion: bool = False
    static_gesture: Optional[str] = None


# ---------------------------------------------------------------------------
# Motion tracking
# ---------------------------------------------------------------------------


MOTION_GESTURES = {
    "open_palm_swipe_left",
    "open_palm_swipe_right",
    "open_palm_swipe_up",
    "open_palm_swipe_down",
    "fist_swipe_left",
    "fist_swipe_right",
    "fist_swipe_up",
    "fist_swipe_down",
    "two_finger_swipe_left",
    "two_finger_swipe_right",
    "two_finger_swipe_up",
    "two_finger_swipe_down",
    "three_finger_swipe_left",
    "three_finger_swipe_right",
    "three_finger_swipe_up",
    "three_finger_swipe_down",
    "open_palm_rotate_clockwise",
    "open_palm_rotate_counterclockwise",
}

MOTION_SWIPE_PREFIXES = {
    "open_palm": "open_palm",
    "fist": "fist",
    "two_fingers": "two_finger",
    "three_fingers": "three_finger",
}


@dataclass
class MotionFrame:
    """One frame of hand state used for motion recognition."""

    wrist_xy: np.ndarray
    palm_angle_deg: float
    pose: str
    palm_size: float


class MotionTracker:
    """
    Detects short temporal gestures from recent hand states.

    The tracker is deliberately pose-gated:
    - open_palm + horizontal/vertical displacement -> open-palm swipe
    - fist + horizontal/vertical displacement -> fist swipe
    - two_fingers + horizontal/vertical displacement -> two-finger swipe
    - three_fingers + horizontal/vertical displacement -> three-finger swipe
    - open_palm + large palm-angle change -> open-palm rotation

    This prevents generic hand movement from firing arbitrary motion gestures.
    """

    def __init__(self, config: GestureConfig) -> None:
        self._cfg = config
        self._histories: Dict[int, Deque[MotionFrame]] = {}
        self._cooldowns: Dict[int, int] = {}

    def update(self, hand: HandData, pose: str) -> None:
        if hand.hand_index not in self._histories:
            self._histories[hand.hand_index] = deque(maxlen=self._cfg.motion_window_frames)

        self._histories[hand.hand_index].append(
            MotionFrame(
                wrist_xy=hand.wrist_raw[:2].astype(float),
                palm_angle_deg=self._palm_angle_deg(hand.landmarks_raw),
                pose=pose,
                palm_size=max(float(hand.palm_size), 1e-6),
            )
        )

        if self._cooldowns.get(hand.hand_index, 0) > 0:
            self._cooldowns[hand.hand_index] -= 1

    def detect(self, hand_index: int) -> Optional[Tuple[str, float]]:
        """Return (gesture_name, confidence) if a motion gesture occurred."""
        if self._cooldowns.get(hand_index, 0) > 0:
            return None

        hist = self._histories.get(hand_index)
        if hist is None or len(hist) < self._cfg.motion_min_frames:
            return None

        start = hist[0]
        end = hist[-1]
        palm_size = max(end.palm_size, 1e-6)
        displacement = end.wrist_xy - start.wrist_xy
        dx = float(displacement[0])
        dy = float(displacement[1])
        abs_dx = abs(dx)
        abs_dy = abs(dy)

        # Priority 1: translational swipes. Check before rotation so a curved
        # swipe does not get misclassified as a palm rotation.
        for pose, prefix in MOTION_SWIPE_PREFIXES.items():
            if self._pose_agreement(hist, pose) < self._cfg.motion_pose_agreement:
                continue

            swipe = self._detect_directional_swipe(prefix, dx, dy, abs_dx, abs_dy, palm_size)
            if swipe is not None:
                gesture, confidence = swipe
                self._fire(hand_index)
                return gesture, confidence

        # Priority 2: palm rotation. Requires open-palm pose and limited net
        # wrist translation so side swipes do not also trigger rotation.
        if self._pose_agreement(hist, "open_palm") >= self._cfg.motion_pose_agreement:
            translation_ratio = math.hypot(dx, dy) / palm_size
            if translation_ratio <= self._cfg.rotation_max_translation_ratio:
                total_rotation = self._accumulated_rotation_deg(hist)
                if abs(total_rotation) >= self._cfg.rotation_min_degrees:
                    gesture = (
                        "open_palm_rotate_clockwise"
                        if total_rotation > 0
                        else "open_palm_rotate_counterclockwise"
                    )
                    confidence = min(1.0, abs(total_rotation) / self._cfg.rotation_min_degrees)
                    self._fire(hand_index)
                    return gesture, confidence

        return None

    def clear(self, hand_index: int) -> None:
        if hand_index in self._histories:
            self._histories[hand_index].clear()
        self._cooldowns.pop(hand_index, None)

    def clear_all(self) -> None:
        self._histories.clear()
        self._cooldowns.clear()

    def _fire(self, hand_index: int) -> None:
        """Clear history and start cooldown after a motion event."""
        if hand_index in self._histories:
            self._histories[hand_index].clear()
        self._cooldowns[hand_index] = self._cfg.motion_cooldown_frames

    @staticmethod
    def _palm_angle_deg(raw: np.ndarray) -> float:
        """
        Estimate in-plane palm roll from the index-MCP -> pinky-MCP vector.

        Image coordinates have +y downward, so the sign is screen-space, not a
        biomechanical wrist pronation/supination convention.
        """
        v = raw[LM.PINKY_MCP][:2] - raw[LM.INDEX_MCP][:2]
        return float(math.degrees(math.atan2(float(v[1]), float(v[0]))))

    @staticmethod
    def _pose_agreement(hist: Deque[MotionFrame], pose: str) -> float:
        return sum(1 for frame in hist if frame.pose == pose) / len(hist)

    def _detect_directional_swipe(
        self,
        prefix: str,
        dx: float,
        dy: float,
        abs_dx: float,
        abs_dy: float,
        palm_size: float,
    ) -> Optional[Tuple[str, float]]:
        """Detect a cardinal-direction swipe for a pose-specific prefix."""
        horizontal_ratio = abs_dx / palm_size
        vertical_ratio = abs_dy / palm_size

        if (
            horizontal_ratio >= self._cfg.side_swipe_min_displacement_ratio
            and abs_dy / max(abs_dx, 1e-6) <= self._cfg.motion_max_orthogonal_ratio
        ):
            direction = "right" if dx > 0 else "left"
            confidence = min(
                1.0,
                horizontal_ratio / self._cfg.side_swipe_min_displacement_ratio,
            )
            return f"{prefix}_swipe_{direction}", confidence

        if (
            vertical_ratio >= self._cfg.vertical_swipe_min_displacement_ratio
            and abs_dx / max(abs_dy, 1e-6) <= self._cfg.motion_max_orthogonal_ratio
        ):
            # In image coordinates, y increases downward.
            direction = "down" if dy > 0 else "up"
            confidence = min(
                1.0,
                vertical_ratio / self._cfg.vertical_swipe_min_displacement_ratio,
            )
            return f"{prefix}_swipe_{direction}", confidence

        return None

    @staticmethod
    def _accumulated_rotation_deg(hist: Deque[MotionFrame]) -> float:
        frames = list(hist)
        total = 0.0
        for prev, curr in zip(frames, frames[1:]):
            total += signed_angle_delta_deg(prev.palm_angle_deg, curr.palm_angle_deg)
        return total


# ---------------------------------------------------------------------------
# Main classifier
# ---------------------------------------------------------------------------


class GestureClassifier:
    """
    Rule-based gesture classifier.

    Supported static gestures:
        open_palm, fist, thumbs_up, thumbs_down, peace,
        three_fingers, pointing_index, pinch, unknown

    Supported motion gestures:
        open_palm_swipe_left/right/up/down,
        fist_swipe_left/right/up/down,
        two_finger_swipe_left/right/up/down,
        three_finger_swipe_left/right/up/down,
        open_palm_rotate_clockwise/counterclockwise
    """

    def __init__(self, config: GestureConfig) -> None:
        self._cfg = config
        self._motion_tracker = MotionTracker(config)

    def classify(self, hand: HandData) -> GestureResult:
        """
        Classify the gesture for one hand.

        Args:
            hand: Normalized hand data from the tracker.

        Returns:
            GestureResult with gesture name, confidence, finger state, and
            whether the result is a transient motion event.
        """
        lm = hand.landmarks_norm
        fs = get_finger_state(lm, hand.handedness, self._cfg)

        # Static pose is needed first because motion gestures are pose-gated.
        pose_result = self._classify_pose(lm, fs, hand)
        pose_for_motion = self._motion_pose_name(fs, pose_result.gesture)

        self._motion_tracker.update(hand, pose_for_motion)
        motion = self._motion_tracker.detect(hand.hand_index)
        if motion is not None:
            gesture, confidence = motion
            return GestureResult(
                gesture=gesture,
                confidence=confidence,
                finger_state=fs,
                is_motion=True,
                static_gesture=pose_result.gesture,
            )

        pose_result.static_gesture = pose_result.gesture
        return pose_result

    def _classify_pose(
        self,
        lm: np.ndarray,
        fs: FingerState,
        hand: HandData,
    ) -> GestureResult:
        """Classify a static hand pose from finger states and geometry."""

        index_pinch_distance = distance(
            lm[LM.THUMB_TIP],
            lm[LM.INDEX_TIP],
        )

        middle_pinch_distance = distance(
            lm[LM.THUMB_TIP],
            lm[LM.MIDDLE_TIP],
        )

        if (
            middle_pinch_distance
            < self._cfg.middle_pinch_distance_ratio
            and index_pinch_distance
            > self._cfg.pinch_distance_ratio * 1.15
        ):
            confidence = 1.0 - (
                middle_pinch_distance
                / self._cfg.middle_pinch_distance_ratio
            )

            return GestureResult(
                gesture="middle_pinch",
                confidence=min(confidence, 1.0),
                finger_state=fs,
            )

        if (
            index_pinch_distance
            < self._cfg.pinch_distance_ratio
        ):
            confidence = 1.0 - (
                index_pinch_distance
                / self._cfg.pinch_distance_ratio
            )

            return GestureResult(
                gesture="pinch",
                confidence=min(confidence, 1.0),
                finger_state=fs,
            )

        number_extended = fs.count_extended()

        if number_extended >= 5:
            return GestureResult(
                gesture="open_palm",
                confidence=0.95,
                finger_state=fs,
            )

        if number_extended == 0:
            return GestureResult(
                gesture="fist",
                confidence=0.95,
                finger_state=fs,
            )

        if fs.thumb and number_extended == 1:
            thumb_tip_y = lm[LM.THUMB_TIP][1]
            middle_mcp_y = lm[LM.MIDDLE_MCP][1]

            if thumb_tip_y < middle_mcp_y - 0.3:
                return GestureResult(
                    gesture="thumbs_up",
                    confidence=0.9,
                    finger_state=fs,
                )

            if thumb_tip_y > middle_mcp_y + 0.3:
                return GestureResult(
                    gesture="thumbs_down",
                    confidence=0.9,
                    finger_state=fs,
                )

            if thumb_tip_y < -0.5:
                return GestureResult(
                    gesture="thumbs_up",
                    confidence=0.7,
                    finger_state=fs,
                )

            if thumb_tip_y > 0.5:
                return GestureResult(
                    gesture="thumbs_down",
                    confidence=0.7,
                    finger_state=fs,
                )

        if (
            fs.index
            and fs.middle
            and fs.ring
            and not fs.thumb
            and not fs.pinky
        ):
            return GestureResult(
                gesture="three_fingers",
                confidence=0.9,
                finger_state=fs,
            )

        if (
            fs.index
            and fs.pinky
            and not fs.middle
            and not fs.ring
        ):
            return GestureResult(
                gesture="horns",
                confidence=0.88,
                finger_state=fs,
            )

        if (
            fs.index
            and fs.middle
            and not fs.ring
            and not fs.pinky
        ):
            return GestureResult(
                gesture="peace",
                confidence=0.9,
                finger_state=fs,
            )

        if (
            fs.thumb
            and fs.index
            and not fs.middle
            and not fs.ring
            and not fs.pinky
        ):
            return GestureResult(
                gesture="l_shape",
                confidence=0.88,
                finger_state=fs,
            )

        if (
            fs.index
            and not fs.middle
            and not fs.ring
            and not fs.pinky
        ):
            return GestureResult(
                gesture="pointing_index",
                confidence=0.9,
                finger_state=fs,
            )

        if (
            number_extended == 4
            and not fs.thumb
        ):
            return GestureResult(
                gesture="open_palm",
                confidence=0.7,
                finger_state=fs,
            )

        return GestureResult(
            gesture="unknown",
            confidence=0.0,
            finger_state=fs,
        )

    @staticmethod
    def _motion_pose_name(fs: FingerState, static_gesture: str) -> str:
        """
        Collapse static classification into motion-gating poses.

        Motion detection should not care about every static gesture. It only
        needs high-level pose gates such as open palm and fist.
        """
        if static_gesture == "open_palm":
            return "open_palm"
        if static_gesture == "fist":
            return "fist"
        if static_gesture == "peace":
            return "two_fingers"
        if static_gesture == "three_fingers":
            return "three_fingers"
        return "other"

    def reset(self) -> None:
        """Reset internal state."""
        self._motion_tracker.clear_all()
