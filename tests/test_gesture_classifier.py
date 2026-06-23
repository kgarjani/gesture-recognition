"""
Tests for gesture classification logic.

Uses synthetic hand landmarks to verify that each gesture is correctly
recognized. Landmarks are constructed to represent canonical poses.
"""

import numpy as np
import pytest

from src.config import GestureConfig
from src.gesture_classifier import (
    GestureClassifier,
    FingerState,
    get_finger_state,
    detect_finger_extended,
    detect_thumb_extended,
)
from src.hand_tracker import HandData, LM


def _make_hand(landmarks_norm: np.ndarray, handedness: str = "Right") -> HandData:
    """Create a HandData with synthetic landmarks."""
    # Raw landmarks: place wrist at (0.5, 0.5) and scale by 0.1
    raw = landmarks_norm * 0.1 + np.array([0.5, 0.5, 0.0])
    palm_size = float(np.linalg.norm(
        landmarks_norm[LM.MIDDLE_MCP] - landmarks_norm[LM.WRIST]
    ))
    palm_size = max(palm_size, 1e-6)
    return HandData(
        landmarks_raw=raw,
        landmarks_norm=landmarks_norm,
        handedness=handedness,
        hand_index=0,
        palm_size=palm_size * 0.1,  # scaled
        wrist_raw=raw[LM.WRIST].copy(),
    )


def _make_shifted_hand(
    landmarks_norm: np.ndarray,
    dx: float = 0.0,
    dy: float = 0.0,
    handedness: str = "Right",
) -> HandData:
    """Create synthetic hand data with a raw-image translation offset."""
    hand = _make_hand(landmarks_norm, handedness)
    offset = np.array([dx, dy, 0.0], dtype=np.float32)
    hand.landmarks_raw = hand.landmarks_raw + offset
    hand.wrist_raw = hand.landmarks_raw[LM.WRIST].copy()
    return hand


def _run_motion_sequence(
    classifier: GestureClassifier,
    landmarks_norm: np.ndarray,
    offsets: list[tuple[float, float]],
) -> list[str]:
    """Classify a translated hand sequence and return all emitted labels."""
    gestures = []
    for dx, dy in offsets:
        result = classifier.classify(_make_shifted_hand(landmarks_norm, dx, dy))
        gestures.append(result.gesture)
    return gestures


def _build_open_palm() -> np.ndarray:
    """
    Build normalized landmarks for an open palm facing the camera.
    All fingers extended straight up.
    """
    lm = np.zeros((21, 3), dtype=np.float32)

    # Wrist at origin
    lm[LM.WRIST] = [0.0, 0.0, 0.0]

    # Palm base - fingers spread horizontally
    lm[LM.THUMB_CMC] = [-0.3, -0.2, 0.0]
    lm[LM.INDEX_MCP] = [-0.2, -1.0, 0.0]
    lm[LM.MIDDLE_MCP] = [0.0, -1.0, 0.0]
    lm[LM.RING_MCP] = [0.2, -1.0, 0.0]
    lm[LM.PINKY_MCP] = [0.4, -0.9, 0.0]

    # Thumb extended outward
    lm[LM.THUMB_MCP] = [-0.5, -0.5, 0.0]
    lm[LM.THUMB_IP] = [-0.7, -0.7, 0.0]
    lm[LM.THUMB_TIP] = [-0.9, -0.9, 0.0]

    # Index - straight up
    lm[LM.INDEX_PIP] = [-0.2, -1.5, 0.0]
    lm[LM.INDEX_DIP] = [-0.2, -1.8, 0.0]
    lm[LM.INDEX_TIP] = [-0.2, -2.1, 0.0]

    # Middle - straight up
    lm[LM.MIDDLE_PIP] = [0.0, -1.5, 0.0]
    lm[LM.MIDDLE_DIP] = [0.0, -1.8, 0.0]
    lm[LM.MIDDLE_TIP] = [0.0, -2.1, 0.0]

    # Ring - straight up
    lm[LM.RING_PIP] = [0.2, -1.5, 0.0]
    lm[LM.RING_DIP] = [0.2, -1.8, 0.0]
    lm[LM.RING_TIP] = [0.2, -2.1, 0.0]

    # Pinky - straight up
    lm[LM.PINKY_PIP] = [0.4, -1.3, 0.0]
    lm[LM.PINKY_DIP] = [0.4, -1.6, 0.0]
    lm[LM.PINKY_TIP] = [0.4, -1.9, 0.0]

    return lm


def _build_fist() -> np.ndarray:
    """Build landmarks for a closed fist — all fingers curled."""
    lm = np.zeros((21, 3), dtype=np.float32)
    lm[LM.WRIST] = [0.0, 0.0, 0.0]

    lm[LM.THUMB_CMC] = [-0.2, -0.2, 0.0]
    lm[LM.INDEX_MCP] = [-0.2, -1.0, 0.0]
    lm[LM.MIDDLE_MCP] = [0.0, -1.0, 0.0]
    lm[LM.RING_MCP] = [0.2, -1.0, 0.0]
    lm[LM.PINKY_MCP] = [0.4, -0.9, 0.0]

    # Thumb curled across palm
    lm[LM.THUMB_MCP] = [-0.2, -0.4, 0.0]
    lm[LM.THUMB_IP] = [-0.1, -0.5, 0.0]
    lm[LM.THUMB_TIP] = [0.0, -0.5, 0.0]

    # All fingers curled: PIP bent sharply, tips near MCP
    for mcp, pip, dip, tip in [
        (LM.INDEX_MCP, LM.INDEX_PIP, LM.INDEX_DIP, LM.INDEX_TIP),
        (LM.MIDDLE_MCP, LM.MIDDLE_PIP, LM.MIDDLE_DIP, LM.MIDDLE_TIP),
        (LM.RING_MCP, LM.RING_PIP, LM.RING_DIP, LM.RING_TIP),
        (LM.PINKY_MCP, LM.PINKY_PIP, LM.PINKY_DIP, LM.PINKY_TIP),
    ]:
        base = lm[mcp]
        lm[pip] = base + [0.0, -0.3, 0.0]
        lm[dip] = base + [0.1, -0.1, 0.0]  # curled back
        lm[tip] = base + [0.1, 0.1, 0.0]   # tip near palm

    return lm


def _build_peace() -> np.ndarray:
    """Build landmarks for a peace sign: index + middle extended, rest curled."""
    lm = _build_fist()  # start from fist

    # Extend index and middle
    lm[LM.INDEX_PIP] = [-0.2, -1.5, 0.0]
    lm[LM.INDEX_DIP] = [-0.2, -1.8, 0.0]
    lm[LM.INDEX_TIP] = [-0.2, -2.1, 0.0]

    lm[LM.MIDDLE_PIP] = [0.0, -1.5, 0.0]
    lm[LM.MIDDLE_DIP] = [0.0, -1.8, 0.0]
    lm[LM.MIDDLE_TIP] = [0.0, -2.1, 0.0]

    return lm


def _build_three_fingers() -> np.ndarray:
    """Build landmarks for three fingers: index + middle + ring extended."""
    lm = _build_peace()

    lm[LM.RING_PIP] = [0.2, -1.5, 0.0]
    lm[LM.RING_DIP] = [0.2, -1.8, 0.0]
    lm[LM.RING_TIP] = [0.2, -2.1, 0.0]

    return lm


def _build_pointing_index() -> np.ndarray:
    """Build landmarks for pointing index: only index extended."""
    lm = _build_fist()

    # Extend index
    lm[LM.INDEX_PIP] = [-0.2, -1.5, 0.0]
    lm[LM.INDEX_DIP] = [-0.2, -1.8, 0.0]
    lm[LM.INDEX_TIP] = [-0.2, -2.1, 0.0]

    return lm


def _build_thumbs_up() -> np.ndarray:
    """Build landmarks for thumbs up: only thumb extended, pointing up."""
    lm = _build_fist()

    # Thumb pointing strongly upward
    lm[LM.THUMB_CMC] = [-0.2, -0.2, 0.0]
    lm[LM.THUMB_MCP] = [-0.4, -0.6, 0.0]
    lm[LM.THUMB_IP] = [-0.5, -1.2, 0.0]
    lm[LM.THUMB_TIP] = [-0.6, -1.8, 0.0]

    return lm


def _build_pinch() -> np.ndarray:
    """Build landmarks for a pinch: thumb tip and index tip touching."""
    lm = _build_open_palm()

    # Move thumb tip and index tip to the same point
    pinch_point = np.array([-0.3, -1.5, 0.0])
    lm[LM.THUMB_TIP] = pinch_point
    lm[LM.INDEX_TIP] = pinch_point + [0.01, 0.01, 0.0]  # very close

    return lm


# ===========================================================================
# Tests
# ===========================================================================

class TestFingerExtension:
    """Test individual finger extension detection."""

    def test_straight_finger_is_extended(self):
        """A finger with PIP angle > threshold is detected as extended."""
        lm = np.zeros((21, 3), dtype=np.float32)
        # Straight index finger
        lm[LM.INDEX_MCP] = [0.0, 0.0, 0.0]
        lm[LM.INDEX_PIP] = [0.0, -1.0, 0.0]
        lm[LM.INDEX_DIP] = [0.0, -2.0, 0.0]
        lm[LM.INDEX_TIP] = [0.0, -3.0, 0.0]

        extended = detect_finger_extended(
            lm, LM.INDEX_MCP, LM.INDEX_PIP, LM.INDEX_DIP, LM.INDEX_TIP,
            threshold=160.0,
        )
        assert extended is True

    def test_curled_finger_is_not_extended(self):
        """A finger curled back has a small angle and is not extended."""
        lm = np.zeros((21, 3), dtype=np.float32)
        lm[LM.INDEX_MCP] = [0.0, 0.0, 0.0]
        lm[LM.INDEX_PIP] = [0.0, -0.5, 0.0]
        lm[LM.INDEX_DIP] = [0.2, -0.2, 0.0]
        lm[LM.INDEX_TIP] = [0.3, 0.1, 0.0]  # tip bent back

        extended = detect_finger_extended(
            lm, LM.INDEX_MCP, LM.INDEX_PIP, LM.INDEX_DIP, LM.INDEX_TIP,
            threshold=160.0,
        )
        assert extended is False


class TestGestureClassifier:
    """Test full gesture classification."""

    @pytest.fixture
    def classifier(self):
        return GestureClassifier(GestureConfig())

    def test_open_palm(self, classifier):
        hand = _make_hand(_build_open_palm())
        result = classifier.classify(hand)
        assert result.gesture == "open_palm"
        assert result.confidence > 0.5

    def test_fist(self, classifier):
        hand = _make_hand(_build_fist())
        result = classifier.classify(hand)
        assert result.gesture == "fist"
        assert result.confidence > 0.5

    def test_peace_sign(self, classifier):
        hand = _make_hand(_build_peace())
        result = classifier.classify(hand)
        assert result.gesture == "peace"
        assert result.confidence > 0.5

    def test_three_fingers(self, classifier):
        hand = _make_hand(_build_three_fingers())
        result = classifier.classify(hand)
        assert result.gesture == "three_fingers"
        assert result.confidence > 0.5

    def test_pointing_index(self, classifier):
        hand = _make_hand(_build_pointing_index())
        result = classifier.classify(hand)
        assert result.gesture == "pointing_index"
        assert result.confidence > 0.5

    def test_thumbs_up(self, classifier):
        hand = _make_hand(_build_thumbs_up())
        result = classifier.classify(hand)
        assert result.gesture == "thumbs_up"
        assert result.confidence > 0.5

    def test_pinch(self, classifier):
        hand = _make_hand(_build_pinch())
        result = classifier.classify(hand)
        assert result.gesture == "pinch"
        assert result.confidence > 0.3

    def test_open_palm_vertical_swipe(self):
        cfg = GestureConfig(motion_cooldown_frames=0)
        classifier = GestureClassifier(cfg)
        offsets = [(0.0, y) for y in [0.0, -0.025, -0.05, -0.075, -0.1, -0.13]]
        gestures = _run_motion_sequence(classifier, _build_open_palm(), offsets)
        assert "open_palm_swipe_up" in gestures

    def test_fist_horizontal_swipe(self):
        cfg = GestureConfig(motion_cooldown_frames=0)
        classifier = GestureClassifier(cfg)
        offsets = [(x, 0.0) for x in [0.0, 0.025, 0.05, 0.075, 0.1, 0.13]]
        gestures = _run_motion_sequence(classifier, _build_fist(), offsets)
        assert "fist_swipe_right" in gestures

    def test_two_finger_vertical_and_horizontal_swipes(self):
        cfg = GestureConfig(motion_cooldown_frames=0)

        vertical_classifier = GestureClassifier(cfg)
        vertical_offsets = [(0.0, y) for y in [0.0, 0.025, 0.05, 0.075, 0.1, 0.13]]
        vertical = _run_motion_sequence(vertical_classifier, _build_peace(), vertical_offsets)
        assert "two_finger_swipe_down" in vertical

        horizontal_classifier = GestureClassifier(cfg)
        horizontal_offsets = [(x, 0.0) for x in [0.0, -0.025, -0.05, -0.075, -0.1, -0.13]]
        horizontal = _run_motion_sequence(horizontal_classifier, _build_peace(), horizontal_offsets)
        assert "two_finger_swipe_left" in horizontal

    def test_three_finger_vertical_and_horizontal_swipes(self):
        cfg = GestureConfig(motion_cooldown_frames=0)

        vertical_classifier = GestureClassifier(cfg)
        vertical_offsets = [(0.0, y) for y in [0.0, -0.025, -0.05, -0.075, -0.1, -0.13]]
        vertical = _run_motion_sequence(vertical_classifier, _build_three_fingers(), vertical_offsets)
        assert "three_finger_swipe_up" in vertical

        horizontal_classifier = GestureClassifier(cfg)
        horizontal_offsets = [(x, 0.0) for x in [0.0, 0.025, 0.05, 0.075, 0.1, 0.13]]
        horizontal = _run_motion_sequence(horizontal_classifier, _build_three_fingers(), horizontal_offsets)
        assert "three_finger_swipe_right" in horizontal

    def test_unknown_for_ambiguous(self, classifier):
        """An ambiguous pose should return unknown or a low-confidence result."""
        lm = np.zeros((21, 3), dtype=np.float32)
        # All landmarks at origin — degenerate
        hand = _make_hand(lm)
        result = classifier.classify(hand)
        # Should not crash, and either return unknown or a low confidence
        assert isinstance(result.gesture, str)
