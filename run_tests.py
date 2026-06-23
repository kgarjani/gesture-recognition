#!/usr/bin/env python3
"""
Standalone test runner — works without pytest.
Runs all critical gesture recognition tests using plain asserts.
"""

import sys
import traceback
import numpy as np

# Add project root to path
sys.path.insert(0, ".")

from src.config import GestureConfig, SmootherConfig, AppConfig
from src.gesture_classifier import (
    GestureClassifier, angle_3pts, distance, detect_finger_extended,
)
from src.gesture_smoother import GestureSmoother
from src.hand_tracker import HandData, LM
from src.events import EventBus, GestureEvent


passed = 0
failed = 0


def run_test(name, fn):
    global passed, failed
    try:
        fn()
        print(f"  PASS  {name}")
        passed += 1
    except Exception as e:
        print(f"  FAIL  {name}")
        traceback.print_exc()
        failed += 1


def _make_hand(landmarks_norm, handedness="Right"):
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
        palm_size=palm_size * 0.1,
        wrist_raw=raw[LM.WRIST].copy(),
    )


def _make_shifted_hand(landmarks_norm, dx=0.0, dy=0.0, handedness="Right"):
    hand = _make_hand(landmarks_norm, handedness)
    offset = np.array([dx, dy, 0.0], dtype=np.float32)
    hand.landmarks_raw = hand.landmarks_raw + offset
    hand.wrist_raw = hand.landmarks_raw[LM.WRIST].copy()
    return hand


def _run_motion_sequence(classifier, landmarks_norm, offsets):
    gestures = []
    for dx, dy in offsets:
        gestures.append(classifier.classify(_make_shifted_hand(landmarks_norm, dx, dy)).gesture)
    return gestures


def _build_open_palm():
    lm = np.zeros((21, 3), dtype=np.float32)
    lm[LM.WRIST] = [0.0, 0.0, 0.0]
    lm[LM.THUMB_CMC] = [-0.3, -0.2, 0.0]
    lm[LM.INDEX_MCP] = [-0.2, -1.0, 0.0]
    lm[LM.MIDDLE_MCP] = [0.0, -1.0, 0.0]
    lm[LM.RING_MCP] = [0.2, -1.0, 0.0]
    lm[LM.PINKY_MCP] = [0.4, -0.9, 0.0]
    lm[LM.THUMB_MCP] = [-0.5, -0.5, 0.0]
    lm[LM.THUMB_IP] = [-0.7, -0.7, 0.0]
    lm[LM.THUMB_TIP] = [-0.9, -0.9, 0.0]
    lm[LM.INDEX_PIP] = [-0.2, -1.5, 0.0]
    lm[LM.INDEX_DIP] = [-0.2, -1.8, 0.0]
    lm[LM.INDEX_TIP] = [-0.2, -2.1, 0.0]
    lm[LM.MIDDLE_PIP] = [0.0, -1.5, 0.0]
    lm[LM.MIDDLE_DIP] = [0.0, -1.8, 0.0]
    lm[LM.MIDDLE_TIP] = [0.0, -2.1, 0.0]
    lm[LM.RING_PIP] = [0.2, -1.5, 0.0]
    lm[LM.RING_DIP] = [0.2, -1.8, 0.0]
    lm[LM.RING_TIP] = [0.2, -2.1, 0.0]
    lm[LM.PINKY_PIP] = [0.4, -1.3, 0.0]
    lm[LM.PINKY_DIP] = [0.4, -1.6, 0.0]
    lm[LM.PINKY_TIP] = [0.4, -1.9, 0.0]
    return lm


def _build_fist():
    lm = np.zeros((21, 3), dtype=np.float32)
    lm[LM.WRIST] = [0.0, 0.0, 0.0]
    lm[LM.THUMB_CMC] = [-0.2, -0.2, 0.0]
    lm[LM.INDEX_MCP] = [-0.2, -1.0, 0.0]
    lm[LM.MIDDLE_MCP] = [0.0, -1.0, 0.0]
    lm[LM.RING_MCP] = [0.2, -1.0, 0.0]
    lm[LM.PINKY_MCP] = [0.4, -0.9, 0.0]
    lm[LM.THUMB_MCP] = [-0.2, -0.4, 0.0]
    lm[LM.THUMB_IP] = [-0.1, -0.5, 0.0]
    lm[LM.THUMB_TIP] = [0.0, -0.5, 0.0]
    for mcp, pip, dip, tip in [
        (LM.INDEX_MCP, LM.INDEX_PIP, LM.INDEX_DIP, LM.INDEX_TIP),
        (LM.MIDDLE_MCP, LM.MIDDLE_PIP, LM.MIDDLE_DIP, LM.MIDDLE_TIP),
        (LM.RING_MCP, LM.RING_PIP, LM.RING_DIP, LM.RING_TIP),
        (LM.PINKY_MCP, LM.PINKY_PIP, LM.PINKY_DIP, LM.PINKY_TIP),
    ]:
        base = lm[mcp]
        lm[pip] = base + [0.0, -0.3, 0.0]
        lm[dip] = base + [0.1, -0.1, 0.0]
        lm[tip] = base + [0.1, 0.1, 0.0]
    return lm


def _build_peace():
    lm = _build_fist()
    lm[LM.INDEX_PIP] = [-0.2, -1.5, 0.0]
    lm[LM.INDEX_DIP] = [-0.2, -1.8, 0.0]
    lm[LM.INDEX_TIP] = [-0.2, -2.1, 0.0]
    lm[LM.MIDDLE_PIP] = [0.0, -1.5, 0.0]
    lm[LM.MIDDLE_DIP] = [0.0, -1.8, 0.0]
    lm[LM.MIDDLE_TIP] = [0.0, -2.1, 0.0]
    return lm


def _build_three_fingers():
    lm = _build_peace()
    lm[LM.RING_PIP] = [0.2, -1.5, 0.0]
    lm[LM.RING_DIP] = [0.2, -1.8, 0.0]
    lm[LM.RING_TIP] = [0.2, -2.1, 0.0]
    return lm


def _build_pointing_index():
    lm = _build_fist()
    lm[LM.INDEX_PIP] = [-0.2, -1.5, 0.0]
    lm[LM.INDEX_DIP] = [-0.2, -1.8, 0.0]
    lm[LM.INDEX_TIP] = [-0.2, -2.1, 0.0]
    return lm


def _build_thumbs_up():
    lm = _build_fist()
    lm[LM.THUMB_CMC] = [-0.2, -0.2, 0.0]
    lm[LM.THUMB_MCP] = [-0.4, -0.6, 0.0]
    lm[LM.THUMB_IP] = [-0.5, -1.2, 0.0]
    lm[LM.THUMB_TIP] = [-0.6, -1.8, 0.0]
    return lm


def _build_pinch():
    lm = _build_open_palm()
    pinch_point = np.array([-0.3, -1.5, 0.0])
    lm[LM.THUMB_TIP] = pinch_point
    lm[LM.INDEX_TIP] = pinch_point + [0.01, 0.01, 0.0]
    return lm


# ====== GEOMETRY TESTS ======

def test_angle_right():
    a = np.array([1.0, 0.0, 0.0])
    b = np.array([0.0, 0.0, 0.0])
    c = np.array([0.0, 1.0, 0.0])
    assert abs(angle_3pts(a, b, c) - 90.0) < 1.0

def test_angle_straight():
    a = np.array([-1.0, 0.0, 0.0])
    b = np.array([0.0, 0.0, 0.0])
    c = np.array([1.0, 0.0, 0.0])
    assert abs(angle_3pts(a, b, c) - 180.0) < 1.0

def test_angle_zero():
    a = np.array([1.0, 0.0, 0.0])
    b = np.array([0.0, 0.0, 0.0])
    c = np.array([2.0, 0.0, 0.0])
    assert abs(angle_3pts(a, b, c) - 0.0) < 1.0

def test_angle_degenerate():
    a = np.array([1.0, 0.0, 0.0])
    b = np.array([1.0, 0.0, 0.0])
    c = np.array([0.0, 1.0, 0.0])
    assert angle_3pts(a, b, c) == 0.0

def test_distance_zero():
    a = np.array([1.0, 2.0, 3.0])
    assert distance(a, a) == 0.0

def test_distance_unit():
    a = np.array([0.0, 0.0, 0.0])
    b = np.array([1.0, 0.0, 0.0])
    assert abs(distance(a, b) - 1.0) < 1e-6

def test_distance_3d():
    import math
    a = np.array([1.0, 2.0, 3.0])
    b = np.array([4.0, 6.0, 3.0])
    assert abs(distance(a, b) - 5.0) < 1e-6


# ====== GESTURE CLASSIFIER TESTS ======

def test_open_palm():
    clf = GestureClassifier(GestureConfig())
    hand = _make_hand(_build_open_palm())
    result = clf.classify(hand)
    assert result.gesture == "open_palm", f"Expected open_palm, got {result.gesture}"
    assert result.confidence > 0.5

def test_fist():
    clf = GestureClassifier(GestureConfig())
    hand = _make_hand(_build_fist())
    result = clf.classify(hand)
    assert result.gesture == "fist", f"Expected fist, got {result.gesture}"
    assert result.confidence > 0.5

def test_peace():
    clf = GestureClassifier(GestureConfig())
    hand = _make_hand(_build_peace())
    result = clf.classify(hand)
    assert result.gesture == "peace", f"Expected peace, got {result.gesture}"
    assert result.confidence > 0.5

def test_three_fingers():
    clf = GestureClassifier(GestureConfig())
    hand = _make_hand(_build_three_fingers())
    result = clf.classify(hand)
    assert result.gesture == "three_fingers", f"Expected three_fingers, got {result.gesture}"
    assert result.confidence > 0.5


def test_open_palm_vertical_swipe():
    clf = GestureClassifier(GestureConfig(motion_cooldown_frames=0))
    offsets = [(0.0, y) for y in [0.0, -0.025, -0.05, -0.075, -0.1, -0.13]]
    gestures = _run_motion_sequence(clf, _build_open_palm(), offsets)
    assert "open_palm_swipe_up" in gestures, gestures


def test_fist_horizontal_swipe():
    clf = GestureClassifier(GestureConfig(motion_cooldown_frames=0))
    offsets = [(x, 0.0) for x in [0.0, 0.025, 0.05, 0.075, 0.1, 0.13]]
    gestures = _run_motion_sequence(clf, _build_fist(), offsets)
    assert "fist_swipe_right" in gestures, gestures


def test_two_and_three_finger_swipes():
    cfg = GestureConfig(motion_cooldown_frames=0)

    two_vertical = _run_motion_sequence(
        GestureClassifier(cfg),
        _build_peace(),
        [(0.0, y) for y in [0.0, 0.025, 0.05, 0.075, 0.1, 0.13]],
    )
    assert "two_finger_swipe_down" in two_vertical, two_vertical

    two_horizontal = _run_motion_sequence(
        GestureClassifier(cfg),
        _build_peace(),
        [(x, 0.0) for x in [0.0, -0.025, -0.05, -0.075, -0.1, -0.13]],
    )
    assert "two_finger_swipe_left" in two_horizontal, two_horizontal

    three_vertical = _run_motion_sequence(
        GestureClassifier(cfg),
        _build_three_fingers(),
        [(0.0, y) for y in [0.0, -0.025, -0.05, -0.075, -0.1, -0.13]],
    )
    assert "three_finger_swipe_up" in three_vertical, three_vertical

    three_horizontal = _run_motion_sequence(
        GestureClassifier(cfg),
        _build_three_fingers(),
        [(x, 0.0) for x in [0.0, 0.025, 0.05, 0.075, 0.1, 0.13]],
    )
    assert "three_finger_swipe_right" in three_horizontal, three_horizontal

def test_pointing_index():
    clf = GestureClassifier(GestureConfig())
    hand = _make_hand(_build_pointing_index())
    result = clf.classify(hand)
    assert result.gesture == "pointing_index", f"Expected pointing_index, got {result.gesture}"
    assert result.confidence > 0.5

def test_thumbs_up():
    clf = GestureClassifier(GestureConfig())
    hand = _make_hand(_build_thumbs_up())
    result = clf.classify(hand)
    assert result.gesture == "thumbs_up", f"Expected thumbs_up, got {result.gesture}"
    assert result.confidence > 0.5

def test_pinch():
    clf = GestureClassifier(GestureConfig())
    hand = _make_hand(_build_pinch())
    result = clf.classify(hand)
    assert result.gesture == "pinch", f"Expected pinch, got {result.gesture}"
    assert result.confidence > 0.3

def test_unknown_degenerate():
    clf = GestureClassifier(GestureConfig())
    lm = np.zeros((21, 3), dtype=np.float32)
    hand = _make_hand(lm)
    result = clf.classify(hand)
    assert isinstance(result.gesture, str)


# ====== SMOOTHER TESTS ======

def test_smoother_stable_input():
    sm = GestureSmoother(SmootherConfig(window_size=5, min_agreement=0.5, debounce_frames=3))
    for _ in range(10):
        result = sm.smooth(0, "fist", 0.95)
    assert result.gesture == "fist"
    assert result.stable is True

def test_smoother_debounce():
    sm = GestureSmoother(SmootherConfig(window_size=5, min_agreement=0.5, debounce_frames=3))
    for _ in range(5):
        sm.smooth(0, "open_palm", 0.9)
    result = sm.smooth(0, "fist", 0.8)
    assert result.gesture == "open_palm", "Single frame flip should be debounced"

def test_smoother_sustained_change():
    sm = GestureSmoother(SmootherConfig(window_size=5, min_agreement=0.5, debounce_frames=3))
    for _ in range(5):
        sm.smooth(0, "open_palm", 0.9)
    for _ in range(10):
        result = sm.smooth(0, "fist", 0.9)
    assert result.gesture == "fist"

def test_smoother_independent_hands():
    sm = GestureSmoother(SmootherConfig(window_size=5, min_agreement=0.5, debounce_frames=3))
    for _ in range(5):
        sm.smooth(0, "fist", 0.9)
        sm.smooth(1, "peace", 0.9)
    r0 = sm.smooth(0, "fist", 0.9)
    r1 = sm.smooth(1, "peace", 0.9)
    assert r0.gesture == "fist"
    assert r1.gesture == "peace"


# ====== EVENT BUS TESTS ======

def test_event_bus_callback():
    bus = EventBus()
    received = []
    bus.register(lambda e: received.append(e))
    event = GestureEvent(
        timestamp=0.0, gesture="fist", hand_index=0,
        handedness="Right", confidence=0.9,
    )
    bus.emit(event)
    assert len(received) == 1
    assert received[0].gesture == "fist"

def test_event_bus_queue():
    bus = EventBus()
    event = GestureEvent(
        timestamp=0.0, gesture="peace", hand_index=0,
        handedness="Left", confidence=0.8,
    )
    bus.emit(event)
    polled = bus.poll()
    assert polled is not None
    assert polled.gesture == "peace"

def test_event_serialization():
    event = GestureEvent(
        timestamp=1234.5, gesture="thumbs_up", hand_index=0,
        handedness="Right", confidence=0.95,
    )
    d = event.to_dict()
    assert d["gesture"] == "thumbs_up"
    assert "landmarks_normalized" not in d


# ====== CONFIG TESTS ======

def test_config_roundtrip():
    import tempfile, os
    cfg = AppConfig()
    path = tempfile.mktemp(suffix=".json")
    try:
        cfg.save(path)
        loaded = AppConfig.load(path)
        assert loaded.camera.device_index == cfg.camera.device_index
        assert loaded.gesture.pinch_distance_ratio == cfg.gesture.pinch_distance_ratio
        assert loaded.overlay.label_color == cfg.overlay.label_color
    finally:
        os.unlink(path)


# ====== RUN ALL ======

if __name__ == "__main__":
    print("\n=== Geometry Tests ===")
    run_test("angle_right", test_angle_right)
    run_test("angle_straight", test_angle_straight)
    run_test("angle_zero", test_angle_zero)
    run_test("angle_degenerate", test_angle_degenerate)
    run_test("distance_zero", test_distance_zero)
    run_test("distance_unit", test_distance_unit)
    run_test("distance_3d", test_distance_3d)

    print("\n=== Gesture Classifier Tests ===")
    run_test("open_palm", test_open_palm)
    run_test("fist", test_fist)
    run_test("peace", test_peace)
    run_test("three_fingers", test_three_fingers)
    run_test("open_palm_vertical_swipe", test_open_palm_vertical_swipe)
    run_test("fist_horizontal_swipe", test_fist_horizontal_swipe)
    run_test("two_and_three_finger_swipes", test_two_and_three_finger_swipes)
    run_test("pointing_index", test_pointing_index)
    run_test("thumbs_up", test_thumbs_up)
    run_test("pinch", test_pinch)
    run_test("unknown_degenerate", test_unknown_degenerate)

    print("\n=== Smoother Tests ===")
    run_test("stable_input", test_smoother_stable_input)
    run_test("debounce", test_smoother_debounce)
    run_test("sustained_change", test_smoother_sustained_change)
    run_test("independent_hands", test_smoother_independent_hands)

    print("\n=== Event Bus Tests ===")
    run_test("callback", test_event_bus_callback)
    run_test("queue", test_event_bus_queue)
    run_test("serialization", test_event_serialization)

    print("\n=== Config Tests ===")
    run_test("roundtrip", test_config_roundtrip)

    print(f"\n{'='*40}")
    print(f"Results: {passed} passed, {failed} failed")
    if failed > 0:
        sys.exit(1)
    else:
        print("All tests passed!")
