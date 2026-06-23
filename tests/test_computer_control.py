"""Tests for gesture-to-computer-control action bindings."""

from __future__ import annotations

import json

from src.computer_control import ComputerController
from src.events import GestureEvent


class FakeInputDriver:
    """Small PyAutoGUI-compatible fake for side-effect-free tests."""

    FAILSAFE = False
    PAUSE = 0.1
    MINIMUM_DURATION = 0.1

    def __init__(self) -> None:
        self.calls: list[tuple] = []
        self.size_calls = 0

    def hotkey(self, *keys: str) -> None:
        self.calls.append(("hotkey", *keys))

    def press(self, key: str) -> None:
        self.calls.append(("press", key))

    def scroll(self, clicks: int) -> None:
        self.calls.append(("scroll", clicks))

    def click(self, button: str = "left") -> None:
        self.calls.append(("click", button))

    def moveRel(self, xOffset: int, yOffset: int, duration: float = 0.0) -> None:
        self.calls.append(("moveRel", xOffset, yOffset, duration))

    def moveTo(self, x: int, y: int, duration: float = 0.0) -> None:
        self.calls.append(("moveTo", x, y, duration))

    def size(self) -> tuple[int, int]:
        self.size_calls += 1
        return (1000, 500)


def _write_config(tmp_path, data):
    path = tmp_path / "computer_control.json"
    path.write_text(json.dumps(data), encoding="utf-8")
    return path


def _base_config(**overrides):
    data = {
        "enabled": True,
        "require_armed": True,
        "armed": True,
        "global_cooldown_seconds": 0.0,
        "pointer": {
            "enabled": True,
            "movement_gesture": "pointing_index",
            "min_confidence": 0.5,
            "smoothing_alpha": 1.0,
            "dead_zone_pixels": 0.0,
            "camera_margin_x": 0.0,
            "camera_margin_y": 0.0,
            "invert_x": False,
            "invert_y": False,
            "max_updates_per_second": 0.0,
            "screen_size_cache_seconds": 2.0,
        },
        "bindings": {
            "open_palm_swipe_left": {
                "type": "hotkey",
                "keys": ["alt", "left"],
                "description": "Browser back",
                "min_confidence": 0.5,
                "cooldown_seconds": 0.0,
            },
            "open_palm_swipe_down": {
                "type": "scroll",
                "amount": -5,
                "description": "Scroll down",
                "min_confidence": 0.5,
                "cooldown_seconds": 0.0,
            },
            "fist_swipe_up": {
                "type": "key",
                "key": "volumeup",
                "description": "Volume up",
                "min_confidence": 0.5,
                "cooldown_seconds": 0.0,
            },
            "pinch": {
                "type": "click",
                "button": "left",
                "description": "Left click",
                "min_confidence": 0.5,
                "cooldown_seconds": 0.0,
            },
            "thumbs_down": {
                "type": "click",
                "button": "right",
                "description": "Right click",
                "min_confidence": 0.5,
                "cooldown_seconds": 0.0,
            },
        },
    }
    data.update(overrides)
    return data


def test_hotkey_binding_executes_when_enabled_and_armed(tmp_path):
    driver = FakeInputDriver()
    path = _write_config(tmp_path, _base_config())
    controller = ComputerController(path, input_driver=driver)

    result = controller.handle_gesture_name("open_palm_swipe_left", confidence=0.9)

    assert result.executed is True
    assert result.action_description == "Browser back"
    assert driver.calls == [("hotkey", "alt", "left")]
    assert driver.FAILSAFE is True
    assert driver.PAUSE == 0.0
    assert driver.MINIMUM_DURATION == 0.0


def test_scroll_binding_executes(tmp_path):
    driver = FakeInputDriver()
    path = _write_config(tmp_path, _base_config())
    controller = ComputerController(path, input_driver=driver)

    result = controller.handle_gesture_name("open_palm_swipe_down", confidence=0.9)

    assert result.executed is True
    assert driver.calls == [("scroll", -5)]


def test_key_binding_executes(tmp_path):
    driver = FakeInputDriver()
    path = _write_config(tmp_path, _base_config())
    controller = ComputerController(path, input_driver=driver)

    result = controller.handle_gesture_name("fist_swipe_up", confidence=0.9)

    assert result.executed is True
    assert driver.calls == [("press", "volumeup")]


def test_disabled_controller_does_not_execute(tmp_path):
    driver = FakeInputDriver()
    path = _write_config(tmp_path, _base_config(enabled=False))
    controller = ComputerController(path, input_driver=driver)

    result = controller.handle_gesture_name("open_palm_swipe_left", confidence=0.9)

    assert result.executed is False
    assert result.reason == "computer control disabled"
    assert driver.calls == []


def test_unarmed_controller_does_not_execute_when_arming_required(tmp_path):
    driver = FakeInputDriver()
    path = _write_config(tmp_path, _base_config(armed=False, require_armed=True))
    controller = ComputerController(path, input_driver=driver)

    result = controller.handle_gesture_name("open_palm_swipe_left", confidence=0.9)

    assert result.executed is False
    assert result.reason == "computer control not armed"
    assert driver.calls == []


def test_missing_binding_does_not_execute(tmp_path):
    driver = FakeInputDriver()
    path = _write_config(tmp_path, _base_config())
    controller = ComputerController(path, input_driver=driver)

    result = controller.handle_gesture_name("unknown_gesture", confidence=0.9)

    assert result.executed is False
    assert result.reason == "no binding for gesture"
    assert driver.calls == []


def test_low_confidence_does_not_execute(tmp_path):
    driver = FakeInputDriver()
    path = _write_config(tmp_path, _base_config())
    controller = ComputerController(path, input_driver=driver)

    result = controller.handle_gesture_name("open_palm_swipe_left", confidence=0.2)

    assert result.executed is False
    assert result.reason == "gesture confidence below binding threshold"
    assert driver.calls == []


def test_global_cooldown_blocks_second_action(tmp_path):
    driver = FakeInputDriver()
    path = _write_config(tmp_path, _base_config(global_cooldown_seconds=999.0))
    controller = ComputerController(path, input_driver=driver)

    first = controller.handle_gesture_name("open_palm_swipe_left", confidence=0.9)
    second = controller.handle_gesture_name("open_palm_swipe_down", confidence=0.9)

    assert first.executed is True
    assert second.executed is False
    assert second.reason == "global cooldown active"
    assert driver.calls == [("hotkey", "alt", "left")]


def test_handle_event_uses_event_gesture_and_confidence(tmp_path):
    driver = FakeInputDriver()
    path = _write_config(tmp_path, _base_config())
    controller = ComputerController(path, input_driver=driver)
    event = GestureEvent(
        timestamp=0.0,
        gesture="open_palm_swipe_left",
        hand_index=0,
        handedness="Right",
        confidence=0.9,
    )

    result = controller.handle_event(event)

    assert result.executed is True
    assert driver.calls == [("hotkey", "alt", "left")]


def test_left_click_binding_executes(tmp_path):
    driver = FakeInputDriver()
    path = _write_config(tmp_path, _base_config())
    controller = ComputerController(path, input_driver=driver)

    result = controller.handle_gesture_name("pinch", confidence=0.9)

    assert result.executed is True
    assert result.action_description == "Left click"
    assert driver.calls == [("click", "left")]


def test_right_click_binding_executes(tmp_path):
    driver = FakeInputDriver()
    path = _write_config(tmp_path, _base_config())
    controller = ComputerController(path, input_driver=driver)

    result = controller.handle_gesture_name("thumbs_down", confidence=0.9)

    assert result.executed is True
    assert result.action_description == "Right click"
    assert driver.calls == [("click", "right")]


def test_pointer_update_moves_mouse_when_enabled_armed_and_pointing(tmp_path):
    driver = FakeInputDriver()
    path = _write_config(tmp_path, _base_config())
    controller = ComputerController(path, input_driver=driver)

    result = controller.handle_pointer_update(
        normalized_x=0.25,
        normalized_y=0.50,
        gesture="pointing_index",
        confidence=0.9,
    )

    assert result.executed is True
    assert result.action_description == "Move mouse"
    assert driver.calls == [("moveTo", 250, 250, 0.0)]


def test_pointer_update_does_not_move_for_non_pointer_gesture(tmp_path):
    driver = FakeInputDriver()
    path = _write_config(tmp_path, _base_config())
    controller = ComputerController(path, input_driver=driver)

    result = controller.handle_pointer_update(
        normalized_x=0.25,
        normalized_y=0.50,
        gesture="open_palm",
        confidence=0.9,
    )

    assert result.executed is False
    assert result.reason == "not pointer movement gesture"
    assert driver.calls == []


def test_pointer_update_respects_disabled_pointer_mode(tmp_path):
    driver = FakeInputDriver()
    config = _base_config()
    config["pointer"]["enabled"] = False
    path = _write_config(tmp_path, config)
    controller = ComputerController(path, input_driver=driver)

    result = controller.handle_pointer_update(
        normalized_x=0.25,
        normalized_y=0.50,
        gesture="pointing_index",
        confidence=0.9,
    )

    assert result.executed is False
    assert result.reason == "pointer control disabled"
    assert driver.calls == []


def test_pointer_update_applies_camera_margin_mapping(tmp_path):
    driver = FakeInputDriver()
    config = _base_config()
    config["pointer"]["camera_margin_x"] = 0.10
    config["pointer"]["camera_margin_y"] = 0.10
    path = _write_config(tmp_path, config)
    controller = ComputerController(path, input_driver=driver)

    result = controller.handle_pointer_update(
        normalized_x=0.10,
        normalized_y=0.90,
        gesture="pointing_index",
        confidence=0.9,
    )

    assert result.executed is True
    assert driver.calls == [("moveTo", 0, 499, 0.0)]


def test_pointer_update_caches_screen_size(tmp_path):
    driver = FakeInputDriver()
    config = _base_config()
    path = _write_config(tmp_path, config)
    controller = ComputerController(path, input_driver=driver)

    first = controller.handle_pointer_update(
        normalized_x=0.25,
        normalized_y=0.50,
        gesture="pointing_index",
        confidence=0.9,
    )
    second = controller.handle_pointer_update(
        normalized_x=0.50,
        normalized_y=0.50,
        gesture="pointing_index",
        confidence=0.9,
    )

    assert first.executed is True
    assert second.executed is True
    assert driver.size_calls == 1


def test_pointer_update_can_be_rate_limited(tmp_path):
    driver = FakeInputDriver()
    config = _base_config()
    config["pointer"]["max_updates_per_second"] = 1.0
    path = _write_config(tmp_path, config)
    controller = ComputerController(path, input_driver=driver)

    first = controller.handle_pointer_update(
        normalized_x=0.25,
        normalized_y=0.50,
        gesture="pointing_index",
        confidence=0.9,
    )
    second = controller.handle_pointer_update(
        normalized_x=0.50,
        normalized_y=0.50,
        gesture="pointing_index",
        confidence=0.9,
    )

    assert first.executed is True
    assert second.executed is False
    assert second.reason == "pointer update throttled"
    assert driver.calls == [("moveTo", 250, 250, 0.0)]
