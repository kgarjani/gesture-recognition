"""Windows computer-control action layer for recognized gestures."""

from __future__ import annotations

import json
import logging
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

from .control_modes import ControlMode
from .events import GestureEvent

logger = logging.getLogger(__name__)


class InputDriver(Protocol):
    FAILSAFE: bool
    PAUSE: float
    MINIMUM_DURATION: float

    def hotkey(
        self,
        *keys: str,
    ) -> None: ...

    def press(
        self,
        key: str,
    ) -> None: ...

    def scroll(
        self,
        clicks: int,
    ) -> None: ...

    def hscroll(
        self,
        clicks: int,
    ) -> None: ...

    def click(
        self,
        button: str = "left",
    ) -> None: ...

    def mouseDown(
        self,
        button: str = "left",
    ) -> None: ...

    def mouseUp(
        self,
        button: str = "left",
    ) -> None: ...

    def moveRel(
        self,
        xOffset: int,
        yOffset: int,
        duration: float = 0.0,
    ) -> None: ...

    def moveTo(
        self,
        x: int,
        y: int,
        duration: float = 0.0,
    ) -> None: ...

    def size(self) -> tuple[int, int]: ...


@dataclass(frozen=True)
class ActionResult:
    executed: bool
    reason: str
    gesture: str | None = None
    action_description: str | None = None


class ComputerController:
    """
    Route default, mode-specific, pointer, and bimanual actions
    to Windows.
    """

    def __init__(
        self,
        config_path: str | Path = (
            "configs/computer_control.json"
        ),
        input_driver: InputDriver | None = None,
    ) -> None:
        self.config_path = Path(config_path)

        self.enabled = False
        self.require_armed = True
        self.armed = False

        self.global_cooldown_seconds = 0.20

        self.bindings: dict[
            str,
            dict[str, Any],
        ] = {}

        self.mode_bindings: dict[
            str,
            dict[str, dict[str, Any]],
        ] = {}

        self.bimanual_bindings: dict[
            str,
            dict[str, Any],
        ] = {}

        self.pointer_actions: dict[
            str,
            dict[str, Any],
        ] = {}

        self.mode_stable_frames = 5
        self.mode_release_grace_seconds = 0.20

        self.drag_hold_seconds = 0.40
        self.pointer_pause_hold_seconds = 1.50
        self.emergency_hold_seconds = 3.00
        self.destructive_hold_seconds = 1.50

        self.last_action_time = float("-inf")

        self.last_action_times: dict[
            str,
            float,
        ] = {}

        self.last_action_description: (
            str | None
        ) = None

        self.last_error: str | None = None

        self.pointer_enabled = False
        self.pointer_movement_gesture = (
            "pointing_index"
        )

        self.pointer_min_confidence = 0.65
        self.pointer_smoothing_alpha = 0.25
        self.pointer_dead_zone_pixels = 3.0
        self.pointer_camera_margin_x = 0.05
        self.pointer_camera_margin_y = 0.05
        self.pointer_invert_x = False
        self.pointer_invert_y = False

        self.pointer_max_updates_per_second = (
            20.0
        )

        self.pointer_screen_size_cache_seconds = (
            2.0
        )

        self.pointer_last_position: (
            tuple[float, float] | None
        ) = None

        self.pointer_last_update_time = (
            float("-inf")
        )

        self._cached_screen_size: (
            tuple[int, int] | None
        ) = None

        self._cached_screen_size_time = (
            float("-inf")
        )

        self._pressed_buttons: set[str] = set()

        self._driver = (
            input_driver
            if input_driver is not None
            else self._load_pyautogui()
        )

        if self._driver is not None:
            self._configure_input_driver(
                self._driver
            )

        self.load_config()

    def load_config(self) -> None:
        if not self.config_path.exists():
            self.enabled = False
            self.bindings = {}

            self.last_error = (
                "control config not found: "
                f"{self.config_path}"
            )

            logger.warning(self.last_error)
            return

        with self.config_path.open(
            "r",
            encoding="utf-8",
        ) as file:
            data = json.load(file)

        self.enabled = bool(
            data.get("enabled", False)
        )

        self.require_armed = bool(
            data.get("require_armed", True)
        )

        self.armed = bool(
            data.get("armed", False)
        )

        self.global_cooldown_seconds = max(
            0.0,
            float(
                data.get(
                    "global_cooldown_seconds",
                    0.20,
                )
            ),
        )

        self.bindings = dict(
            data.get("bindings", {})
        )

        self.mode_bindings = dict(
            data.get("mode_bindings", {})
        )

        self.bimanual_bindings = dict(
            data.get("bimanual_bindings", {})
        )

        self.pointer_actions = dict(
            data.get("pointer_actions", {})
        )

        modes = dict(
            data.get("modes", {})
        )

        self.mode_stable_frames = max(
            1,
            int(
                modes.get(
                    "stable_frames",
                    5,
                )
            ),
        )

        self.mode_release_grace_seconds = max(
            0.0,
            float(
                modes.get(
                    "release_grace_seconds",
                    0.20,
                )
            ),
        )

        gesture_state = dict(
            data.get("gesture_state", {})
        )

        self.drag_hold_seconds = max(
            0.05,
            float(
                gesture_state.get(
                    "drag_hold_seconds",
                    0.40,
                )
            ),
        )

        self.pointer_pause_hold_seconds = max(
            0.1,
            float(
                gesture_state.get(
                    "pointer_pause_hold_seconds",
                    1.50,
                )
            ),
        )

        self.emergency_hold_seconds = max(
            self.pointer_pause_hold_seconds,
            float(
                gesture_state.get(
                    "emergency_hold_seconds",
                    3.00,
                )
            ),
        )

        self.destructive_hold_seconds = max(
            0.25,
            float(
                gesture_state.get(
                    "destructive_hold_seconds",
                    1.50,
                )
            ),
        )

        pointer = dict(
            data.get("pointer", {})
        )

        self.pointer_enabled = bool(
            pointer.get("enabled", False)
        )

        self.pointer_movement_gesture = str(
            pointer.get(
                "movement_gesture",
                "pointing_index",
            )
        )

        self.pointer_min_confidence = float(
            pointer.get(
                "min_confidence",
                0.65,
            )
        )

        self.pointer_smoothing_alpha = (
            self._clamp(
                float(
                    pointer.get(
                        "smoothing_alpha",
                        0.25,
                    )
                ),
                0.01,
                1.0,
            )
        )

        self.pointer_dead_zone_pixels = max(
            0.0,
            float(
                pointer.get(
                    "dead_zone_pixels",
                    3.0,
                )
            ),
        )

        self.pointer_camera_margin_x = (
            self._clamp(
                float(
                    pointer.get(
                        "camera_margin_x",
                        0.05,
                    )
                ),
                0.0,
                0.45,
            )
        )

        self.pointer_camera_margin_y = (
            self._clamp(
                float(
                    pointer.get(
                        "camera_margin_y",
                        0.05,
                    )
                ),
                0.0,
                0.45,
            )
        )

        self.pointer_invert_x = bool(
            pointer.get("invert_x", False)
        )

        self.pointer_invert_y = bool(
            pointer.get("invert_y", False)
        )

        self.pointer_max_updates_per_second = max(
            0.0,
            float(
                pointer.get(
                    "max_updates_per_second",
                    20.0,
                )
            ),
        )

        self.pointer_screen_size_cache_seconds = (
            max(
                0.0,
                float(
                    pointer.get(
                        "screen_size_cache_seconds",
                        2.0,
                    )
                ),
            )
        )

        self.last_error = None

    @staticmethod
    def _load_pyautogui(
    ) -> InputDriver | None:
        try:
            import pyautogui  # type: ignore
        except Exception as exception:
            logger.warning(
                "PyAutoGUI unavailable; "
                "computer control disabled: %s",
                exception,
            )

            return None

        return pyautogui

    @staticmethod
    def _configure_input_driver(
        driver: InputDriver,
    ) -> None:
        driver.FAILSAFE = True

        if hasattr(driver, "PAUSE"):
            driver.PAUSE = 0.0

        if hasattr(
            driver,
            "MINIMUM_DURATION",
        ):
            driver.MINIMUM_DURATION = 0.0

    @property
    def can_control(self) -> bool:
        return (
            self.enabled
            and (
                not self.require_armed
                or self.armed
            )
            and self._driver is not None
        )

    def set_enabled(
        self,
        enabled: bool,
    ) -> None:
        self.enabled = enabled

        if not enabled:
            self.release_all_inputs()
            self.reset_pointer()

    def toggle_enabled(self) -> bool:
        self.set_enabled(
            not self.enabled
        )

        return self.enabled

    def set_armed(
        self,
        armed: bool,
    ) -> None:
        self.armed = armed

        if not armed:
            self.release_all_inputs()
            self.reset_pointer()

    def toggle_armed(self) -> bool:
        self.set_armed(
            not self.armed
        )

        return self.armed

    def toggle_pointer_enabled(self) -> bool:
        self.pointer_enabled = (
            not self.pointer_enabled
        )

        if not self.pointer_enabled:
            self.release_all_inputs()
            self.reset_pointer()

        return self.pointer_enabled

    def reset_pointer(self) -> None:
        self.pointer_last_position = None

        self.pointer_last_update_time = (
            float("-inf")
        )

    def release_all_inputs(self) -> None:
        if self._driver is None:
            self._pressed_buttons.clear()
            return

        for button in tuple(
            self._pressed_buttons
        ):
            try:
                self._driver.mouseUp(
                    button=button
                )
            except Exception:
                logger.exception(
                    "Failed to release "
                    "mouse button %s",
                    button,
                )

        self._pressed_buttons.clear()

    def handle_pointer_update(
        self,
        normalized_x: float,
        normalized_y: float,
        gesture: str,
        confidence: float = 1.0,
        allow_during_drag: bool = False,
    ) -> ActionResult:
        if not self.pointer_enabled:
            self.reset_pointer()

            return ActionResult(
                False,
                "pointer control disabled",
                gesture,
            )

        if not self.enabled:
            self.reset_pointer()

            return ActionResult(
                False,
                "computer control disabled",
                gesture,
            )

        if (
            self.require_armed
            and not self.armed
        ):
            self.reset_pointer()

            return ActionResult(
                False,
                "computer control not armed",
                gesture,
            )

        if self._driver is None:
            self.reset_pointer()

            return ActionResult(
                False,
                "input driver unavailable",
                gesture,
            )

        if (
            gesture
            != self.pointer_movement_gesture
            and not allow_during_drag
        ):
            self.reset_pointer()

            return ActionResult(
                False,
                "not pointer movement gesture",
                gesture,
            )

        if (
            confidence
            < self.pointer_min_confidence
            and not allow_during_drag
        ):
            self.reset_pointer()

            return ActionResult(
                False,
                "pointer confidence below threshold",
                gesture,
            )

        now = time.monotonic()

        if self._should_throttle_pointer_update(
            now
        ):
            return ActionResult(
                False,
                "pointer update throttled",
                gesture,
            )

        screen_width, screen_height = (
            self._get_screen_size(now)
        )

        target_x, target_y = (
            self._map_camera_to_screen(
                normalized_x,
                normalized_y,
                screen_width,
                screen_height,
            )
        )

        if self.pointer_last_position is None:
            smoothed_x = target_x
            smoothed_y = target_y
        else:
            previous_x, previous_y = (
                self.pointer_last_position
            )

            alpha = (
                self.pointer_smoothing_alpha
            )

            smoothed_x = (
                alpha * target_x
                + (1.0 - alpha) * previous_x
            )

            smoothed_y = (
                alpha * target_y
                + (1.0 - alpha) * previous_y
            )

            delta_x = (
                smoothed_x - previous_x
            )

            delta_y = (
                smoothed_y - previous_y
            )

            distance = (
                delta_x * delta_x
                + delta_y * delta_y
            ) ** 0.5

            if (
                distance
                < self.pointer_dead_zone_pixels
            ):
                return ActionResult(
                    False,
                    "pointer dead zone",
                    gesture,
                )

        self._driver.moveTo(
            int(round(smoothed_x)),
            int(round(smoothed_y)),
            duration=0.0,
        )

        self.pointer_last_position = (
            smoothed_x,
            smoothed_y,
        )

        self.pointer_last_update_time = now
        self.last_action_description = (
            "Move mouse"
        )

        self.last_error = None

        return ActionResult(
            True,
            "executed",
            gesture,
            "Move mouse",
        )

    def handle_event(
        self,
        event: GestureEvent,
    ) -> ActionResult:
        return self.handle_gesture_name(
            event.gesture,
            event.confidence,
        )

    def handle_gesture_name(
        self,
        gesture: str,
        confidence: float = 1.0,
    ) -> ActionResult:
        binding = self.bindings.get(
            gesture
        )

        return self._handle_binding(
            binding=binding,
            action_key=f"default:{gesture}",
            gesture=gesture,
            confidence=confidence,
        )

    def handle_mode_gesture(
        self,
        mode: ControlMode | str,
        gesture: str,
        confidence: float = 1.0,
    ) -> ActionResult:
        mode_name = (
            mode.value
            if isinstance(mode, ControlMode)
            else str(mode)
        )

        binding = (
            self.mode_bindings
            .get(mode_name, {})
            .get(gesture)
        )

        return self._handle_binding(
            binding=binding,
            action_key=(
                f"mode:{mode_name}:{gesture}"
            ),
            gesture=gesture,
            confidence=confidence,
        )

    def handle_bimanual_gesture(
        self,
        gesture: str,
        confidence: float = 1.0,
    ) -> ActionResult:
        binding = (
            self.bimanual_bindings.get(
                gesture
            )
        )

        return self._handle_binding(
            binding=binding,
            action_key=(
                f"bimanual:{gesture}"
            ),
            gesture=gesture,
            confidence=confidence,
        )

    def handle_pointer_action(
        self,
        action_name: str,
    ) -> ActionResult:
        binding = (
            self.pointer_actions.get(
                action_name
            )
        )

        return self._handle_binding(
            binding=binding,
            action_key=(
                f"pointer:{action_name}"
            ),
            gesture=action_name,
            confidence=1.0,
            apply_global_cooldown=False,
        )

    def _handle_binding(
        self,
        binding: dict[str, Any] | None,
        action_key: str,
        gesture: str,
        confidence: float,
        apply_global_cooldown: bool = True,
    ) -> ActionResult:
        if not self.enabled:
            return ActionResult(
                False,
                "computer control disabled",
                gesture,
            )

        if (
            self.require_armed
            and not self.armed
        ):
            return ActionResult(
                False,
                "computer control not armed",
                gesture,
            )

        if self._driver is None:
            return ActionResult(
                False,
                "input driver unavailable",
                gesture,
            )

        if binding is None:
            return ActionResult(
                False,
                "no binding for gesture",
                gesture,
            )

        minimum_confidence = float(
            binding.get(
                "min_confidence",
                0.0,
            )
        )

        if confidence < minimum_confidence:
            return ActionResult(
                False,
                "gesture confidence below "
                "binding threshold",
                gesture,
            )

        now = time.monotonic()

        if (
            apply_global_cooldown
            and now - self.last_action_time
            < self.global_cooldown_seconds
        ):
            return ActionResult(
                False,
                "global cooldown active",
                gesture,
            )

        cooldown = max(
            0.0,
            float(
                binding.get(
                    "cooldown_seconds",
                    0.0,
                )
            ),
        )

        last_action_time = (
            self.last_action_times.get(
                action_key,
                float("-inf"),
            )
        )

        if (
            now - last_action_time
            < cooldown
        ):
            return ActionResult(
                False,
                "binding cooldown active",
                gesture,
            )

        try:
            self._execute_binding(binding)
        except Exception as exception:
            self.last_error = str(exception)

            logger.exception(
                "Failed to execute action %s",
                action_key,
            )

            return ActionResult(
                False,
                "action execution failed: "
                f"{exception}",
                gesture,
            )

        if apply_global_cooldown:
            self.last_action_time = now

        self.last_action_times[
            action_key
        ] = now

        self.last_action_description = str(
            binding.get(
                "description",
                gesture,
            )
        )

        self.last_error = None

        return ActionResult(
            True,
            "executed",
            gesture,
            self.last_action_description,
        )

    def _execute_binding(
        self,
        binding: dict[str, Any],
    ) -> None:
        if self._driver is None:
            raise RuntimeError(
                "input driver unavailable"
            )

        action_type = str(
            binding.get("type")
        )

        if action_type == "hotkey":
            keys = [
                str(key)
                for key in binding["keys"]
            ]

            self._driver.hotkey(*keys)
            return

        if action_type == "key":
            self._driver.press(
                str(binding["key"])
            )
            return

        if action_type == "scroll":
            self._driver.scroll(
                int(binding["amount"])
            )
            return

        if action_type == "hscroll":
            self._driver.hscroll(
                int(binding["amount"])
            )
            return

        if action_type == "click":
            self._driver.click(
                button=str(
                    binding.get(
                        "button",
                        "left",
                    )
                )
            )
            return

        if action_type == "mouse_down":
            button = str(
                binding.get(
                    "button",
                    "left",
                )
            )

            if button not in self._pressed_buttons:
                self._driver.mouseDown(
                    button=button
                )

                self._pressed_buttons.add(
                    button
                )

            return

        if action_type == "mouse_up":
            button = str(
                binding.get(
                    "button",
                    "left",
                )
            )

            if button in self._pressed_buttons:
                self._driver.mouseUp(
                    button=button
                )

                self._pressed_buttons.discard(
                    button
                )

            return

        if action_type == "move_relative":
            self._driver.moveRel(
                int(binding.get("dx", 0)),
                int(binding.get("dy", 0)),
                duration=float(
                    binding.get(
                        "duration",
                        0.0,
                    )
                ),
            )
            return

        if action_type == "command":
            command = binding.get(
                "command"
            )

            if isinstance(command, str):
                subprocess.Popen([command])
            elif isinstance(command, list):
                subprocess.Popen(
                    [
                        str(part)
                        for part in command
                    ]
                )
            else:
                raise ValueError(
                    "command binding requires "
                    "a string or list"
                )

            return

        raise ValueError(
            "Unsupported action type: "
            f"{action_type}"
        )

    def _should_throttle_pointer_update(
        self,
        now: float,
    ) -> bool:
        if (
            self.pointer_max_updates_per_second
            <= 0.0
        ):
            return False

        minimum_interval = (
            1.0
            / self.pointer_max_updates_per_second
        )

        return (
            now
            - self.pointer_last_update_time
            < minimum_interval
        )

    def _get_screen_size(
        self,
        now: float,
    ) -> tuple[int, int]:
        if (
            self._cached_screen_size
            is not None
            and now
            - self._cached_screen_size_time
            < self.pointer_screen_size_cache_seconds
        ):
            return self._cached_screen_size

        if self._driver is None:
            raise RuntimeError(
                "input driver unavailable"
            )

        self._cached_screen_size = (
            self._driver.size()
        )

        self._cached_screen_size_time = now

        return self._cached_screen_size

    def _map_camera_to_screen(
        self,
        normalized_x: float,
        normalized_y: float,
        screen_width: int,
        screen_height: int,
    ) -> tuple[float, float]:
        x = self._normalize_with_margin(
            normalized_x,
            self.pointer_camera_margin_x,
        )

        y = self._normalize_with_margin(
            normalized_y,
            self.pointer_camera_margin_y,
        )

        if self.pointer_invert_x:
            x = 1.0 - x

        if self.pointer_invert_y:
            y = 1.0 - y

        return (
            x * max(screen_width - 1, 1),
            y * max(screen_height - 1, 1),
        )

    @classmethod
    def _normalize_with_margin(
        cls,
        value: float,
        margin: float,
    ) -> float:
        usable = max(
            1.0 - 2.0 * margin,
            1e-6,
        )

        return cls._clamp(
            (float(value) - margin) / usable,
            0.0,
            1.0,
        )

    @staticmethod
    def _clamp(
        value: float,
        minimum: float,
        maximum: float,
    ) -> float:
        return max(
            minimum,
            min(maximum, value),
        )

    def shutdown(self) -> None:
        self.release_all_inputs()
        self.reset_pointer()