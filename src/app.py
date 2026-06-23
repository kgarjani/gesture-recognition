"""Main application orchestration for gesture-based Windows control."""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import List, Optional

import cv2

from .bimanual_gesture_classifier import (
    BimanualGestureClassifier,
)
from .camera import Camera
from .computer_control import (
    ActionResult,
    ComputerController,
)
from .config import AppConfig
from .control_modes import (
    ControlMode,
    ControlModeManager,
    normalize_mode_gesture,
)
from .events import EventBus, GestureEvent
from .gesture_classifier import (
    GestureClassifier,
    GestureResult,
)
from .gesture_smoother import (
    GestureSmoother,
    SmoothedResult,
)
from .gesture_state_machine import (
    HoldGestureTracker,
    PointerGestureController,
)
from .hand_identity_tracker import (
    HandIdentityTracker,
)
from .hand_tracker import (
    HandData,
    HandTracker,
    LM,
)
from .logging_utils import (
    GestureLogger,
    setup_console_logger,
)
from .overlay import Overlay

logger = setup_console_logger()


@dataclass
class _HandFrameState:
    hand: HandData
    raw: GestureResult
    displayed: SmoothedResult
    static_gesture: str


class GestureApp:
    """Real-time recognition and Windows control application."""

    def __init__(
        self,
        config: Optional[AppConfig] = None,
    ) -> None:
        self._config = config or AppConfig()

        self._camera = Camera(
            self._config.camera
        )

        self._tracker = HandTracker(
            self._config.hand_tracker
        )

        self._identity_tracker = (
            HandIdentityTracker()
        )

        self._classifier = GestureClassifier(
            self._config.gesture
        )

        self._bimanual_classifier = (
            BimanualGestureClassifier(
                self._config.bimanual
            )
        )

        self._smoother = GestureSmoother(
            self._config.smoother
        )

        self._overlay = Overlay(
            self._config.overlay
        )

        self._event_bus = EventBus()

        self._gesture_logger = GestureLogger(
            self._config.logging
        )

        self._computer_controller = (
            ComputerController()
        )

        self._mode_manager = (
            ControlModeManager(
                stable_frames=(
                    self._computer_controller
                    .mode_stable_frames
                ),
                release_grace_seconds=(
                    self._computer_controller
                    .mode_release_grace_seconds
                ),
            )
        )

        self._pointer_gestures = (
            PointerGestureController(
                drag_hold_seconds=(
                    self._computer_controller
                    .drag_hold_seconds
                )
            )
        )

        self._hold_tracker = (
            HoldGestureTracker()
        )

        self._running = False

        self._prev_gestures: dict[
            int,
            str,
        ] = {}

        self._prev_control_gesture: (
            Optional[str]
        ) = None

        self._active_mode = (
            ControlMode.POINTER
        )

        self._last_motion: Optional[str] = None
        self._last_bimanual: Optional[str] = None
        self._last_action: Optional[str] = None

        self._pointer_interaction = "Idle"

    @property
    def event_bus(self) -> EventBus:
        return self._event_bus

    @property
    def computer_controller(
        self,
    ) -> ComputerController:
        return self._computer_controller

    def run(self) -> None:
        logger.info(
            "Starting Gesture Recognition App..."
        )

        if not self._camera.open():
            logger.error(
                "Failed to open camera "
                "(device %s).",
                self._config.camera.device_index,
            )
            return

        logger.info(
            "Camera opened "
            "(device %s, %sx%s)",
            self._config.camera.device_index,
            self._config.camera.width,
            self._config.camera.height,
        )

        logger.info(
            "Q/Esc: quit | "
            "C: control | "
            "A: arm | "
            "P: pointer"
        )

        self._running = True
        consecutive_failures = 0

        try:
            while self._running:
                ok, frame = self._camera.read()

                if not ok:
                    consecutive_failures += 1

                    if consecutive_failures > 30:
                        logger.error(
                            "Camera connection lost. "
                            "Exiting."
                        )
                        break

                    continue

                consecutive_failures = 0

                hands = (
                    self._identity_tracker.assign(
                        self._tracker.process(frame)
                    )
                )

                states = self._recognize(hands)

                self._update_control(states)

                self._overlay.draw(
                    frame=frame,
                    hands=hands,
                    results=[
                        state.displayed
                        for state in states
                    ],
                    fps=self._camera.fps,
                    recent_motion=self._last_motion,
                    computer_control_enabled=(
                        self._computer_controller
                        .enabled
                    ),
                    computer_control_armed=(
                        self._computer_controller
                        .armed
                    ),
                    last_action=self._last_action,
                    pointer_control_enabled=(
                        self._computer_controller
                        .pointer_enabled
                    ),
                    active_mode=(
                        self._active_mode.value
                    ),
                    recent_bimanual=(
                        self._last_bimanual
                    ),
                    pointer_interaction=(
                        self._pointer_interaction
                    ),
                )

                cv2.imshow(
                    "Gesture Recognition",
                    frame,
                )

                key = cv2.waitKey(1) & 0xFF

                if key in (
                    ord("q"),
                    ord("Q"),
                    27,
                ):
                    break

                if key in (
                    ord("c"),
                    ord("C"),
                ):
                    enabled = (
                        self._computer_controller
                        .toggle_enabled()
                    )

                    logger.info(
                        "Computer control enabled: %s",
                        enabled,
                    )

                if key in (
                    ord("a"),
                    ord("A"),
                ):
                    armed = (
                        self._computer_controller
                        .toggle_armed()
                    )

                    logger.info(
                        "Computer control armed: %s",
                        armed,
                    )

                if key in (
                    ord("p"),
                    ord("P"),
                ):
                    pointer_enabled = (
                        self._computer_controller
                        .toggle_pointer_enabled()
                    )

                    logger.info(
                        "Pointer control enabled: %s",
                        pointer_enabled,
                    )

        except KeyboardInterrupt:
            logger.info(
                "Interrupted by user."
            )
        finally:
            self._shutdown()

    def _recognize(
        self,
        hands: List[HandData],
    ) -> List[_HandFrameState]:
        states: List[
            _HandFrameState
        ] = []

        active_indices = {
            hand.hand_index
            for hand in hands
        }

        for hand in hands:
            raw = self._classifier.classify(
                hand
            )

            static_gesture = (
                raw.static_gesture
                or (
                    raw.gesture
                    if not raw.is_motion
                    else "unknown"
                )
            )

            if raw.is_motion:
                displayed = SmoothedResult(
                    gesture=raw.gesture,
                    confidence=raw.confidence,
                    raw_gesture=raw.gesture,
                    stable=True,
                )

                self._last_motion = (
                    raw.gesture
                )
            else:
                displayed = (
                    self._smoother.smooth(
                        hand.hand_index,
                        raw.gesture,
                        raw.confidence,
                    )
                )

            state = _HandFrameState(
                hand=hand,
                raw=raw,
                displayed=displayed,
                static_gesture=static_gesture,
            )

            states.append(state)

            self._emit_recognition_event(
                state
            )

        for hand_index in list(
            self._prev_gestures
        ):
            if hand_index not in active_indices:
                self._smoother.reset(
                    hand_index
                )

                del self._prev_gestures[
                    hand_index
                ]

        return states

    def _emit_recognition_event(
        self,
        state: _HandFrameState,
    ) -> None:
        gesture = state.displayed.gesture

        previous = self._prev_gestures.get(
            state.hand.hand_index
        )

        should_emit = (
            state.raw.is_motion
            or gesture != previous
        )

        if not should_emit:
            return

        if gesture != "unknown":
            event = GestureEvent(
                timestamp=time.time(),
                gesture=gesture,
                hand_index=(
                    state.hand.hand_index
                ),
                handedness=(
                    state.hand.handedness
                ),
                confidence=(
                    state.displayed.confidence
                ),
            )

            self._event_bus.emit(event)
            self._gesture_logger.log_event(
                event
            )

        self._prev_gestures[
            state.hand.hand_index
        ] = gesture

    def _update_control(
        self,
        states: List[_HandFrameState],
    ) -> None:
        now = time.monotonic()

        by_index = {
            state.hand.hand_index: state
            for state in states
        }

        right = by_index.get(0)
        left = by_index.get(1)

        mode_update = (
            self._mode_manager.update(
                modifier_gesture=(
                    left.static_gesture
                    if left
                    else None
                ),
                modifier_visible=(
                    left is not None
                ),
                now=now,
            )
        )

        if mode_update.changed:
            self._active_mode = (
                mode_update.mode
            )

            self._prev_control_gesture = (
                right.static_gesture
                if right is not None
                else None
            )

            self._release_pointer_gesture_state()
        else:
            self._active_mode = (
                mode_update.mode
            )

        bimanual = (
            self._bimanual_classifier.update(
                left=(
                    left.hand
                    if left
                    else None
                ),
                right=(
                    right.hand
                    if right
                    else None
                ),
                left_pose=(
                    left.static_gesture
                    if left
                    else None
                ),
                right_pose=(
                    right.static_gesture
                    if right
                    else None
                ),
                now=now,
            )
        )

        if bimanual is not None:
            self._last_bimanual = (
                bimanual.gesture
            )

            if (
                bimanual.gesture
                == "two_open_palms_hold"
            ):
                self._computer_controller.set_armed(
                    False
                )

                self._release_pointer_gesture_state()

                self._last_action = (
                    "Emergency disarm"
                )
            else:
                self._record_action(
                    self._computer_controller
                    .handle_bimanual_gesture(
                        bimanual.gesture,
                        bimanual.confidence,
                    )
                )

            return

        if right is None:
            self._release_pointer_gesture_state()
            self._hold_tracker.reset()
            self._prev_control_gesture = None
            return

        self._process_global_holds(
            right,
            now,
        )

        if (
            self._active_mode
            == ControlMode.POINTER
        ):
            self._process_pointer_mode(
                right,
                now,
            )
        else:
            self._process_modifier_mode(
                right,
                now,
            )

    def _process_global_holds(
        self,
        right: _HandFrameState,
        now: float,
    ) -> None:
        open_palm = (
            right.static_gesture
            == "open_palm"
        )

        pause_active = (
            open_palm
            and self._active_mode
            == ControlMode.POINTER
        )

        if self._hold_tracker.update(
            name="pointer_pause",
            active=pause_active,
            hold_seconds=(
                self._computer_controller
                .pointer_pause_hold_seconds
            ),
            now=now,
        ):
            if (
                self._computer_controller
                .pointer_enabled
            ):
                self._computer_controller.toggle_pointer_enabled()

                self._last_action = (
                    "Pointer paused"
                )

        if self._hold_tracker.update(
            name="emergency_disarm",
            active=open_palm,
            hold_seconds=(
                self._computer_controller
                .emergency_hold_seconds
            ),
            now=now,
        ):
            self._computer_controller.set_armed(
                False
            )

            self._release_pointer_gesture_state()

            self._last_action = (
                "Emergency disarm"
            )

    def _process_pointer_mode(
        self,
        right: _HandFrameState,
        now: float,
    ) -> None:
        pointer_events = (
            self._pointer_gestures.update(
                right.static_gesture,
                now,
            )
        )

        for pointer_event in pointer_events:
            self._pointer_interaction = (
                pointer_event
                .event_type
                .value
            )

            self._record_action(
                self._computer_controller
                .handle_pointer_action(
                    pointer_event
                    .event_type
                    .value
                )
            )

        pointer_result = (
            self._computer_controller
            .handle_pointer_update(
                normalized_x=float(
                    right.hand.landmarks_raw[
                        LM.INDEX_TIP
                    ][0]
                ),
                normalized_y=float(
                    right.hand.landmarks_raw[
                        LM.INDEX_TIP
                    ][1]
                ),
                gesture=(
                    right.static_gesture
                ),
                confidence=(
                    right.raw.confidence
                ),
                allow_during_drag=(
                    self._pointer_gestures
                    .dragging
                ),
            )
        )

        if pointer_result.executed:
            self._last_action = (
                pointer_result
                .action_description
            )

            self._pointer_interaction = (
                "Dragging"
                if self._pointer_gestures.dragging
                else "Moving"
            )
        elif not self._pointer_gestures.dragging:
            self._pointer_interaction = "Idle"

        control_gesture = (
            right.raw.gesture
            if right.raw.is_motion
            else right.displayed.gesture
        )

        changed = (
            control_gesture
            != self._prev_control_gesture
        )

        if right.raw.is_motion or changed:
            if control_gesture not in {
                "unknown",
                "pinch",
                "pointing_index",
            }:
                self._record_action(
                    self._computer_controller
                    .handle_gesture_name(
                        control_gesture,
                        right.displayed.confidence,
                    )
                )

            self._prev_control_gesture = (
                control_gesture
            )

    def _process_modifier_mode(
        self,
        right: _HandFrameState,
        now: float,
    ) -> None:
        self._release_pointer_gesture_state()
        self._computer_controller.reset_pointer()

        hold_gesture: Optional[str] = None

        if (
            self._active_mode
            in {
                ControlMode.WINDOW,
                ControlMode.SYSTEM,
            }
            and right.static_gesture == "fist"
        ):
            hold_gesture = "fist_hold"
        elif (
            self._active_mode
            == ControlMode.EDITING
            and right.static_gesture
            == "open_palm"
        ):
            hold_gesture = (
                "open_palm_hold"
            )

        active_hold_name = (
            f"mode:{self._active_mode.value}:"
            f"{hold_gesture}"
            if hold_gesture is not None
            else None
        )

        hold_names = (
            "mode:window:fist_hold",
            "mode:system:fist_hold",
            "mode:editing:open_palm_hold",
        )

        for name in hold_names:
            if name != active_hold_name:
                self._hold_tracker.reset(
                    name
                )

        if (
            active_hold_name is not None
            and self._hold_tracker.update(
                name=active_hold_name,
                active=True,
                hold_seconds=(
                    self._computer_controller
                    .destructive_hold_seconds
                ),
                now=now,
            )
        ):
            self._record_action(
                self._computer_controller
                .handle_mode_gesture(
                    self._active_mode,
                    hold_gesture,
                    1.0,
                )
            )

        control_gesture = (
            right.raw.gesture
            if right.raw.is_motion
            else right.displayed.gesture
        )

        normalized = normalize_mode_gesture(
            control_gesture
        )

        changed = (
            normalized
            != self._prev_control_gesture
        )

        if right.raw.is_motion or changed:
            if normalized != "unknown":
                self._record_action(
                    self._computer_controller
                    .handle_mode_gesture(
                        self._active_mode,
                        normalized,
                        right.displayed.confidence,
                    )
                )

            self._prev_control_gesture = (
                normalized
            )

    def _release_pointer_gesture_state(
        self,
    ) -> None:
        events = (
            self._pointer_gestures.reset()
        )

        for pointer_event in events:
            self._record_action(
                self._computer_controller
                .handle_pointer_action(
                    pointer_event
                    .event_type
                    .value
                )
            )

        self._pointer_interaction = "Idle"

    def _record_action(
        self,
        result: ActionResult,
    ) -> None:
        if not result.executed:
            return

        self._last_action = (
            result.action_description
        )

        logger.info(
            "Computer action executed "
            "from %s: %s",
            result.gesture,
            result.action_description,
        )

    def _shutdown(self) -> None:
        self._running = False

        self._release_pointer_gesture_state()
        self._computer_controller.shutdown()

        self._camera.release()
        self._tracker.close()
        self._gesture_logger.close()

        cv2.destroyAllWindows()

        logger.info(
            "Application shut down cleanly."
        )

    def stop(self) -> None:
        self._running = False