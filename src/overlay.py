"""
UI overlay rendering for the gesture recognition app.

Draws hand landmarks, gesture labels, confidence, FPS, recent motion, and
computer-control state onto the video frame using OpenCV drawing primitives.
"""

from __future__ import annotations

from typing import List, Optional

import cv2
import numpy as np

from .config import OverlayConfig
from .hand_tracker import HandData, LM
from .gesture_smoother import SmoothedResult


# MediaPipe hand connections for drawing skeleton lines.
HAND_CONNECTIONS = [
    (LM.WRIST, LM.THUMB_CMC), (LM.THUMB_CMC, LM.THUMB_MCP),
    (LM.THUMB_MCP, LM.THUMB_IP), (LM.THUMB_IP, LM.THUMB_TIP),
    (LM.WRIST, LM.INDEX_MCP), (LM.INDEX_MCP, LM.INDEX_PIP),
    (LM.INDEX_PIP, LM.INDEX_DIP), (LM.INDEX_DIP, LM.INDEX_TIP),
    (LM.WRIST, LM.MIDDLE_MCP), (LM.MIDDLE_MCP, LM.MIDDLE_PIP),
    (LM.MIDDLE_PIP, LM.MIDDLE_DIP), (LM.MIDDLE_DIP, LM.MIDDLE_TIP),
    (LM.WRIST, LM.RING_MCP), (LM.RING_MCP, LM.RING_PIP),
    (LM.RING_PIP, LM.RING_DIP), (LM.RING_DIP, LM.RING_TIP),
    (LM.WRIST, LM.PINKY_MCP), (LM.PINKY_MCP, LM.PINKY_PIP),
    (LM.PINKY_PIP, LM.PINKY_DIP), (LM.PINKY_DIP, LM.PINKY_TIP),
    (LM.INDEX_MCP, LM.MIDDLE_MCP), (LM.MIDDLE_MCP, LM.RING_MCP),
    (LM.RING_MCP, LM.PINKY_MCP),
]

# Gesture display names.
GESTURE_DISPLAY = {
    "open_palm": "Open Palm",
    "fist": "Fist",
    "thumbs_up": "Thumbs Up",
    "thumbs_down": "Thumbs Down",
    "peace": "Peace",
    "three_fingers": "Three Fingers",
    "pointing_index": "Pointing",
    "pinch": "Pinch",
    "swipe_left": "Swipe Left",
    "swipe_right": "Swipe Right",
    "open_palm_swipe_left": "Open Palm Swipe Left",
    "open_palm_swipe_right": "Open Palm Swipe Right",
    "open_palm_swipe_up": "Open Palm Swipe Up",
    "open_palm_swipe_down": "Open Palm Swipe Down",
    "fist_swipe_left": "Fist Swipe Left",
    "fist_swipe_right": "Fist Swipe Right",
    "fist_swipe_up": "Fist Swipe Up",
    "fist_swipe_down": "Fist Swipe Down",
    "two_finger_swipe_left": "Two-Finger Swipe Left",
    "two_finger_swipe_right": "Two-Finger Swipe Right",
    "two_finger_swipe_up": "Two-Finger Swipe Up",
    "two_finger_swipe_down": "Two-Finger Swipe Down",
    "three_finger_swipe_left": "Three-Finger Swipe Left",
    "three_finger_swipe_right": "Three-Finger Swipe Right",
    "three_finger_swipe_up": "Three-Finger Swipe Up",
    "three_finger_swipe_down": "Three-Finger Swipe Down",
    "open_palm_rotate_clockwise": "Open Palm Rotate CW",
    "open_palm_rotate_counterclockwise": "Open Palm Rotate CCW",
    "middle_pinch": "Middle Pinch",
    "l_shape": "L Shape",
    "horns": "Horns",
    "two_hand_spread": "Two-Hand Spread",
    "two_hand_pinch": "Two-Hand Pinch",
    "two_hand_swipe_up": "Two-Hand Swipe Up",
    "two_hand_swipe_down": "Two-Hand Swipe Down",
    "two_fist_spread": "Two-Fist Spread",
    "two_fist_compress": "Two-Fist Compress",
    "two_hand_rotate_clockwise": "Two-Hand Rotate CW",
    "two_hand_rotate_counterclockwise": "Two-Hand Rotate CCW",
    "two_open_palms_hold": "Emergency Two-Palm Hold",
    "frame_gesture": "Frame Gesture",
    "unknown": "Unknown",
}

MODE_DISPLAY = {
    "pointer": "Pointer / Default",
    "window": "Window",
    "media": "Media",
    "editing": "Editing",
    "system": "System",
}

class Overlay:
    """Renders visual overlays on the video frame."""

    def __init__(self, config: OverlayConfig) -> None:
        self._cfg = config

    def draw(
        self,
        frame: np.ndarray,
        hands: List[HandData],
        results: List[SmoothedResult],
        fps: float,
        recent_motion: Optional[str] = None,
        computer_control_enabled: bool = False,
        computer_control_armed: bool = False,
        last_action: Optional[str] = None,
        pointer_control_enabled: bool = False,
        active_mode: str = "pointer",
        recent_bimanual: Optional[str] = None,
        pointer_interaction: str = "Idle",
    ) -> np.ndarray:
        """
        Draw all overlays onto the frame.

        Args:
            frame: BGR image to draw on. Modified in place.
            hands: List of detected hands.
            results: Corresponding smoothed gesture results.
            fps: Current measured FPS.
            recent_motion: Most recently detected transient motion gesture.
            computer_control_enabled: Whether action execution is enabled.
            computer_control_armed: Whether gesture actions are armed.
            last_action: Most recently executed computer-control action.
            pointer_control_enabled: Whether continuous pointer movement is enabled.

        Returns:
            The annotated frame.
        """
        h, w = frame.shape[:2]

        for hand, result in zip(hands, results):
            if self._cfg.show_landmarks:
                self._draw_landmarks(frame, hand.landmarks_raw, w, h)

            if self._cfg.show_gesture_label or self._cfg.show_confidence:
                self._draw_label(frame, hand, result, w, h)

        if self._cfg.show_fps:
            self._draw_fps(frame, fps)

        if self._cfg.show_recent_motion:
            self._draw_recent_motion(frame, recent_motion)

        if self._cfg.show_computer_control_status:
            control_state = (
                "Enabled"
                if computer_control_enabled
                else "Disabled"
            )

            armed_state = (
                "Armed"
                if computer_control_armed
                else "Disarmed"
            )

            pointer_state = (
                "On"
                if pointer_control_enabled
                else "Off"
            )

            mode_name = MODE_DISPLAY.get(
                active_mode,
                active_mode,
            )

            bimanual_name = (
                GESTURE_DISPLAY.get(
                    recent_bimanual,
                    recent_bimanual,
                )
                if recent_bimanual
                else "None"
            )

            self._draw_text_box(
                frame,
                f"Control: {control_state} | {armed_state}",
                10,
                96,
                self._cfg.control_status_color,
            )

            self._draw_text_box(
                frame,
                f"Mode: {mode_name}",
                10,
                130,
                self._cfg.mode_status_color,
            )

            self._draw_text_box(
                frame,
                (
                    f"Pointer: {pointer_state} | "
                    f"{pointer_interaction}"
                ),
                10,
                164,
                self._cfg.pointer_status_color,
            )

            self._draw_text_box(
                frame,
                f"Two-hand: {bimanual_name}",
                10,
                198,
                self._cfg.bimanual_status_color,
            )

            self._draw_text_box(
                frame,
                f"Last action: {last_action or 'None'}",
                10,
                232,
                self._cfg.last_action_color,
            )

        self._draw_instructions(frame, len(hands))
        return frame

    def _draw_landmarks(
        self, frame: np.ndarray, raw: np.ndarray, w: int, h: int,
    ) -> None:
        """Draw hand skeleton and landmark dots."""
        pts = [(int(raw[i][0] * w), int(raw[i][1] * h)) for i in range(21)]

        for start_idx, end_idx in HAND_CONNECTIONS:
            cv2.line(
                frame, pts[start_idx], pts[end_idx],
                self._cfg.connection_color, 1, cv2.LINE_AA,
            )

        for pt in pts:
            cv2.circle(frame, pt, 3, self._cfg.landmark_color, -1, cv2.LINE_AA)

    def _draw_label(
        self,
        frame: np.ndarray,
        hand: HandData,
        result: SmoothedResult,
        w: int,
        h: int,
    ) -> None:
        """Draw gesture label and confidence near the hand."""
        wx = int(hand.landmarks_raw[LM.WRIST][0] * w)
        wy = int(hand.landmarks_raw[LM.WRIST][1] * h)

        display_name = GESTURE_DISPLAY.get(result.gesture, result.gesture)
        parts = []
        role = (
            "Dominant"
            if hand.handedness == "Right"
            else "Modifier"
        )

        parts.append(
            f"{hand.handedness}/{role}: {display_name}"
        )

        text = "  ".join(parts)
        if not text:
            return

        (tw, th), baseline = cv2.getTextSize(
            text, cv2.FONT_HERSHEY_SIMPLEX, self._cfg.font_scale, 2,
        )
        label_x = max(0, wx - tw // 2)
        label_y = max(th + 10, wy - 20)

        cv2.rectangle(
            frame,
            (label_x - 4, label_y - th - 4),
            (label_x + tw + 4, label_y + baseline + 4),
            (0, 0, 0), -1,
        )
        cv2.putText(
            frame, text,
            (label_x, label_y),
            cv2.FONT_HERSHEY_SIMPLEX, self._cfg.font_scale,
            self._cfg.label_color, 2, cv2.LINE_AA,
        )

    def _draw_fps(self, frame: np.ndarray, fps: float) -> None:
        """Draw FPS counter in the top-left corner."""
        self._draw_text_box(frame, f"FPS: {fps:.0f}", 10, 28, self._cfg.fps_color, scale=0.7)

    def _draw_recent_motion(self, frame: np.ndarray, recent_motion: Optional[str]) -> None:
        """Draw a persistent textbox for the most recently detected motion."""
        display_name = (
            GESTURE_DISPLAY.get(recent_motion, recent_motion)
            if recent_motion
            else "None"
        )
        self._draw_text_box(
            frame,
            f"Recent motion: {display_name}",
            10,
            62,
            self._cfg.recent_motion_color,
            scale=0.6,
        )

    def _draw_computer_control_status(
        self,
        frame: np.ndarray,
        enabled: bool,
        armed: bool,
        last_action: Optional[str],
        pointer_enabled: bool,
    ) -> None:
        """Draw current computer-control state and last executed action."""
        control_state = "Enabled" if enabled else "Disabled"
        armed_state = "Armed" if armed else "Disarmed"
        pointer_state = "Pointer On" if pointer_enabled else "Pointer Off"
        self._draw_text_box(
            frame,
            f"Control: {control_state} | {armed_state}",
            10,
            96,
            self._cfg.control_status_color,
            scale=0.6,
        )
        self._draw_text_box(
            frame,
            pointer_state,
            10,
            130,
            self._cfg.pointer_status_color,
            scale=0.6,
        )
        self._draw_text_box(
            frame,
            f"Last action: {last_action or 'None'}",
            10,
            164,
            self._cfg.last_action_color,
            scale=0.6,
        )

    def _draw_text_box(
        self,
        frame: np.ndarray,
        text: str,
        x: int,
        y: int,
        color: tuple,
        scale: float = 0.6,
        thickness: int = 2,
    ) -> None:
        """Draw readable text with a black background rectangle."""
        (tw, th), baseline = cv2.getTextSize(
            text, cv2.FONT_HERSHEY_SIMPLEX, scale, thickness,
        )
        cv2.rectangle(
            frame,
            (x - 5, y - th - 6),
            (x + tw + 5, y + baseline + 6),
            (0, 0, 0), -1,
        )
        cv2.putText(
            frame, text, (x, y),
            cv2.FONT_HERSHEY_SIMPLEX, scale,
            color, thickness, cv2.LINE_AA,
        )

    def _draw_instructions(self, frame: np.ndarray, num_hands: int) -> None:
        """Draw status bar at the bottom."""
        h, _ = frame.shape[:2]
        if num_hands == 0:
            text = "Show your hand  |  C: control  |  A: arm  |  P: pointer  |  Q/Esc: quit"
        else:
            text = f"{num_hands} hand(s) detected  |  C: control  |  A: arm  |  P: pointer  |  Q/Esc: quit"

        cv2.putText(
            frame, text, (10, h - 12),
            cv2.FONT_HERSHEY_SIMPLEX, 0.5,
            (180, 180, 180), 1, cv2.LINE_AA,
        )
