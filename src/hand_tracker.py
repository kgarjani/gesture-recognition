"""
Hand landmark detection using MediaPipe Hands.

Extracts and normalizes hand landmarks into a canonical coordinate system
suitable for gesture classification.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional, Tuple

import cv2
import mediapipe as mp
import numpy as np

from .config import HandTrackerConfig


# MediaPipe hand landmark indices
class LM:
    """Named constants for the 21 MediaPipe hand landmarks."""
    WRIST = 0
    THUMB_CMC = 1
    THUMB_MCP = 2
    THUMB_IP = 3
    THUMB_TIP = 4
    INDEX_MCP = 5
    INDEX_PIP = 6
    INDEX_DIP = 7
    INDEX_TIP = 8
    MIDDLE_MCP = 9
    MIDDLE_PIP = 10
    MIDDLE_DIP = 11
    MIDDLE_TIP = 12
    RING_MCP = 13
    RING_PIP = 14
    RING_DIP = 15
    RING_TIP = 16
    PINKY_MCP = 17
    PINKY_PIP = 18
    PINKY_DIP = 19
    PINKY_TIP = 20


@dataclass
class HandData:
    """
    Processed data for one detected hand.

    Attributes:
        landmarks_raw: (21, 3) array of raw normalized landmarks from MediaPipe (0-1 range).
        landmarks_norm: (21, 3) array of landmarks normalized relative to wrist,
                        scaled by palm size. Origin at wrist, units in palm-widths.
        handedness: "Left" or "Right" as reported by MediaPipe.
        hand_index: 0-based index for this hand in the current frame.
        palm_size: Euclidean distance from wrist to middle MCP in raw coords.
        wrist_raw: (3,) raw wrist position for centroid tracking.
    """
    landmarks_raw: np.ndarray
    landmarks_norm: np.ndarray
    handedness: str
    hand_index: int
    palm_size: float
    wrist_raw: np.ndarray


class HandTracker:
    """Wraps MediaPipe Hands to produce normalized hand data."""

    def __init__(self, config: HandTrackerConfig) -> None:
        self._config = config
        self._mp_hands = mp.solutions.hands
        self._hands = self._mp_hands.Hands(
            static_image_mode=False,
            max_num_hands=config.max_num_hands,
            min_detection_confidence=config.min_detection_confidence,
            min_tracking_confidence=config.min_tracking_confidence,
            model_complexity=config.model_complexity,
        )

    def process(self, frame_bgr: np.ndarray) -> List[HandData]:
        """
        Detect hands in a BGR frame and return normalized hand data.

        Args:
            frame_bgr: OpenCV BGR image (H, W, 3).

        Returns:
            List of HandData, one per detected hand (up to max_num_hands).
        """
        frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        results = self._hands.process(frame_rgb)

        if not results.multi_hand_landmarks:
            return []

        hands: List[HandData] = []
        for idx, (hand_lm, hand_info) in enumerate(
            zip(results.multi_hand_landmarks, results.multi_handedness)
        ):
            raw = self._extract_raw(hand_lm)
            palm_size = self._compute_palm_size(raw)
            norm = self._normalize(raw, palm_size)
            # MediaPipe reports handedness from the camera's perspective.
            # When mirrored, "Left" in MediaPipe = user's left hand, which is correct.
            handedness = hand_info.classification[0].label
            hands.append(HandData(
                landmarks_raw=raw,
                landmarks_norm=norm,
                handedness=handedness,
                hand_index=idx,
                palm_size=palm_size,
                wrist_raw=raw[LM.WRIST].copy(),
            ))

        return hands

    @staticmethod
    def _extract_raw(hand_landmarks) -> np.ndarray:
        """Convert MediaPipe landmarks to (21, 3) numpy array."""
        pts = np.array(
            [(lm.x, lm.y, lm.z) for lm in hand_landmarks.landmark],
            dtype=np.float32,
        )
        return pts

    @staticmethod
    def _compute_palm_size(raw: np.ndarray) -> float:
        """Palm size = distance from wrist to middle finger MCP."""
        d = np.linalg.norm(raw[LM.MIDDLE_MCP] - raw[LM.WRIST])
        return float(max(d, 1e-6))  # avoid division by zero

    @staticmethod
    def _normalize(raw: np.ndarray, palm_size: float) -> np.ndarray:
        """
        Normalize landmarks:
        - Translate so wrist is at origin.
        - Scale by 1/palm_size so distances are in palm-width units.
        """
        norm = (raw - raw[LM.WRIST]) / palm_size
        return norm

    def close(self) -> None:
        """Release MediaPipe resources."""
        self._hands.close()

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass
