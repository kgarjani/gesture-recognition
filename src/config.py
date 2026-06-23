"""
Configuration for the hand gesture recognition system.

All thresholds, tuning parameters, and runtime settings live here.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path


@dataclass
class CameraConfig:
    device_index: int = 0
    width: int = 640
    height: int = 480
    fps: int = 30
    mirror: bool = True


@dataclass
class HandTrackerConfig:
    max_num_hands: int = 2
    min_detection_confidence: float = 0.7
    min_tracking_confidence: float = 0.6
    model_complexity: int = 1


@dataclass
class GestureConfig:
    finger_extended_angle_threshold: float = 160.0
    finger_curled_angle_threshold: float = 100.0

    thumb_extended_ratio: float = 0.6

    pinch_distance_ratio: float = 0.18
    middle_pinch_distance_ratio: float = 0.18

    swipe_window_frames: int = 10
    swipe_min_displacement_ratio: float = 0.35
    swipe_max_vertical_ratio: float = 0.5

    motion_window_frames: int = 12
    motion_min_frames: int = 5
    motion_pose_agreement: float = 0.65
    motion_cooldown_frames: int = 10
    motion_max_orthogonal_ratio: float = 0.55

    side_swipe_min_displacement_ratio: float = 0.9
    vertical_swipe_min_displacement_ratio: float = 0.9

    rotation_min_degrees: float = 55.0
    rotation_max_translation_ratio: float = 1.0

    min_gesture_confidence: float = 0.5


@dataclass
class BimanualConfig:
    history_frames: int = 12
    min_frames: int = 5
    pose_agreement: float = 0.70
    cooldown_frames: int = 15

    spread_min_ratio: float = 0.80
    fist_spread_min_ratio: float = 0.75

    vertical_swipe_min_ratio: float = 0.80
    max_orthogonal_ratio: float = 0.55

    rotation_min_degrees: float = 35.0
    rotation_max_spread_ratio: float = 0.50

    emergency_hold_seconds: float = 1.50
    frame_hold_seconds: float = 0.80


@dataclass
class SmootherConfig:
    window_size: int = 5
    min_agreement: float = 0.5
    debounce_frames: int = 3


@dataclass
class OverlayConfig:
    show_landmarks: bool = True
    show_gesture_label: bool = True
    show_confidence: bool = True
    show_fps: bool = True
    show_recent_motion: bool = True
    show_computer_control_status: bool = True

    font_scale: float = 0.7

    label_color: tuple = (0, 255, 0)
    landmark_color: tuple = (0, 200, 255)
    connection_color: tuple = (200, 200, 200)
    fps_color: tuple = (255, 255, 0)
    recent_motion_color: tuple = (0, 255, 255)
    control_status_color: tuple = (255, 180, 0)
    last_action_color: tuple = (0, 200, 255)
    pointer_status_color: tuple = (255, 120, 255)
    mode_status_color: tuple = (120, 255, 120)
    bimanual_status_color: tuple = (255, 120, 120)


@dataclass
class LoggingConfig:
    enabled: bool = True
    log_file: str = "gesture_log.jsonl"
    log_events: bool = True
    log_fps: bool = False


@dataclass
class AppConfig:
    camera: CameraConfig = field(
        default_factory=CameraConfig,
    )

    hand_tracker: HandTrackerConfig = field(
        default_factory=HandTrackerConfig,
    )

    gesture: GestureConfig = field(
        default_factory=GestureConfig,
    )

    bimanual: BimanualConfig = field(
        default_factory=BimanualConfig,
    )

    smoother: SmootherConfig = field(
        default_factory=SmootherConfig,
    )

    overlay: OverlayConfig = field(
        default_factory=OverlayConfig,
    )

    logging: LoggingConfig = field(
        default_factory=LoggingConfig,
    )

    def to_dict(self) -> dict:
        return asdict(self)

    def save(
        self,
        path: str | Path,
    ) -> None:
        with open(
            path,
            "w",
            encoding="utf-8",
        ) as file:
            json.dump(
                self.to_dict(),
                file,
                indent=2,
            )

    @classmethod
    def load(
        cls,
        path: str | Path,
    ) -> "AppConfig":
        with open(
            path,
            "r",
            encoding="utf-8",
        ) as file:
            data = json.load(file)

        return cls._from_dict(data)

    @classmethod
    def _from_dict(
        cls,
        data: dict,
    ) -> "AppConfig":
        config = cls()

        if "camera" in data:
            config.camera = CameraConfig(
                **{
                    key: value
                    for key, value
                    in data["camera"].items()
                    if key
                    in CameraConfig.__dataclass_fields__
                }
            )

        if "hand_tracker" in data:
            config.hand_tracker = HandTrackerConfig(
                **{
                    key: value
                    for key, value
                    in data["hand_tracker"].items()
                    if key
                    in HandTrackerConfig.__dataclass_fields__
                }
            )

        if "gesture" in data:
            config.gesture = GestureConfig(
                **{
                    key: value
                    for key, value
                    in data["gesture"].items()
                    if key
                    in GestureConfig.__dataclass_fields__
                }
            )

        if "bimanual" in data:
            config.bimanual = BimanualConfig(
                **{
                    key: value
                    for key, value
                    in data["bimanual"].items()
                    if key
                    in BimanualConfig.__dataclass_fields__
                }
            )

        if "smoother" in data:
            config.smoother = SmootherConfig(
                **{
                    key: value
                    for key, value
                    in data["smoother"].items()
                    if key
                    in SmootherConfig.__dataclass_fields__
                }
            )

        if "overlay" in data:
            overlay_data = dict(
                data["overlay"]
            )

            color_keys = (
                "label_color",
                "landmark_color",
                "connection_color",
                "fps_color",
                "recent_motion_color",
                "control_status_color",
                "last_action_color",
                "pointer_status_color",
                "mode_status_color",
                "bimanual_status_color",
            )

            for color_key in color_keys:
                if (
                    color_key in overlay_data
                    and isinstance(
                        overlay_data[color_key],
                        list,
                    )
                ):
                    overlay_data[color_key] = tuple(
                        overlay_data[color_key]
                    )

            config.overlay = OverlayConfig(
                **{
                    key: value
                    for key, value
                    in overlay_data.items()
                    if key
                    in OverlayConfig.__dataclass_fields__
                }
            )

        if "logging" in data:
            config.logging = LoggingConfig(
                **{
                    key: value
                    for key, value
                    in data["logging"].items()
                    if key
                    in LoggingConfig.__dataclass_fields__
                }
            )

        return config