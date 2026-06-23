"""Stable two-hand identities for right-dominant control."""

from __future__ import annotations

import itertools
from dataclasses import dataclass
from typing import Iterable

import numpy as np

from .hand_tracker import HandData


@dataclass
class _TrackState:
    track_id: int
    handedness: str
    wrist: np.ndarray | None = None
    last_seen_frame: int = -1


class HandIdentityTracker:
    """
    Assign stable identities:

    - track 0 = right/dominant hand
    - track 1 = left/modifier hand
    """

    def __init__(self, stale_frames: int = 20) -> None:
        self.stale_frames = max(1, int(stale_frames))
        self._frame = 0

        self._tracks = {
            0: _TrackState(
                track_id=0,
                handedness="Right",
            ),
            1: _TrackState(
                track_id=1,
                handedness="Left",
            ),
        }

    def assign(
        self,
        hands: list[HandData],
    ) -> list[HandData]:
        self._frame += 1

        if not hands:
            return hands

        track_ids = list(self._tracks)
        assignments = list(
            itertools.permutations(
                track_ids,
                len(hands),
            )
        )

        best = min(
            assignments,
            key=lambda ids: self._assignment_cost(
                hands,
                ids,
            ),
        )

        for hand, track_id in zip(hands, best):
            track = self._tracks[track_id]

            track.wrist = hand.wrist_raw[:2].astype(float)
            track.last_seen_frame = self._frame

            hand.hand_index = track_id
            hand.handedness = track.handedness

        return sorted(
            hands,
            key=lambda hand: hand.hand_index,
        )

    def _assignment_cost(
        self,
        hands: Iterable[HandData],
        track_ids: tuple[int, ...],
    ) -> float:
        cost = 0.0

        for hand, track_id in zip(hands, track_ids):
            track = self._tracks[track_id]
            detected_label = hand.handedness

            if detected_label != track.handedness:
                cost += 0.35

            fresh = (
                self._frame - track.last_seen_frame
                <= self.stale_frames
            )

            if track.wrist is not None and fresh:
                cost += 5.0 * float(
                    np.linalg.norm(
                        hand.wrist_raw[:2] - track.wrist
                    )
                )
            else:
                expected_x = (
                    0.65
                    if track.handedness == "Right"
                    else 0.35
                )

                cost += 0.15 * abs(
                    float(hand.wrist_raw[0]) - expected_x
                )

        return cost

    def reset(self) -> None:
        self._frame = 0

        for track in self._tracks.values():
            track.wrist = None
            track.last_seen_frame = -1