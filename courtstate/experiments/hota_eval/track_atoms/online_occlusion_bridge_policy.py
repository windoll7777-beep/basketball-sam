"""Pure event-driven policy for bounded SAM2 occlusion assistance.

The policy deliberately does not run SAM2 and does not assign identity.  It
turns a stream of tracker observations into bounded bridge requests while
preserving team/identity provenance and explicit absent/pending states.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal


@dataclass(frozen=True)
class PlayerObservation:
    track_id: int
    bbox: tuple[float, float, float, float]


@dataclass(frozen=True)
class BridgeRequest:
    event_id: str
    trigger_frame: int
    seed_frame: int
    start_frame: int
    end_frame: int
    affected_track_ids: tuple[int, ...]
    reason: Literal["tracker_loss_after_overlap", "identity_conflict_after_overlap"]
    identity_assignment_allowed: bool = False
    advisory_only: bool = True


@dataclass
class _PairState:
    repeat: int = 0
    last_overlap_frame: int = -1
    active_until: int = -1


def _area(box: tuple[float, float, float, float]) -> float:
    return max(0.0, box[2] - box[0]) * max(0.0, box[3] - box[1])


def symmetric_ioa(
    left: tuple[float, float, float, float],
    right: tuple[float, float, float, float],
) -> float:
    x1, y1 = max(left[0], right[0]), max(left[1], right[1])
    x2, y2 = min(left[2], right[2]), min(left[3], right[3])
    intersection = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    return max(intersection / max(_area(left), 1.0), intersection / max(_area(right), 1.0))


@dataclass
class OnlineOcclusionBridgePolicy:
    """Emit local SAM2 work only after a repeated tracker overlap event."""

    overlap_threshold: float = 0.25
    minimum_repeat_frames: int = 3
    frames_before: int = 10
    frames_after: int = 20
    trigger_grace_frames: int = 3
    _pairs: dict[tuple[int, int], _PairState] = field(default_factory=dict, init=False)
    _track_active_until: dict[int, int] = field(default_factory=dict, init=False)

    def __post_init__(self) -> None:
        if not 0.0 < self.overlap_threshold <= 1.0:
            raise ValueError("overlap_threshold must be in (0,1]")
        if self.minimum_repeat_frames < 2 or self.frames_before < 0 or self.frames_after < 1 or self.trigger_grace_frames < 1:
            raise ValueError("invalid bounded bridge parameters")

    def update(
        self,
        frame_idx: int,
        observations: list[PlayerObservation],
        *,
        appearance_conflict_track_ids: frozenset[int] = frozenset(),
    ) -> list[BridgeRequest]:
        if frame_idx < 0:
            raise ValueError("frame_idx must be non-negative")
        ids = [row.track_id for row in observations]
        if len(ids) != len(set(ids)):
            raise ValueError("duplicate track_id in frame")

        overlaps: set[tuple[int, int]] = set()
        by_id = {row.track_id: row for row in observations}
        for index, left_id in enumerate(sorted(by_id)):
            for right_id in sorted(by_id)[index + 1 :]:
                if symmetric_ioa(by_id[left_id].bbox, by_id[right_id].bbox) >= self.overlap_threshold:
                    overlaps.add((left_id, right_id))

        for pair in sorted(overlaps):
            state = self._pairs.setdefault(pair, _PairState())
            state.repeat = state.repeat + 1 if state.last_overlap_frame == frame_idx - 1 else 1
            state.last_overlap_frame = frame_idx

        requests = []
        visible_ids = set(by_id)
        for pair, state in sorted(self._pairs.items()):
            if state.repeat < self.minimum_repeat_frames:
                continue
            age = frame_idx - state.last_overlap_frame
            lost = 0 < age <= self.trigger_grace_frames and any(track_id not in visible_ids for track_id in pair)
            conflict = 0 <= age <= self.trigger_grace_frames and bool(set(pair) & set(appearance_conflict_track_ids))
            if not lost and not conflict:
                continue
            if frame_idx <= state.active_until or any(
                frame_idx <= self._track_active_until.get(track_id, -1) for track_id in pair
            ):
                continue
            end_frame = frame_idx + self.frames_after
            state.active_until = end_frame
            for track_id in pair:
                self._track_active_until[track_id] = end_frame
            requests.append(BridgeRequest(
                event_id=f"occlusion-f{frame_idx}-t{pair[0]}-t{pair[1]}",
                trigger_frame=frame_idx,
                seed_frame=state.last_overlap_frame,
                start_frame=max(0, state.last_overlap_frame - self.frames_before),
                end_frame=end_frame,
                affected_track_ids=pair,
                reason="identity_conflict_after_overlap" if conflict else "tracker_loss_after_overlap",
            ))
        return requests
