"""Detect persistent ownership switches between SAM paths and fast tracklets."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass


@dataclass(frozen=True)
class FastTrackletMatch:
    frame_idx: int
    tracklet_id: int | None
    bbox_iou: float


@dataclass(frozen=True)
class FastTrackletSwitch:
    frame_idx: int
    previous_tracklet_id: int
    new_tracklet_id: int
    previous_support: int
    new_support: int
    status: str = "persistent_fast_tracklet_switch"
    advisory_only: bool = True


def detect_fast_tracklet_switches(
    matches: list[FastTrackletMatch],
    *,
    minimum_iou: float = 0.45,
    initial_support: int = 5,
    lookahead_frames: int = 15,
    new_support: int = 5,
    minimum_vote_margin: int = 3,
) -> list[FastTrackletSwitch]:
    """Return switches supported by stable ownership on both sides.

    Missing/low-IoU frames are ignored rather than treated as another owner.
    The returned cut is the first supported observation of the new owner.
    """
    if (
        not 0 <= minimum_iou <= 1
        or min(initial_support, lookahead_frames, new_support) < 1
        or minimum_vote_margin < 0
    ):
        raise ValueError("invalid fast-tracklet switch parameters")
    frames = [row.frame_idx for row in matches]
    if frames != sorted(set(frames)):
        raise ValueError("matches must have unique increasing frames")
    usable = [row for row in matches if row.tracklet_id is not None and row.bbox_iou >= minimum_iou]
    if not usable:
        return []
    prefix = Counter(row.tracklet_id for row in usable[:initial_support])
    owner, support = prefix.most_common(1)[0]
    if support < initial_support:
        return []
    owner = int(owner)
    switches: list[FastTrackletSwitch] = []
    cursor = 0
    while cursor < len(matches):
        start = matches[cursor].frame_idx
        window = [
            row
            for row in matches[cursor:]
            if row.frame_idx < start + lookahead_frames
            and row.tracklet_id is not None
            and row.bbox_iou >= minimum_iou
        ]
        counts = Counter(int(row.tracklet_id) for row in window)
        alternatives = [(count, tracklet_id) for tracklet_id, count in counts.items() if tracklet_id != owner]
        if alternatives:
            best_count, best_id = max(alternatives)
            owner_count = counts.get(owner, 0)
            if best_count >= new_support and best_count - owner_count >= minimum_vote_margin:
                first = next(row.frame_idx for row in window if row.tracklet_id == best_id)
                previous_support = sum(row.tracklet_id == owner for row in usable if row.frame_idx < first)
                switches.append(FastTrackletSwitch(first, owner, best_id, previous_support, best_count))
                owner = best_id
                cursor = next(index for index, row in enumerate(matches) if row.frame_idx >= first)
                continue
        cursor += 1
    return switches
