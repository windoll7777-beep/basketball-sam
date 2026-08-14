"""Batch overlapping anonymous risk events into bounded multi-object SAM2 jobs."""

from __future__ import annotations

from dataclasses import dataclass

from aggregate_anonymous_risk_events import RiskEvent


@dataclass(frozen=True)
class Sam2RiskBatch:
    start_frame: int
    end_frame: int
    track_ids: tuple[int, ...]
    cues: tuple[str, ...]
    source_event_count: int
    identity_assignment_allowed: bool = False
    advisory_only: bool = True


def batch_sam2_events(
    events: list[RiskEvent],
    *,
    maximum_window_frames: int = 36,
    maximum_objects: int = 10,
) -> list[Sam2RiskBatch]:
    """Merge overlapping GPU work without widening past explicit bounds."""
    if maximum_window_frames < 1 or maximum_objects < 1:
        raise ValueError("invalid SAM2 batch bounds")
    sam_events = sorted(
        (event for event in events if event.sam2_required),
        key=lambda event: (event.start_frame, event.end_frame, event.track_ids),
    )
    batches: list[Sam2RiskBatch] = []
    for event in sam_events:
        target = None
        for index in range(len(batches) - 1, -1, -1):
            batch = batches[index]
            start, end = min(batch.start_frame, event.start_frame), max(batch.end_frame, event.end_frame)
            tracks = set(batch.track_ids) | set(event.track_ids)
            if (
                event.start_frame <= batch.end_frame
                and batch.start_frame <= event.end_frame
                and end - start + 1 <= maximum_window_frames
                and len(tracks) <= maximum_objects
            ):
                target = index
                break
        if target is None:
            length = event.end_frame - event.start_frame + 1
            if length > maximum_window_frames or len(event.track_ids) > maximum_objects:
                raise ValueError("individual SAM2 event exceeds batch bounds")
            batches.append(Sam2RiskBatch(
                event.start_frame, event.end_frame, event.track_ids,
                event.cues, 1,
            ))
            continue
        batch = batches[target]
        batches[target] = Sam2RiskBatch(
            min(batch.start_frame, event.start_frame),
            max(batch.end_frame, event.end_frame),
            tuple(sorted(set(batch.track_ids) | set(event.track_ids))),
            tuple(sorted(set(batch.cues) | set(event.cues))),
            batch.source_event_count + 1,
        )
    return sorted(batches, key=lambda batch: (batch.start_frame, batch.track_ids))
