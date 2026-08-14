"""Aggregate frame-level anonymous tracking risks into bounded scene events."""

from __future__ import annotations

from dataclasses import dataclass


HARD_CUES = frozenset({"missing", "unmatched_detection", "multi_person_box", "possible_id_swap"})


@dataclass(frozen=True)
class RiskSignal:
    frame_idx: int
    track_ids: frozenset[int]
    cue: str


@dataclass(frozen=True)
class RiskEvent:
    start_frame: int
    end_frame: int
    track_ids: tuple[int, ...]
    cues: tuple[str, ...]
    sam2_required: bool
    advisory_only: bool = True


def aggregate_risks(
    signals: list[RiskSignal],
    *,
    temporal_gap: int = 3,
    padding_before: int = 5,
    padding_after: int = 8,
) -> list[RiskEvent]:
    if temporal_gap < 0 or padding_before < 0 or padding_after < 0:
        raise ValueError("risk event parameters must be non-negative")
    rows = sorted(signals, key=lambda row: (row.frame_idx, tuple(sorted(row.track_ids)), row.cue))
    if any(row.frame_idx < 0 or not row.track_ids or not row.cue for row in rows):
        raise ValueError("invalid risk signal")
    groups: list[dict] = []
    for row in rows:
        touching = [
            index for index, group in enumerate(groups)
            if row.frame_idx <= group["last"] + temporal_gap
            and row.frame_idx >= group["first"] - temporal_gap
            and bool(row.track_ids & group["tracks"])
        ]
        if not touching:
            groups.append({"first": row.frame_idx, "last": row.frame_idx, "tracks": set(row.track_ids), "cues": {row.cue}})
            continue
        target = touching[0]; group = groups[target]
        group["first"] = min(group["first"], row.frame_idx); group["last"] = max(group["last"], row.frame_idx)
        group["tracks"].update(row.track_ids); group["cues"].add(row.cue)
        # A new bridge can connect two previously separate groups.
        for index in reversed(touching[1:]):
            other = groups.pop(index); group["first"] = min(group["first"], other["first"]); group["last"] = max(group["last"], other["last"])
            group["tracks"].update(other["tracks"]); group["cues"].update(other["cues"])
    events = []
    for group in sorted(groups, key=lambda value: (value["first"], sorted(value["tracks"]))):
        cues = tuple(sorted(group["cues"])); hard = bool(HARD_CUES & set(cues))
        # Appearance alone is a cut/review cue. SAM2 is justified only when a
        # geometric/association failure also exists in the same scene event.
        cue_set = set(cues)
        sam2 = (
            "possible_id_swap" in cue_set
            or ("multi_person_box" in cue_set and bool({"missing", "appearance_conflict"} & cue_set))
            or ("missing" in cue_set and "appearance_conflict" in cue_set)
        )
        events.append(RiskEvent(
            max(0, group["first"] - padding_before), group["last"] + padding_after,
            tuple(sorted(group["tracks"])), cues, sam2,
        ))
    coalesced: list[RiskEvent] = []
    for event in events:
        merged = event
        # A padded window may match an older event rather than the immediately
        # preceding one. Only combine the same object set: merging merely on a
        # shared person would widen the batch and needlessly propagate every
        # other object across the union window.
        while True:
            touching = next((
                index for index, previous in enumerate(coalesced)
                if merged.sam2_required
                and previous.sam2_required
                and merged.start_frame <= previous.end_frame
                and previous.start_frame <= merged.end_frame
                and merged.track_ids == previous.track_ids
            ), None)
            if touching is None:
                break
            previous = coalesced.pop(touching)
            merged = RiskEvent(
                min(previous.start_frame, merged.start_frame),
                max(previous.end_frame, merged.end_frame),
                tuple(sorted(set(previous.track_ids) | set(merged.track_ids))),
                tuple(sorted(set(previous.cues) | set(merged.cues))),
                previous.sam2_required or merged.sam2_required,
            )
        coalesced.append(merged)
        coalesced.sort(key=lambda value: (value.start_frame, value.track_ids))
    return coalesced
