"""Fail-closed hold rules for merged boxes and unmatched handoff identities."""

from __future__ import annotations

from dataclasses import dataclass


BBox = tuple[float, float, float, float]
MIN_WIDTH_RATIO = 1.45
MIN_AREA_RATIO = 1.55
MIN_EXTRA_WIDTH_FRACTION = 0.55
MAX_FALLBACK_CENTER_DISTANCE = 80.0


@dataclass(frozen=True)
class BoxDecision:
    identity_id: str
    bbox: BBox | None
    status: str
    reason: str


def _width(box: BBox) -> float:
    return max(0.0, box[2] - box[0])


def _height(box: BBox) -> float:
    return max(0.0, box[3] - box[1])


def _area(box: BBox) -> float:
    return _width(box) * _height(box)


def _center(box: BBox) -> tuple[float, float]:
    return ((box[0] + box[2]) / 2.0, (box[1] + box[3]) / 2.0)


def box_iou(left: BBox, right: BBox) -> float:
    x1, y1 = max(left[0], right[0]), max(left[1], right[1])
    x2, y2 = min(left[2], right[2]), min(left[3], right[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    union = _area(left) + _area(right) - inter
    return inter / union if union else 0.0


def is_merged_box(reference: BBox, current: BBox) -> bool:
    """True when the current box has inflated like a two-person cover."""
    ref_w, ref_a = _width(reference), _area(reference)
    if ref_w <= 0 or ref_a <= 0:
        return False
    return (
        _width(current) / ref_w >= MIN_WIDTH_RATIO
        and _area(current) / ref_a >= MIN_AREA_RATIO
    )


def tracklet_centers_in_box(
    box: BBox,
    tracklets: tuple[tuple[int, BBox], ...],
) -> tuple[int, ...]:
    hits = []
    for tracklet_id, other in tracklets:
        cx, cy = _center(other)
        if box[0] <= cx <= box[2] and box[1] <= cy <= box[3]:
            hits.append(tracklet_id)
    return tuple(sorted(hits))


def split_inflated_box(reference: BBox, current: BBox) -> tuple[BBox, BBox | None]:
    """Keep the reference width; leftover may be the swallowed neighbor."""
    ref_w = _width(reference)
    if ref_w <= 0 or _width(current) <= ref_w:
        return current, None
    ref_cx = _center(reference)[0]
    cur_cx = _center(current)[0]
    if cur_cx >= ref_cx:
        kept = (current[0], current[1], current[0] + ref_w, current[3])
        extra = (current[0] + ref_w, current[1], current[2], current[3])
    else:
        kept = (current[2] - ref_w, current[1], current[2], current[3])
        extra = (current[0], current[1], current[2] - ref_w, current[3])
    if _width(extra) < ref_w * MIN_EXTRA_WIDTH_FRACTION:
        return kept, None
    return kept, extra


def nearest_unclaimed_tracklet(
    last_box: BBox,
    tracklets: tuple[tuple[int, BBox], ...],
    claimed: set[int],
    *,
    maximum_center_distance: float = MAX_FALLBACK_CENTER_DISTANCE,
) -> tuple[int, BBox] | None:
    last = _center(last_box)
    ranked: list[tuple[float, int, BBox]] = []
    for tracklet_id, box in tracklets:
        if tracklet_id in claimed:
            continue
        cx, cy = _center(box)
        distance = ((cx - last[0]) ** 2 + (cy - last[1]) ** 2) ** 0.5
        if distance <= maximum_center_distance:
            ranked.append((distance, tracklet_id, box))
    if not ranked:
        return None
    ranked.sort(key=lambda row: (row[0], row[1]))
    return ranked[0][1], ranked[0][2]


def decide_held_box(
    identity_id: str,
    current: BBox | None,
    reference: BBox | None,
    *,
    tracklets: tuple[tuple[int, BBox], ...] = (),
) -> BoxDecision:
    if current is None:
        return BoxDecision(identity_id, None, "pending", "missing_box")
    occupants = tracklet_centers_in_box(current, tracklets)
    if len(occupants) >= 2:
        return BoxDecision(identity_id, None, "pending_merge", "multiple_player_centers")
    if reference is not None and is_merged_box(reference, current):
        kept, extra = split_inflated_box(reference, current)
        return BoxDecision(identity_id, kept, "split_keep", "inflated_box_split")
    return BoxDecision(identity_id, current, "held", "clean")


def decide_unlinked_identity(
    identity_id: str,
    last_box: BBox | None,
    extra_box: BBox | None,
    tracklets: tuple[tuple[int, BBox], ...],
    claimed: set[int],
) -> BoxDecision:
    """Recover a dropped ID only onto leftover merge region or a free tracklet."""
    if extra_box is not None and last_box is not None:
        if box_iou(extra_box, last_box) > 0 or (
            abs(_center(extra_box)[0] - _center(last_box)[0]) <= MAX_FALLBACK_CENTER_DISTANCE
        ):
            return BoxDecision(identity_id, extra_box, "pending_from_split", "merge_leftover")
    if last_box is None:
        return BoxDecision(identity_id, None, "pending", "unlinked_no_last_box")
    fallback = nearest_unclaimed_tracklet(last_box, tracklets, claimed)
    if fallback is None:
        return BoxDecision(identity_id, None, "pending", "unlinked_no_unique_tracklet")
    return BoxDecision(identity_id, fallback[1], "pending_tracker_fallback", f"tracklet_{fallback[0]}")
