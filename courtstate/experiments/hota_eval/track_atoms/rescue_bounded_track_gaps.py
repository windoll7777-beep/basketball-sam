"""Conservatively recover bounded raw-track gaps from frozen detections.

This is an offline track-purity helper, not an identity connector.  It only
fills a gap already bounded by the same anonymous raw track on both sides.
Ambiguous, occupied, or detector-missing frames remain unavailable for a
different recovery tier (for example local SAM2).
"""

from __future__ import annotations

from dataclasses import dataclass


BBox = tuple[float, float, float, float]


@dataclass(frozen=True)
class Detection:
    bbox: BBox
    score: float


@dataclass(frozen=True)
class Rescue:
    frame_idx: int
    track_id: int
    bbox: BBox
    score: float
    source: str = "bounded_gap_unique_detection"


@dataclass(frozen=True)
class PendingPrediction:
    frame_idx: int
    identity_id: str
    bbox: BBox
    confidence: float
    status: str = "predicted_pending"
    memory_update_allowed: bool = False
    identity_reassignment_allowed: bool = False


def _area(box: BBox) -> float:
    return max(0.0, box[2] - box[0]) * max(0.0, box[3] - box[1])


def iou(left: BBox, right: BBox) -> float:
    x1, y1 = max(left[0], right[0]), max(left[1], right[1])
    x2, y2 = min(left[2], right[2]), min(left[3], right[3])
    intersection = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    return intersection / max(_area(left) + _area(right) - intersection, 1.0)


def interpolate(left: BBox, right: BBox, fraction: float) -> BBox:
    return tuple(a + (b - a) * fraction for a, b in zip(left, right))  # type: ignore[return-value]


def rescue_gap(
    track_id: int,
    left_frame: int,
    left_box: BBox,
    right_frame: int,
    right_box: BBox,
    detections_by_frame: dict[int, list[Detection]],
    occupied_by_frame: dict[int, list[BBox]],
    *,
    maximum_gap: int = 30,
    minimum_score: float = 0.80,
    minimum_iou: float = 0.30,
    minimum_margin: float = 0.10,
    occupied_iou: float = 0.50,
) -> tuple[list[Rescue], list[int]]:
    gap = right_frame - left_frame - 1
    if gap < 1 or gap > maximum_gap:
        return [], list(range(left_frame + 1, right_frame))
    rescued, unavailable = [], []
    previous = left_box
    for frame_idx in range(left_frame + 1, right_frame):
        fraction = (frame_idx - left_frame) / (right_frame - left_frame)
        predicted = interpolate(left_box, right_box, fraction)
        # The accepted previous detection carries short-term motion evidence;
        # retain the endpoint interpolation as a weak stabilizer.
        query = interpolate(previous, predicted, 0.5)
        candidates = []
        for detection in detections_by_frame.get(frame_idx, []):
            if detection.score < minimum_score:
                continue
            if any(iou(detection.bbox, box) >= occupied_iou for box in occupied_by_frame.get(frame_idx, [])):
                continue
            candidates.append((iou(query, detection.bbox), detection))
        candidates.sort(key=lambda row: row[0], reverse=True)
        best_iou = candidates[0][0] if candidates else 0.0
        second_iou = candidates[1][0] if len(candidates) > 1 else 0.0
        if best_iou < minimum_iou or best_iou - second_iou < minimum_margin:
            unavailable.append(frame_idx)
            continue
        detection = candidates[0][1]
        rescued.append(Rescue(frame_idx, track_id, detection.bbox, detection.score))
        previous = detection.bbox
    return rescued, unavailable


def predict_pending_gap(
    identity_id: str,
    left_frame: int,
    left_box: BBox,
    right_frame: int,
    right_box: BBox,
    *,
    maximum_gap: int = 45,
    endpoint_confidence: float = 0.70,
    midpoint_confidence: float = 0.25,
) -> list[PendingPrediction]:
    """Keep a reviewed identity visible without treating prediction as evidence.

    Both endpoints must already belong to the same reviewed identity. Confidence
    decays toward the middle, where interpolation is least trustworthy.
    """
    gap = right_frame - left_frame - 1
    if (
        not identity_id
        or gap < 1
        or gap > maximum_gap
        or not 0 <= midpoint_confidence <= endpoint_confidence <= 1
    ):
        return []
    predictions = []
    for frame_idx in range(left_frame + 1, right_frame):
        fraction = (frame_idx - left_frame) / (right_frame - left_frame)
        endpoint_proximity = abs(2 * fraction - 1)
        confidence = midpoint_confidence + (endpoint_confidence - midpoint_confidence) * endpoint_proximity
        predictions.append(
            PendingPrediction(
                frame_idx,
                identity_id,
                interpolate(left_box, right_box, fraction),
                confidence,
            )
        )
    return predictions
