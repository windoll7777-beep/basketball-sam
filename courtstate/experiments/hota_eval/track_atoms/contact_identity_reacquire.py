"""Reacquire two identities after contact using appearance, motion, and shape."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from detect_track_atom_boundaries import appearance_distance, jersey_histogram


BBox = tuple[float, float, float, float]


@dataclass(frozen=True)
class IdentityMemory:
    identity_id: str
    descriptor: np.ndarray
    last_box: BBox
    last_frame: int
    height: float


@dataclass(frozen=True)
class ReacquireDecision:
    identity_id: str
    bbox: BBox | None
    status: str
    appearance: float | None
    margin: float | None
    reason: str


def _center(box: BBox) -> tuple[float, float]:
    return ((box[0] + box[2]) / 2.0, (box[1] + box[3]) / 2.0)


def _height(box: BBox) -> float:
    return max(1.0, box[3] - box[1])


def _as_row(box: BBox) -> dict:
    return {"x1": box[0], "y1": box[1], "x2": box[2], "y2": box[3]}


def boxes_are_separate(left: BBox, right: BBox, *, maximum_iou: float = 0.15) -> bool:
    x1, y1 = max(left[0], right[0]), max(left[1], right[1])
    x2, y2 = min(left[2], right[2]), min(left[3], right[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    union = (left[2] - left[0]) * (left[3] - left[1]) + (right[2] - right[0]) * (right[3] - right[1]) - inter
    return (inter / union if union else 0.0) < maximum_iou


def predict_box(memory: IdentityMemory, frame_idx: int, velocity: tuple[float, float] = (0.0, 0.0)) -> BBox:
    dt = frame_idx - memory.last_frame
    width = memory.last_box[2] - memory.last_box[0]
    height = memory.last_box[3] - memory.last_box[1]
    cx, cy = _center(memory.last_box)
    cx += velocity[0] * dt
    cy += velocity[1] * dt
    return (cx - width / 2, cy - height / 2, cx + width / 2, cy + height / 2)


def score_candidate(
    memory: IdentityMemory,
    other: IdentityMemory,
    box: BBox,
    descriptor: np.ndarray | None,
    predicted: BBox,
) -> tuple[float, float | None, float | None]:
    if descriptor is None:
        return 1e6, None, None
    own = appearance_distance(descriptor, memory.descriptor)
    rival = appearance_distance(descriptor, other.descriptor)
    if own is None or rival is None:
        return 1e6, own, None
    margin = rival - own
    motion = float(np.hypot(_center(box)[0] - _center(predicted)[0], _center(box)[1] - _center(predicted)[1]))
    motion /= max(memory.height, _height(box))
    shape = abs(_height(box) - memory.height) / memory.height
    cost = own + 0.25 * min(motion, 2.0) + 0.15 * min(shape, 1.5)
    return cost, own, margin


def search_appearance_boxes(
    image: np.ndarray,
    memory: IdentityMemory,
    predicted: BBox,
    *,
    step: int = 20,
    radius: int = 80,
) -> list[tuple[BBox, np.ndarray]]:
    width = memory.last_box[2] - memory.last_box[0]
    height = memory.last_box[3] - memory.last_box[1]
    cx, cy = _center(predicted)
    found: list[tuple[BBox, np.ndarray]] = []
    for dx in range(-radius, radius + 1, step):
        for dy in range(-radius // 2, radius // 2 + 1, step):
            box = (cx + dx - width / 2, cy + dy - height / 2, cx + dx + width / 2, cy + dy + height / 2)
            descriptor = jersey_histogram(image, _as_row(box))
            if descriptor is not None:
                found.append((box, descriptor))
    return found


def reacquire_pair(
    left: IdentityMemory,
    right: IdentityMemory,
    candidates: list[tuple[BBox, np.ndarray | None]],
    *,
    frame_idx: int,
    left_velocity: tuple[float, float] = (0.0, 0.0),
    right_velocity: tuple[float, float] = (0.0, 0.0),
    maximum_appearance: float = 0.50,
    minimum_margin: float = 0.08,
) -> tuple[ReacquireDecision, ReacquireDecision]:
    """One-to-one assign two identities onto visible candidates. No dashed guess."""
    predicted = {
        left.identity_id: predict_box(left, frame_idx, left_velocity),
        right.identity_id: predict_box(right, frame_idx, right_velocity),
    }
    memories = {left.identity_id: left, right.identity_id: right}
    others = {left.identity_id: right, right.identity_id: left}
    chosen: dict[str, ReacquireDecision] = {}
    used: set[int] = set()
    ranked: list[tuple[float, str, int, BBox, float, float]] = []
    for index, (box, descriptor) in enumerate(candidates):
        for identity_id, memory in memories.items():
            cost, appearance, margin = score_candidate(
                memory, others[identity_id], box, descriptor, predicted[identity_id]
            )
            if appearance is None or appearance > maximum_appearance or margin is None or margin < minimum_margin:
                continue
            ranked.append((cost, identity_id, index, box, appearance, margin))
    for cost, identity_id, index, box, appearance, margin in sorted(ranked, key=lambda row: (row[0], row[1])):
        if identity_id in chosen or index in used:
            continue
        chosen[identity_id] = ReacquireDecision(
            identity_id, box, "reacquired", appearance, margin, "appearance_motion_shape"
        )
        used.add(index)
    return (
        chosen.get(left.identity_id, ReacquireDecision(left.identity_id, None, "pending", None, None, "no_unique_candidate")),
        chosen.get(right.identity_id, ReacquireDecision(right.identity_id, None, "pending", None, None, "no_unique_candidate")),
    )
