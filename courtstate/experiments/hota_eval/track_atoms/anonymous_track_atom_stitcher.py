"""Conservative one-shot stitching of stable anonymous mask track atoms."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import linear_sum_assignment


@dataclass(frozen=True)
class AtomObservation:
    frame_idx: int
    bbox: tuple[float, float, float, float]
    mask: np.ndarray | None = None


@dataclass(frozen=True)
class TrackAtom:
    atom_id: str
    observations: tuple[AtomObservation, ...]


@dataclass(frozen=True)
class AtomLink:
    left_atom_id: str
    right_atom_id: str
    status: str
    overlap_frames: int
    mean_mask_iou: float | None
    normalized_prediction_error: float | None
    cost: float | None
    advisory_only: bool = True


def _center(row: AtomObservation) -> np.ndarray:
    return np.asarray(((row.bbox[0] + row.bbox[2]) / 2, (row.bbox[1] + row.bbox[3]) / 2), dtype=np.float64)


def _height(row: AtomObservation) -> float:
    return max(8.0, row.bbox[3] - row.bbox[1])


def _mask_iou(left: np.ndarray | None, right: np.ndarray | None) -> float | None:
    if left is None or right is None or left.shape != right.shape:
        return None
    union = int(np.logical_or(left, right).sum())
    return float(np.logical_and(left, right).sum() / union) if union else None


def _validate(atom: TrackAtom) -> None:
    frames = [row.frame_idx for row in atom.observations]
    if not atom.atom_id or not frames or frames != sorted(set(frames)):
        raise ValueError("invalid track atom")


def _link_metrics(left: TrackAtom, right: TrackAtom) -> tuple[int, float | None, float | None]:
    a = {row.frame_idx: row for row in left.observations}
    b = {row.frame_idx: row for row in right.observations}
    common = sorted(set(a) & set(b))
    ious = [_mask_iou(a[frame].mask, b[frame].mask) for frame in common]
    available_ious = [value for value in ious if value is not None]
    mean_iou = float(np.mean(available_ious)) if available_ious else None
    if common:
        return len(common), mean_iou, None
    last, first = left.observations[-1], right.observations[0]
    gap = first.frame_idx - last.frame_idx
    if gap <= 0:
        return 0, None, None
    velocity = np.zeros(2)
    if len(left.observations) >= 2:
        prior = left.observations[-2]
        dt = last.frame_idx - prior.frame_idx
        if dt > 0:
            velocity = (_center(last) - _center(prior)) / dt
    prediction = _center(last) + velocity * gap
    scale = (_height(last) + _height(first)) / 2
    return 0, None, float(np.linalg.norm(_center(first) - prediction) / scale)


def stitch_atoms(
    left_atoms: list[TrackAtom],
    right_atoms: list[TrackAtom],
    *,
    minimum_overlap_frames: int = 3,
    minimum_mean_mask_iou: float = 0.55,
    maximum_normalized_prediction_error: float = 0.75,
    maximum_gap_frames: int = 15,
) -> list[AtomLink]:
    """Link windows once; impossible or ambiguous atoms remain pending."""
    for atom in left_atoms + right_atoms:
        _validate(atom)
    if len({a.atom_id for a in left_atoms + right_atoms}) != len(left_atoms) + len(right_atoms):
        raise ValueError("atom ids must be globally unique")
    matrix = np.full((len(left_atoms), len(right_atoms)), 1e6, dtype=np.float64)
    metrics = {}
    for i, left in enumerate(left_atoms):
        for j, right in enumerate(right_atoms):
            overlap, mean_iou, error = _link_metrics(left, right)
            metrics[(i, j)] = (overlap, mean_iou, error)
            if overlap:
                if overlap >= minimum_overlap_frames and mean_iou is not None and mean_iou >= minimum_mean_mask_iou:
                    matrix[i, j] = 1.0 - mean_iou
            else:
                gap = right.observations[0].frame_idx - left.observations[-1].frame_idx
                if 0 < gap <= maximum_gap_frames and error is not None and error <= maximum_normalized_prediction_error:
                    matrix[i, j] = error
    rows, columns = linear_sum_assignment(matrix)
    accepted = {(int(i), int(j)) for i, j in zip(rows, columns) if matrix[i, j] < 1e5}
    links = []
    for i, left in enumerate(left_atoms):
        match = next((j for ii, j in accepted if ii == i), None)
        if match is None:
            links.append(AtomLink(left.atom_id, "", "pending_no_assignment", 0, None, None, None))
            continue
        overlap, mean_iou, error = metrics[(i, match)]
        links.append(AtomLink(left.atom_id, right_atoms[match].atom_id, "linked", overlap, mean_iou, error, float(matrix[i, match])))
    matched_right = {j for _, j in accepted}
    for j, right in enumerate(right_atoms):
        if j not in matched_right:
            links.append(AtomLink("", right.atom_id, "new_anonymous_or_pending", 0, None, None, None))
    return links
