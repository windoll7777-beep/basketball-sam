"""One-to-one bootstrap of SAM objects onto stable fast tracker paths."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import linear_sum_assignment


@dataclass(frozen=True)
class SamTrackerBootstrapEvidence:
    sam_object_id: int
    tracklet_id: int
    supporting_frames: int
    mean_iou: float


@dataclass(frozen=True)
class SamTrackerBootstrapDecision:
    sam_object_id: int
    tracklet_id: int | None
    status: str
    supporting_frames: int
    mean_iou: float | None
    identity_assignment_allowed: bool = False
    advisory_only: bool = True


def bootstrap_sam_tracker_ownership(
    sam_object_ids: list[int],
    evidence: list[SamTrackerBootstrapEvidence],
    *,
    minimum_supporting_frames: int = 5,
    minimum_mean_iou: float = 0.55,
) -> list[SamTrackerBootstrapDecision]:
    """Select unique high-quality paths; every rejected object remains pending."""
    objects = sorted(set(sam_object_ids))
    if len(objects) != len(sam_object_ids) or minimum_supporting_frames < 1 or not 0 < minimum_mean_iou <= 1:
        raise ValueError("invalid bootstrap input")
    evidence_map = {(row.sam_object_id, row.tracklet_id): row for row in evidence}
    if len(evidence_map) != len(evidence) or any(row.sam_object_id not in objects for row in evidence):
        raise ValueError("invalid or duplicate bootstrap evidence")
    tracklets = sorted({row.tracklet_id for row in evidence})
    matrix = np.full((len(objects), len(tracklets)), 1e6, dtype=np.float64)
    for row_index, object_id in enumerate(objects):
        for column, tracklet_id in enumerate(tracklets):
            row = evidence_map.get((object_id, tracklet_id))
            if row is not None and row.supporting_frames >= minimum_supporting_frames and row.mean_iou >= minimum_mean_iou:
                # Frame support dominates; IoU breaks ties between similarly
                # persistent candidates without inventing an assignment.
                matrix[row_index, column] = -row.supporting_frames - row.mean_iou
    assigned: dict[int, SamTrackerBootstrapEvidence] = {}
    if objects and tracklets:
        rows, columns = linear_sum_assignment(matrix)
        for row_index, column in zip(rows, columns):
            if matrix[row_index, column] < 1e5:
                object_id, tracklet_id = objects[int(row_index)], tracklets[int(column)]
                assigned[object_id] = evidence_map[(object_id, tracklet_id)]
    return [
        SamTrackerBootstrapDecision(
            object_id,
            assigned[object_id].tracklet_id if object_id in assigned else None,
            "registered_unique_tracker_owner" if object_id in assigned else "pending_insufficient_unique_owner",
            assigned[object_id].supporting_frames if object_id in assigned else 0,
            assigned[object_id].mean_iou if object_id in assigned else None,
        )
        for object_id in objects
    ]
