"""Fail-closed visible-instance seed selection for crowded SAM2 propagation."""

from __future__ import annotations

import numpy as np


def deduplicate_visible_masks(
    masks: list[np.ndarray],
    scores: list[float],
    *,
    maximum_iou: float = 0.80,
    maximum_containment: float = 0.95,
) -> tuple[list[int], list[dict]]:
    """Keep deterministic non-duplicate masks and report every rejected seed."""
    if len(masks) != len(scores) or not 0 < maximum_iou < 1 or not 0 < maximum_containment <= 1:
        raise ValueError("invalid visible-mask deduplication inputs")
    prepared = []
    for index, mask in enumerate(masks):
        value = np.asarray(mask, dtype=bool)
        if value.ndim != 2 or not value.any():
            raise ValueError("visible seed mask must be non-empty and two-dimensional")
        prepared.append(value)
    kept: list[int] = []
    rejected: list[dict] = []
    for index in sorted(range(len(prepared)), key=lambda item: (-float(scores[item]), item)):
        duplicate = None
        for other in kept:
            intersection = int(np.logical_and(prepared[index], prepared[other]).sum())
            union = int(np.logical_or(prepared[index], prepared[other]).sum())
            iou = intersection / union
            containment = intersection / min(int(prepared[index].sum()), int(prepared[other].sum()))
            if iou >= maximum_iou or containment >= maximum_containment:
                duplicate = {"duplicate_of": other, "iou": round(iou, 6), "minimum_area_containment": round(containment, 6)}
                break
        if duplicate is None:
            kept.append(index)
        else:
            rejected.append({"index": index, "reason": "duplicate_seed_same_person", **duplicate})
    kept.sort()
    rejected.sort(key=lambda row: row["index"])
    return kept, rejected
