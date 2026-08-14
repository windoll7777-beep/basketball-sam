"""Fuse forward/backward SAM masks without allowing either path to steal identity."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


BBox = tuple[float, float, float, float]


@dataclass(frozen=True)
class DirectionalMaskCandidate:
    source: str
    mask: np.ndarray | None
    expected_tracker_iou: float | None
    best_competing_tracker_iou: float | None = None


@dataclass(frozen=True)
class BidirectionalOwnershipDecision:
    status: str
    selected_source: str
    mask: np.ndarray | None
    bbox: BBox | None
    directional_mask_iou: float | None
    memory_update_allowed: bool
    identity_transfer_allowed: bool = False
    advisory_only: bool = True


def _mask_iou(left: np.ndarray | None, right: np.ndarray | None) -> float | None:
    if left is None or right is None or left.shape != right.shape:
        return None
    union = int(np.logical_or(left, right).sum())
    return float(np.logical_and(left, right).sum() / union) if union else None


def _bbox(mask: np.ndarray | None) -> BBox | None:
    if mask is None:
        return None
    ys, xs = np.where(mask)
    if not len(xs):
        return None
    return float(xs.min()), float(ys.min()), float(xs.max() + 1), float(ys.max() + 1)


def resolve_bidirectional_sam_ownership(
    forward: DirectionalMaskCandidate,
    backward: DirectionalMaskCandidate,
    *,
    expected_tracker_bbox: BBox | None,
    minimum_tracker_iou: float = 0.45,
    minimum_directional_iou: float = 0.65,
    minimum_ownership_margin: float = 0.05,
) -> BidirectionalOwnershipDecision:
    """Choose only tracker-verified or mutually consistent shape evidence."""
    if (
        not 0 < minimum_tracker_iou <= 1
        or not 0 < minimum_directional_iou <= 1
        or not 0 <= minimum_ownership_margin <= 1
    ):
        raise ValueError("invalid bidirectional thresholds")

    def owns_expected(candidate: DirectionalMaskCandidate) -> bool:
        if candidate.mask is None or candidate.expected_tracker_iou is None:
            return False
        if candidate.expected_tracker_iou < minimum_tracker_iou:
            return False
        competing = candidate.best_competing_tracker_iou
        return competing is None or candidate.expected_tracker_iou >= competing + minimum_ownership_margin

    directional_iou = _mask_iou(forward.mask, backward.mask)
    verified = [candidate for candidate in (forward, backward) if owns_expected(candidate)]
    if verified:
        chosen = max(verified, key=lambda row: float(row.expected_tracker_iou))
        both_verified = len(verified) == 2
        consistent = directional_iou is not None and directional_iou >= minimum_directional_iou
        return BidirectionalOwnershipDecision(
            "tracker_verified_bidirectional" if both_verified and consistent else "tracker_verified_single_direction",
            chosen.source,
            chosen.mask,
            _bbox(chosen.mask),
            directional_iou,
            both_verified and consistent,
        )
    competing_claim = max(
        (
            candidate.best_competing_tracker_iou
            for candidate in (forward, backward)
            if candidate.best_competing_tracker_iou is not None
        ),
        default=None,
    )
    if (
        directional_iou is not None
        and directional_iou >= minimum_directional_iou
        and (competing_claim is None or competing_claim < minimum_tracker_iou)
    ):
        # Agreement without a current tracker is useful for display continuity,
        # but remains frozen and cannot update identity memory.
        return BidirectionalOwnershipDecision(
            "directional_consensus_pending",
            "forward",
            forward.mask,
            _bbox(forward.mask),
            directional_iou,
            False,
        )
    if expected_tracker_bbox is not None:
        return BidirectionalOwnershipDecision(
            "tracker_box_fallback",
            "tracker",
            None,
            expected_tracker_bbox,
            directional_iou,
            False,
        )
    return BidirectionalOwnershipDecision(
        "dormant_pending",
        "unavailable",
        None,
        None,
        directional_iou,
        False,
    )
