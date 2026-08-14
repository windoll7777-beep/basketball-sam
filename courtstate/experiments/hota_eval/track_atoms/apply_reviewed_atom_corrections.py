"""Apply explicit owner-reviewed atom edge corrections with hard safety checks."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from anonymous_track_atom_stitcher import AtomLink, TrackAtom


@dataclass(frozen=True)
class ReviewedAtomEdge:
    left_atom_id: str
    right_atom_id: str
    reviewer_label: str
    reason: str


@dataclass(frozen=True)
class ReviewedAtomCorrectionResult:
    accepted_links: tuple[tuple[str, str], ...]
    components: tuple[tuple[str, ...], ...]
    blocked_edges_applied: tuple[tuple[str, str], ...]
    reviewed_edges_applied: tuple[ReviewedAtomEdge, ...]
    same_frame_collisions: int
    automatic_identity_assignment_allowed: bool = False
    owner_single_review: bool = True
    advisory_only: bool = True


def _spatially_separate(left, right) -> bool:
    if left.mask is not None and right.mask is not None and left.mask.shape == right.mask.shape:
        union = int(np.logical_or(left.mask, right.mask).sum())
        iou = float(np.logical_and(left.mask, right.mask).sum() / union) if union else 0.0
        if iou > 0.10:
            return False
    left_center = np.asarray(((left.bbox[0] + left.bbox[2]) / 2, (left.bbox[1] + left.bbox[3]) / 2))
    right_center = np.asarray(((right.bbox[0] + right.bbox[2]) / 2, (right.bbox[1] + right.bbox[3]) / 2))
    height = max(8.0, (left.bbox[3] - left.bbox[1] + right.bbox[3] - right.bbox[1]) / 2)
    return float(np.linalg.norm(left_center - right_center) / height) >= 0.50


def apply_reviewed_atom_corrections(
    atoms: list[TrackAtom],
    automatic_links: list[AtomLink],
    *,
    blocked_edges: set[tuple[str, str]],
    reviewed_same_edges: list[ReviewedAtomEdge],
) -> ReviewedAtomCorrectionResult:
    atom_by_id = {atom.atom_id: atom for atom in atoms}
    if len(atom_by_id) != len(atoms):
        raise ValueError("atom ids must be unique")
    known = set(atom_by_id)
    for edge in blocked_edges:
        if len(edge) != 2 or not set(edge).issubset(known):
            raise ValueError("blocked edge references unknown atom")
    for edge in reviewed_same_edges:
        if not edge.reviewer_label or not edge.reason or {edge.left_atom_id, edge.right_atom_id} - known:
            raise ValueError("reviewed edge is incomplete")
        left_frames = {row.frame_idx for row in atom_by_id[edge.left_atom_id].observations}
        right_frames = {row.frame_idx for row in atom_by_id[edge.right_atom_id].observations}
        if left_frames & right_frames:
            raise ValueError("reviewed same edge has a same-frame collision")

    links = {
        (link.left_atom_id, link.right_atom_id)
        for link in automatic_links
        if link.status == "linked"
        and (link.left_atom_id, link.right_atom_id) not in blocked_edges
    }
    links.update((edge.left_atom_id, edge.right_atom_id) for edge in reviewed_same_edges)
    parent = {atom_id: atom_id for atom_id in atom_by_id}

    def find(value: str) -> str:
        while parent[value] != value:
            parent[value] = parent[parent[value]]
            value = parent[value]
        return value

    def union(left: str, right: str) -> None:
        left_root, right_root = find(left), find(right)
        if left_root != right_root:
            parent[right_root] = left_root

    for left, right in sorted(links):
        union(left, right)
    grouped: dict[str, list[str]] = {}
    for atom_id in sorted(atom_by_id):
        grouped.setdefault(find(atom_id), []).append(atom_id)
    components = tuple(tuple(values) for values in grouped.values())
    collisions = 0
    for component in components:
        occupied: dict[int, list] = {}
        for atom_id in component:
            for row in atom_by_id[atom_id].observations:
                collisions += sum(_spatially_separate(row, prior) for prior in occupied.get(row.frame_idx, []))
                occupied.setdefault(row.frame_idx, []).append(row)
    if collisions:
        raise ValueError("corrected component contains same-frame observations")
    return ReviewedAtomCorrectionResult(
        tuple(sorted(links)),
        components,
        tuple(sorted(blocked_edges)),
        tuple(reviewed_same_edges),
        collisions,
    )
