"""Resolve duplicate SAM mask paths without assigning player identities."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from anonymous_track_atom_stitcher import AtomObservation, TrackAtom


@dataclass(frozen=True)
class DuplicateMaskDecision:
    frame_idx: int
    atom_ids: tuple[str, ...]
    owner_atom_id: str | None
    status: str
    best_normalized_motion: float | None
    ownership_margin: float | None
    advisory_only: bool = True


@dataclass(frozen=True)
class DuplicateMaskResolution:
    atoms: tuple[TrackAtom, ...]
    pending_observations: tuple[tuple[str, AtomObservation], ...]
    decisions: tuple[DuplicateMaskDecision, ...]
    observation_conservation: bool
    advisory_only: bool = True


def _center(row: AtomObservation) -> np.ndarray:
    return np.asarray(
        ((row.bbox[0] + row.bbox[2]) / 2, (row.bbox[1] + row.bbox[3]) / 2),
        dtype=np.float64,
    )


def _height(row: AtomObservation) -> float:
    return max(8.0, row.bbox[3] - row.bbox[1])


def _mask_iou(left: np.ndarray | None, right: np.ndarray | None) -> float | None:
    if left is None or right is None or left.shape != right.shape:
        return None
    union = int(np.logical_or(left, right).sum())
    return float(np.logical_and(left, right).sum() / union) if union else None


def _components(rows: list[tuple[str, AtomObservation]], threshold: float) -> list[list[int]]:
    adjacency = {index: set() for index in range(len(rows))}
    for left in range(len(rows)):
        for right in range(left + 1, len(rows)):
            iou = _mask_iou(rows[left][1].mask, rows[right][1].mask)
            if iou is not None and iou >= threshold:
                adjacency[left].add(right)
                adjacency[right].add(left)
    result: list[list[int]] = []
    unseen = set(adjacency)
    while unseen:
        root = min(unseen)
        stack, component = [root], []
        unseen.remove(root)
        while stack:
            node = stack.pop()
            component.append(node)
            for neighbor in adjacency[node]:
                if neighbor in unseen:
                    unseen.remove(neighbor)
                    stack.append(neighbor)
        if len(component) > 1:
            result.append(sorted(component))
    return result


def _motion_score(previous: AtomObservation | None, current: AtomObservation) -> float | None:
    if previous is None:
        return None
    dt = current.frame_idx - previous.frame_idx
    if dt <= 0:
        return None
    scale = (_height(previous) + _height(current)) / 2
    return float(np.linalg.norm(_center(current) - _center(previous)) / scale / dt)


def resolve_duplicate_mask_ownership(
    atoms: list[TrackAtom],
    *,
    duplicate_mask_iou: float = 0.80,
    maximum_owner_motion: float = 0.50,
    minimum_ownership_margin: float = 0.35,
) -> DuplicateMaskResolution:
    """Keep a prior stable path; quarantine jumpers or an ambiguous whole group."""
    if not 0 < duplicate_mask_iou <= 1 or maximum_owner_motion <= 0 or minimum_ownership_margin < 0:
        raise ValueError("invalid duplicate ownership thresholds")
    atom_ids = [atom.atom_id for atom in atoms]
    if len(atom_ids) != len(set(atom_ids)):
        raise ValueError("atom ids must be unique")
    by_frame: dict[int, list[tuple[str, AtomObservation]]] = {}
    input_count = 0
    for atom in atoms:
        frames = [row.frame_idx for row in atom.observations]
        if not atom.atom_id or not frames or frames != sorted(set(frames)):
            raise ValueError("invalid track atom")
        for row in atom.observations:
            by_frame.setdefault(row.frame_idx, []).append((atom.atom_id, row))
            input_count += 1

    accepted: dict[str, list[AtomObservation]] = {atom_id: [] for atom_id in atom_ids}
    last_accepted: dict[str, AtomObservation] = {}
    pending: list[tuple[str, AtomObservation]] = []
    decisions: list[DuplicateMaskDecision] = []
    previous_collision_owners: list[tuple[frozenset[str], str]] = []
    previous_collision_frame: int | None = None
    for frame, rows in sorted(by_frame.items()):
        quarantined: set[int] = set()
        current_collision_owners: list[tuple[frozenset[str], str]] = []
        for component in _components(rows, duplicate_mask_iou):
            member_set = frozenset(rows[index][0] for index in component)
            scores = [(_motion_score(last_accepted.get(rows[index][0]), rows[index][1]), index) for index in component]
            available = sorted((score, index) for score, index in scores if score is not None)
            owner_index: int | None = None
            best = margin = None
            carried_owner = None
            if previous_collision_frame == frame - 1:
                prior_owners = {
                    owner
                    for prior_members, owner in previous_collision_owners
                    if owner in member_set and prior_members & member_set
                }
                if len(prior_owners) == 1:
                    carried_owner = next(iter(prior_owners))
                    candidate = next(index for index in component if rows[index][0] == carried_owner)
                    carried_score = _motion_score(last_accepted.get(carried_owner), rows[candidate][1])
                    if carried_score is not None and carried_score <= maximum_owner_motion:
                        owner_index, best = candidate, carried_score
            if available:
                candidate_best, candidate = available[0]
                second = available[1][0] if len(available) > 1 else None
                margin = None if second is None else second - candidate_best
                if owner_index is None and candidate_best <= maximum_owner_motion and (second is None or margin >= minimum_ownership_margin):
                    owner_index = candidate
                    best = candidate_best
            for index in component:
                if index != owner_index:
                    quarantined.add(index)
            member_ids = tuple(sorted(rows[index][0] for index in component))
            if owner_index is not None:
                current_collision_owners.append((member_set, rows[owner_index][0]))
            decisions.append(
                DuplicateMaskDecision(
                    frame,
                    member_ids,
                    None if owner_index is None else rows[owner_index][0],
                    (
                        "stable_owner_carried"
                        if owner_index is not None and carried_owner == rows[owner_index][0]
                        else "stable_owner_kept"
                        if owner_index is not None
                        else "pending_ambiguous_duplicate"
                    ),
                    best,
                    margin,
                )
            )
        for index, (atom_id, row) in enumerate(rows):
            if index in quarantined:
                pending.append((atom_id, row))
            else:
                accepted[atom_id].append(row)
                last_accepted[atom_id] = row
        previous_collision_owners = current_collision_owners
        previous_collision_frame = frame

    output_atom_rows: list[tuple[str, list[AtomObservation]]] = []
    for atom_id, rows in accepted.items():
        runs: list[list[AtomObservation]] = []
        for row in rows:
            if not runs or row.frame_idx != runs[-1][-1].frame_idx + 1:
                runs.append([])
            runs[-1].append(row)
        if len(runs) == 1:
            output_atom_rows.append((atom_id, runs[0]))
        else:
            output_atom_rows.extend(
                (f"{atom_id}:r{index}", run)
                for index, run in enumerate(runs, start=1)
            )
    output_atoms = tuple(TrackAtom(atom_id, tuple(rows)) for atom_id, rows in output_atom_rows)
    output_count = sum(len(atom.observations) for atom in output_atoms) + len(pending)
    return DuplicateMaskResolution(
        output_atoms,
        tuple(pending),
        tuple(decisions),
        output_count == input_count,
    )
