"""Fail-closed splitting of internally impure anonymous track atoms.

This module does not assign identities.  It only separates observations that
must not remain in one atom and retains a protection band as an unknown
transition so downstream stitching cannot silently bridge the suspect region.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from anonymous_track_atom_stitcher import AtomObservation, TrackAtom


@dataclass(frozen=True)
class AtomPurityCue:
    frame_idx: int
    appearance_conflict: bool = False
    path_collision: bool = False
    ownership_conflict: bool = False
    hard_motion_jump: bool = False
    hard_ownership_change: bool = False


@dataclass(frozen=True)
class AtomSplitResult:
    source_atom_id: str
    segments: tuple[TrackAtom, ...]
    unknown_transition: tuple[AtomObservation, ...]
    cut_frames: tuple[int, ...]
    status: str
    advisory_only: bool = True


def _center(row: AtomObservation) -> np.ndarray:
    return np.asarray(
        ((row.bbox[0] + row.bbox[2]) / 2, (row.bbox[1] + row.bbox[3]) / 2),
        dtype=np.float64,
    )


def _mask_iou(left: np.ndarray | None, right: np.ndarray | None) -> float | None:
    if left is None or right is None or left.shape != right.shape:
        return None
    union = int(np.logical_or(left, right).sum())
    return float(np.logical_and(left, right).sum() / union) if union else None


def derive_geometric_purity_cues(
    atoms: list[TrackAtom],
    *,
    duplicate_mask_iou: float = 0.80,
    hard_normalized_jump: float = 1.50,
) -> dict[str, list[AtomPurityCue]]:
    """Derive only high-specificity jump and duplicate-mask cues.

    Ordinary person overlap is not enough: ``path_collision`` requires masks
    to be almost the same instance. Appearance and ownership cues remain the
    responsibility of their evidence producers.
    """
    if not 0 < duplicate_mask_iou <= 1 or hard_normalized_jump <= 0:
        raise ValueError("invalid geometric purity thresholds")
    frames_by_atom = {
        atom.atom_id: {row.frame_idx: row for row in atom.observations}
        for atom in atoms
    }
    if len(frames_by_atom) != len(atoms):
        raise ValueError("atom ids must be unique")
    flags: dict[str, dict[int, dict[str, bool]]] = {
        atom.atom_id: {
            row.frame_idx: {"path_collision": False, "hard_motion_jump": False}
            for row in atom.observations
        }
        for atom in atoms
    }

    for atom in atoms:
        previous: AtomObservation | None = None
        for row in atom.observations:
            if previous is not None:
                scale = max(8.0, (previous.bbox[3] - previous.bbox[1] + row.bbox[3] - row.bbox[1]) / 2)
                if float(np.linalg.norm(_center(row) - _center(previous)) / scale) > hard_normalized_jump:
                    flags[atom.atom_id][row.frame_idx]["hard_motion_jump"] = True
            previous = row

    for index, left in enumerate(atoms):
        for right in atoms[index + 1 :]:
            common = set(frames_by_atom[left.atom_id]) & set(frames_by_atom[right.atom_id])
            for frame in common:
                iou = _mask_iou(
                    frames_by_atom[left.atom_id][frame].mask,
                    frames_by_atom[right.atom_id][frame].mask,
                )
                if iou is not None and iou >= duplicate_mask_iou:
                    flags[left.atom_id][frame]["path_collision"] = True
                    flags[right.atom_id][frame]["path_collision"] = True

    return {
        atom_id: [
            AtomPurityCue(frame, **values)
            for frame, values in sorted(per_frame.items())
            if any(values.values())
        ]
        for atom_id, per_frame in flags.items()
    }


def _candidate_cut_frames(
    atom: TrackAtom,
    cues: dict[int, AtomPurityCue],
    *,
    persistent_frames: int,
) -> list[int]:
    frames = [row.frame_idx for row in atom.observations]
    candidates: list[int] = []
    streak_start: int | None = None
    streak = 0
    previous_frame: int | None = None

    for frame in frames:
        cue = cues.get(frame, AtomPurityCue(frame))
        if cue.hard_motion_jump or cue.hard_ownership_change:
            candidates.append(frame)

        supporting_cues = sum(
            (cue.appearance_conflict, cue.path_collision, cue.ownership_conflict)
        )
        multi_cue = supporting_cues >= 2
        if multi_cue and (previous_frame is None or frame == previous_frame + 1):
            streak_start = frame if streak == 0 else streak_start
            streak += 1
        elif multi_cue:
            streak_start, streak = frame, 1
        else:
            streak_start, streak = None, 0
        if streak == persistent_frames and streak_start is not None:
            candidates.append(streak_start)
        previous_frame = frame

    return sorted(set(candidates))


def split_impure_atom(
    atom: TrackAtom,
    cues: list[AtomPurityCue],
    *,
    persistent_frames: int = 3,
    protection_radius: int = 1,
    minimum_segment_observations: int = 2,
) -> AtomSplitResult:
    """Split on a hard jump or persistent agreement of at least two soft cues."""
    if persistent_frames < 1 or protection_radius < 0 or minimum_segment_observations < 1:
        raise ValueError("invalid split parameters")
    frames = [row.frame_idx for row in atom.observations]
    if not atom.atom_id or not frames or frames != sorted(set(frames)):
        raise ValueError("invalid track atom")
    cue_by_frame = {cue.frame_idx: cue for cue in cues}
    if len(cue_by_frame) != len(cues) or not set(cue_by_frame).issubset(frames):
        raise ValueError("purity cues must be unique and belong to the atom")

    cuts = _candidate_cut_frames(atom, cue_by_frame, persistent_frames=persistent_frames)
    if not cuts:
        return AtomSplitResult(atom.atom_id, (atom,), (), (), "stable")

    protected = {
        frame
        for cut in cuts
        for frame in frames
        if cut - protection_radius <= frame <= cut + protection_radius
    }
    transition = tuple(row for row in atom.observations if row.frame_idx in protected)
    runs: list[list[AtomObservation]] = []
    for row in atom.observations:
        if row.frame_idx in protected:
            continue
        if not runs or row.frame_idx != runs[-1][-1].frame_idx + 1:
            runs.append([])
        runs[-1].append(row)

    # Tiny remnants are not safe identity evidence; retain them as unknown too.
    safe_runs = [run for run in runs if len(run) >= minimum_segment_observations]
    tiny = [row for run in runs if len(run) < minimum_segment_observations for row in run]
    transition = tuple(sorted((*transition, *tiny), key=lambda row: row.frame_idx))
    segments = tuple(
        TrackAtom(f"{atom.atom_id}:s{index}", tuple(run))
        for index, run in enumerate(safe_runs, start=1)
    )
    return AtomSplitResult(atom.atom_id, segments, transition, tuple(cuts), "split_impure")


def split_impure_atoms(
    atoms: list[TrackAtom],
    cues_by_atom: dict[str, list[AtomPurityCue]],
    **kwargs: int,
) -> list[AtomSplitResult]:
    """Apply the same deterministic policy to a collection of atoms."""
    atom_ids = [atom.atom_id for atom in atoms]
    if len(atom_ids) != len(set(atom_ids)):
        raise ValueError("atom ids must be unique")
    unknown_ids = set(cues_by_atom) - set(atom_ids)
    if unknown_ids:
        raise ValueError("cues reference unknown atoms")
    return [split_impure_atom(atom, cues_by_atom.get(atom.atom_id, []), **kwargs) for atom in atoms]
