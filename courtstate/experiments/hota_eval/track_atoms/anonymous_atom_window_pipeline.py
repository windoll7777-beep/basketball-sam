"""Safety-gated composition of mask ownership resolution and atom stitching."""

from __future__ import annotations

from dataclasses import dataclass

from anonymous_track_atom_stitcher import AtomLink, TrackAtom, stitch_atoms
from resolve_duplicate_mask_ownership import (
    DuplicateMaskResolution,
    resolve_duplicate_mask_ownership,
)
from split_impure_anonymous_track_atoms import (
    AtomSplitResult,
    derive_geometric_purity_cues,
    split_impure_atoms,
)


@dataclass(frozen=True)
class AtomWindow:
    window_id: str
    atoms: tuple[TrackAtom, ...]


@dataclass(frozen=True)
class WindowLinkResult:
    left_window_id: str
    right_window_id: str
    links: tuple[AtomLink, ...]


@dataclass(frozen=True)
class WindowPurityResult:
    window_id: str
    split_results: tuple[AtomSplitResult, ...]
    pure_atoms: tuple[TrackAtom, ...]
    observation_conservation: bool


@dataclass(frozen=True)
class AtomWindowPipelineResult:
    resolutions: tuple[tuple[str, DuplicateMaskResolution], ...]
    purity_results: tuple[WindowPurityResult, ...]
    window_links: tuple[WindowLinkResult, ...]
    observation_conservation: bool
    duplicate_right_assignments: int
    linked_hard_motion_violations: int
    automatic_identity_assignment_allowed: bool = False
    advisory_only: bool = True


def audit_atom_window_pipeline(
    windows: list[AtomWindow],
    *,
    duplicate_mask_iou: float = 0.80,
    maximum_owner_motion: float = 0.50,
    minimum_ownership_margin: float = 0.35,
    hard_normalized_jump: float = 1.50,
    minimum_overlap_frames: int = 3,
    minimum_mean_mask_iou: float = 0.55,
    maximum_normalized_prediction_error: float = 0.75,
    maximum_gap_frames: int = 15,
) -> AtomWindowPipelineResult:
    """Run the anonymous pipeline while keeping every uncertain edge pending."""
    if not windows or len({window.window_id for window in windows}) != len(windows):
        raise ValueError("window ids must be non-empty and unique")
    resolutions: list[tuple[str, DuplicateMaskResolution]] = []
    purity_results: list[WindowPurityResult] = []
    for window in windows:
        if not window.window_id:
            raise ValueError("window ids must be non-empty and unique")
        resolution = resolve_duplicate_mask_ownership(
            list(window.atoms),
            duplicate_mask_iou=duplicate_mask_iou,
            maximum_owner_motion=maximum_owner_motion,
            minimum_ownership_margin=minimum_ownership_margin,
        )
        resolutions.append((window.window_id, resolution))
        cues = derive_geometric_purity_cues(
            list(resolution.atoms),
            duplicate_mask_iou=duplicate_mask_iou,
            hard_normalized_jump=hard_normalized_jump,
        )
        split_results = split_impure_atoms(list(resolution.atoms), cues)
        pure_atoms = tuple(segment for result in split_results for segment in result.segments)
        before = sum(len(atom.observations) for atom in resolution.atoms)
        after = sum(len(atom.observations) for atom in pure_atoms) + sum(
            len(result.unknown_transition) for result in split_results
        )
        purity_results.append(
            WindowPurityResult(window.window_id, tuple(split_results), pure_atoms, before == after)
        )

    window_links: list[WindowLinkResult] = []
    duplicate_right_assignments = 0
    hard_motion_violations = 0
    for left, right in zip(purity_results, purity_results[1:]):
        links = stitch_atoms(
            list(left.pure_atoms),
            list(right.pure_atoms),
            minimum_overlap_frames=minimum_overlap_frames,
            minimum_mean_mask_iou=minimum_mean_mask_iou,
            maximum_normalized_prediction_error=maximum_normalized_prediction_error,
            maximum_gap_frames=maximum_gap_frames,
        )
        linked = [link for link in links if link.status == "linked"]
        right_ids = [link.right_atom_id for link in linked]
        duplicate_right_assignments += len(right_ids) - len(set(right_ids))
        hard_motion_violations += sum(
            link.normalized_prediction_error is not None
            and link.normalized_prediction_error > maximum_normalized_prediction_error
            for link in linked
        )
        window_links.append(WindowLinkResult(left.window_id, right.window_id, tuple(links)))

    return AtomWindowPipelineResult(
        tuple(resolutions),
        tuple(purity_results),
        tuple(window_links),
        all(resolution.observation_conservation for _, resolution in resolutions)
        and all(result.observation_conservation for result in purity_results),
        duplicate_right_assignments,
        hard_motion_violations,
    )
