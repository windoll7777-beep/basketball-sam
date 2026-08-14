import numpy as np

from anonymous_track_atom_stitcher import AtomObservation, TrackAtom
from split_impure_anonymous_track_atoms import (
    AtomPurityCue,
    derive_geometric_purity_cues,
    split_impure_atom,
)


def atom() -> TrackAtom:
    return TrackAtom(
        "basket-1",
        tuple(AtomObservation(frame, (float(frame), 2.0, float(frame + 8), 18.0)) for frame in range(1, 11)),
    )


def conserved(result) -> list[int]:
    rows = [row for segment in result.segments for row in segment.observations]
    return sorted(row.frame_idx for row in (*rows, *result.unknown_transition))


def test_stable_atom_is_unchanged() -> None:
    source = atom()
    result = split_impure_atom(source, [])
    assert result.status == "stable"
    assert result.segments == (source,)
    assert result.unknown_transition == ()


def test_single_frame_appearance_noise_does_not_cut() -> None:
    result = split_impure_atom(atom(), [AtomPurityCue(5, appearance_conflict=True)])
    assert result.status == "stable"


def test_hard_teleport_cuts_immediately_with_protection_band() -> None:
    result = split_impure_atom(atom(), [AtomPurityCue(6, hard_motion_jump=True)])
    assert result.cut_frames == (6,)
    assert [row.frame_idx for row in result.unknown_transition] == [5, 6, 7]
    assert [[row.frame_idx for row in segment.observations] for segment in result.segments] == [
        [1, 2, 3, 4],
        [8, 9, 10],
    ]


def test_persistent_external_ownership_change_is_a_hard_cut() -> None:
    result = split_impure_atom(atom(), [AtomPurityCue(6, hard_ownership_change=True)])
    assert result.cut_frames == (6,)


def test_persistent_appearance_and_collision_cut_at_first_risk_frame() -> None:
    cues = [
        AtomPurityCue(frame, appearance_conflict=True, path_collision=True)
        for frame in (5, 6, 7)
    ]
    result = split_impure_atom(atom(), cues)
    assert result.cut_frames == (5,)
    assert [row.frame_idx for row in result.unknown_transition] == [4, 5, 6]


def test_every_observation_is_conserved_exactly_once() -> None:
    result = split_impure_atom(
        atom(),
        [AtomPurityCue(3, hard_motion_jump=True), AtomPurityCue(9, hard_motion_jump=True)],
    )
    assert conserved(result) == list(range(1, 11))
    assert len(conserved(result)) == len(set(conserved(result)))


def test_geometric_cues_detect_duplicate_mask_paths_and_hard_jump() -> None:
    mask = np.zeros((20, 40), dtype=bool)
    mask[2:18, 4:12] = True
    left = TrackAtom(
        "left",
        (
            AtomObservation(1, (4, 2, 12, 18), mask),
            AtomObservation(2, (30, 2, 38, 18), mask),
        ),
    )
    right = TrackAtom("right", (AtomObservation(2, (4, 2, 12, 18), mask),))
    cues = derive_geometric_purity_cues([left, right], hard_normalized_jump=1.0)
    left_frame_two = next(cue for cue in cues["left"] if cue.frame_idx == 2)
    assert left_frame_two.hard_motion_jump is True
    assert left_frame_two.path_collision is True
    assert cues["right"][0].path_collision is True
