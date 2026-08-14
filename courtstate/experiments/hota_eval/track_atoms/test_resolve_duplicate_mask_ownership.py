import numpy as np

from anonymous_track_atom_stitcher import AtomObservation, TrackAtom
from resolve_duplicate_mask_ownership import resolve_duplicate_mask_ownership


def mask(column: int) -> np.ndarray:
    value = np.zeros((24, 80), dtype=bool)
    value[2:22, column : column + 8] = True
    return value


def observation(frame: int, x: float, mask_column: int) -> AtomObservation:
    return AtomObservation(frame, (x, 2, x + 8, 22), mask(mask_column))


def test_stable_owner_wins_when_other_path_jumps_into_same_mask() -> None:
    stable = TrackAtom("stable", (observation(1, 40, 40), observation(2, 41, 41)))
    jumper = TrackAtom("jumper", (observation(1, 5, 5), observation(2, 41, 41)))
    result = resolve_duplicate_mask_ownership([stable, jumper])
    decision = result.decisions[0]
    assert decision.owner_atom_id == "stable"
    assert [(atom_id, row.frame_idx) for atom_id, row in result.pending_observations] == [("jumper", 2)]
    assert result.observation_conservation is True


def test_ambiguous_duplicate_is_fail_closed_for_every_member() -> None:
    left = TrackAtom("left", (observation(1, 10, 10),))
    right = TrackAtom("right", (observation(1, 10, 10),))
    result = resolve_duplicate_mask_ownership([left, right])
    assert result.decisions[0].owner_atom_id is None
    assert {atom_id for atom_id, _ in result.pending_observations} == {"left", "right"}


def test_ordinary_overlap_below_duplicate_threshold_is_not_removed() -> None:
    left = TrackAtom("left", (observation(1, 10, 10),))
    right = TrackAtom("right", (observation(1, 14, 14),))
    result = resolve_duplicate_mask_ownership([left, right])
    assert result.decisions == ()
    assert result.pending_observations == ()
    assert sum(len(atom.observations) for atom in result.atoms) == 2


def test_close_motion_without_clear_margin_remains_pending() -> None:
    left = TrackAtom("left", (observation(1, 10, 10), observation(2, 11, 11)))
    right = TrackAtom("right", (observation(1, 12, 12), observation(2, 11, 11)))
    result = resolve_duplicate_mask_ownership([left, right])
    assert result.decisions[0].status == "pending_ambiguous_duplicate"
    assert len(result.pending_observations) == 2


def test_clear_owner_is_carried_through_a_long_duplicate_interval() -> None:
    stable = TrackAtom(
        "stable",
        tuple(observation(frame, 40 + frame, 40 + frame) for frame in range(1, 7)),
    )
    jumper = TrackAtom(
        "jumper",
        (observation(1, 5, 5),)
        + tuple(observation(frame, 40 + frame, 40 + frame) for frame in range(2, 7)),
    )
    result = resolve_duplicate_mask_ownership([stable, jumper])
    accepted = {atom.atom_id: [row.frame_idx for row in atom.observations] for atom in result.atoms}
    assert accepted["stable"] == list(range(1, 7))
    assert accepted["jumper"] == [1]
    assert [decision.owner_atom_id for decision in result.decisions] == ["stable"] * 5


def test_pending_interval_breaks_accepted_path_into_separate_atoms() -> None:
    stable = TrackAtom(
        "stable",
        (observation(1, 40, 40), observation(2, 41, 41), observation(3, 42, 42)),
    )
    other = TrackAtom(
        "other",
        (observation(1, 5, 5), observation(2, 41, 41), observation(3, 6, 6)),
    )
    result = resolve_duplicate_mask_ownership([stable, other])
    other_atoms = [atom for atom in result.atoms if atom.atom_id.startswith("other")]
    assert [atom.atom_id for atom in other_atoms] == ["other:r1", "other:r2"]
    assert [[row.frame_idx for row in atom.observations] for atom in other_atoms] == [[1], [3]]
