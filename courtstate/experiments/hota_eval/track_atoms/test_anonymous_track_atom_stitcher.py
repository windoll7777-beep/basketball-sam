import numpy as np

from anonymous_track_atom_stitcher import AtomObservation, TrackAtom, stitch_atoms


def atom(name: str, rows: list[tuple[int, float]], mask_column: int | None = None) -> TrackAtom:
    observations = []
    for frame, x in rows:
        mask = None
        if mask_column is not None:
            mask = np.zeros((20, 80), dtype=bool); mask[3:17, mask_column:mask_column + 8] = True
        observations.append(AtomObservation(frame, (x, 2, x + 8, 18), mask))
    return TrackAtom(name, tuple(observations))


def test_overlap_windows_link_one_to_one_by_mask_path() -> None:
    links = stitch_atoms(
        [atom("a1", [(1, 5), (2, 6), (3, 7)], 5), atom("a2", [(1, 40), (2, 41), (3, 42)], 40)],
        [atom("b1", [(1, 40), (2, 41), (3, 42)], 40), atom("b2", [(1, 5), (2, 6), (3, 7)], 5)],
    )
    assert {(row.left_atom_id, row.right_atom_id) for row in links if row.status == "linked"} == {("a1", "b2"), ("a2", "b1")}


def test_large_spatial_jump_is_hard_rejected_not_softly_penalized() -> None:
    links = stitch_atoms([atom("a", [(1, 5), (2, 6)])], [atom("b", [(4, 70)])])
    assert links[0].status == "pending_no_assignment"


def test_reachable_short_gap_can_link() -> None:
    links = stitch_atoms([atom("a", [(1, 5), (2, 6)])], [atom("b", [(4, 8)])])
    assert links[0].status == "linked"


def test_ambiguous_right_atom_is_never_assigned_twice() -> None:
    links = stitch_atoms(
        [atom("a1", [(1, 5), (2, 6)]), atom("a2", [(1, 6), (2, 7)])],
        [atom("b", [(4, 8)])],
    )
    assert sum(row.status == "linked" for row in links) == 1
