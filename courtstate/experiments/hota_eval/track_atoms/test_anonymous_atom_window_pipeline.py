import numpy as np

from anonymous_atom_window_pipeline import AtomWindow, audit_atom_window_pipeline
from anonymous_track_atom_stitcher import AtomObservation, TrackAtom


def atom(name: str, start: int, end: int, x: float) -> TrackAtom:
    mask = np.zeros((24, 80), dtype=bool)
    mask[2:22, int(x) : int(x) + 8] = True
    return TrackAtom(
        name,
        tuple(AtomObservation(frame, (x, 2, x + 8, 22), mask) for frame in range(start, end + 1)),
    )


def test_pipeline_resolves_duplicates_before_one_to_one_stitching() -> None:
    result = audit_atom_window_pipeline(
        [
            AtomWindow("left", (atom("left-a", 1, 5, 5), atom("left-b", 1, 5, 40))),
            AtomWindow("right", (atom("right-a", 3, 8, 5), atom("right-b", 3, 8, 40))),
        ]
    )
    assert result.observation_conservation is True
    assert result.duplicate_right_assignments == 0
    assert result.linked_hard_motion_violations == 0
    assert sum(link.status == "linked" for link in result.window_links[0].links) == 2
    assert result.automatic_identity_assignment_allowed is False


def test_pipeline_keeps_impossible_jump_pending() -> None:
    result = audit_atom_window_pipeline(
        [
            AtomWindow("left", (atom("left-a", 1, 2, 5),)),
            AtomWindow("right", (atom("right-a", 4, 5, 65),)),
        ]
    )
    assert not any(link.status == "linked" for link in result.window_links[0].links)


def test_pipeline_splits_internal_hard_jump_before_stitching() -> None:
    jumping = TrackAtom(
        "jumping",
        (
            AtomObservation(1, (5, 2, 13, 22), mask := np.zeros((24, 80), dtype=bool)),
            AtomObservation(2, (6, 2, 14, 22), mask),
            AtomObservation(3, (60, 2, 68, 22), mask),
            AtomObservation(4, (61, 2, 69, 22), mask),
            AtomObservation(5, (62, 2, 70, 22), mask),
        ),
    )
    result = audit_atom_window_pipeline([AtomWindow("only", (jumping,))], hard_normalized_jump=1.0)
    purity = result.purity_results[0]
    assert purity.split_results[0].status == "split_impure"
    assert purity.split_results[0].cut_frames == (3,)
    assert result.observation_conservation is True
