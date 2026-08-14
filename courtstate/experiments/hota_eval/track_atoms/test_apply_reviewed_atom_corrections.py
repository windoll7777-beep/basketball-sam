import pytest

from anonymous_track_atom_stitcher import AtomLink, AtomObservation, TrackAtom
from apply_reviewed_atom_corrections import ReviewedAtomEdge, apply_reviewed_atom_corrections


def atom(name: str, frames: range) -> TrackAtom:
    return TrackAtom(name, tuple(AtomObservation(frame, (0, 0, 10, 20)) for frame in frames))


def link(left: str, right: str) -> AtomLink:
    return AtomLink(left, right, "linked", 3, 0.9, None, 0.1)


def test_block_wrong_edge_then_apply_reviewed_nonoverlap_edge() -> None:
    result = apply_reviewed_atom_corrections(
        [atom("early", range(1, 4)), atom("wrong", range(4, 7)), atom("true", range(8, 11))],
        [link("early", "wrong")],
        blocked_edges={("early", "wrong")},
        reviewed_same_edges=[ReviewedAtomEdge("early", "true", "owner", "visual continuity")],
    )
    assert ("early", "wrong") not in result.accepted_links
    assert ("early", "true") in result.accepted_links
    assert any(set(component) == {"early", "true"} for component in result.components)
    assert result.same_frame_collisions == 0


def test_reviewed_edge_cannot_override_same_frame_collision() -> None:
    with pytest.raises(ValueError, match="same-frame collision"):
        apply_reviewed_atom_corrections(
            [atom("a", range(1, 4)), atom("b", range(3, 5))],
            [],
            blocked_edges=set(),
            reviewed_same_edges=[ReviewedAtomEdge("a", "b", "owner", "claimed same")],
        )
