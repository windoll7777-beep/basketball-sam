from __future__ import annotations

import json
import tempfile
from pathlib import Path

from build_track_atoms import Boundary, boundary_from_event, build_atoms, load_boundaries


def rows(frames: list[int], gid: int = 21) -> list[dict]:
    return [
        {
            "frame_idx": frame,
            "tracklet_key": "0:24",
            "gid": gid,
            "team": "A",
            "observed_team": "B",
            "x1": 1,
            "y1": 2,
            "x2": 3,
            "y2": 4,
        }
        for frame in frames
    ]


def boundary(
    decision: str = "different_identity",
    *,
    left: int = 2,
    right: int = 5,
    unknown_start: int | None = None,
    unknown_end: int | None = None,
) -> Boundary:
    return Boundary(
        tracklet_key="0:24",
        left_frame=left,
        right_frame=right,
        decision=decision,  # type: ignore[arg-type]
        unknown_start=unknown_start,
        unknown_end=unknown_end,
        source_ledger="test",
    )


def test_reviewed_gap_builds_two_identity_unassigned_atoms() -> None:
    output, report = build_atoms(rows([0, 1, 2, 5, 6]), [boundary()])
    assert [row["track_atom_id"] for row in output] == [
        "0:24#a00",
        "0:24#a00",
        "0:24#a00",
        "0:24#a01",
        "0:24#a01",
    ]
    assert output[3]["boundary_before"] == "different_identity"
    assert all("gid" not in row and row["source_gid"] == 21 for row in output)
    assert all("team" not in row and row["source_team"] == "A" for row in output)
    assert report["summary"]["identity_eligible_rows"] == 0


def test_unknown_transition_rows_are_not_assigned_to_an_atom() -> None:
    output, report = build_atoms(
        rows(list(range(8))),
        [boundary(left=2, right=6, unknown_start=3, unknown_end=5)],
    )
    assert [row["track_atom_id"] for row in output[3:6]] == [None, None, None]
    assert all(row["atom_state"] == "unknown_transition" for row in output[3:6])
    assert output[6]["track_atom_id"] == "0:24#a01"
    assert report["summary"]["unknown_transition_rows"] == 3


def test_uncertain_gap_breaks_the_atom_without_claiming_different_identity() -> None:
    output, report = build_atoms(rows([0, 1, 2, 5, 6]), [boundary("uncertain")])
    assert output[3]["track_atom_id"] == "0:24#a01"
    assert output[3]["boundary_before"] == "uncertain"
    assert report["summary"]["uncertain_boundaries"] == 1


def test_conflicting_ledgers_fail_closed() -> None:
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        paths = []
        for index, label in enumerate(("different_identity", "uncertain")):
            path = root / f"ledger-{index}.json"
            path.write_text(
                json.dumps({
                    "events": [{
                        "tracklet_key": "0:24",
                        "left_frame": 2,
                        "right_frame": 5,
                        "label": label,
                    }]
                }),
                encoding="utf-8",
            )
            paths.append(path)
        try:
            load_boundaries(paths)
        except ValueError as error:
            assert "conflicting reviewed boundary decisions" in str(error)
        else:
            raise AssertionError("conflicting ledgers were accepted")


def test_future_boundary_is_not_reported_in_scope() -> None:
    _, report = build_atoms(rows([0, 1, 2]), [boundary(left=10, right=12)])
    assert report["summary"]["in_scope_boundaries"] == 0
    assert report["summary"]["used_boundaries"] == 0


def test_unknown_range_requires_stable_right_frame_after_it() -> None:
    try:
        boundary_from_event(
            {
                "tracklet_key": "0:24",
                "left_stable_frame": 2,
                "right_stable_frame": 5,
                "unknown_frame_start": 3,
                "unknown_frame_end": 5,
                "label": "different_identity",
            },
            "test",
        )
    except ValueError as error:
        assert "stable boundary frames conflict" in str(error)
    else:
        raise AssertionError("right stable frame inside unknown range was accepted")


if __name__ == "__main__":
    test_reviewed_gap_builds_two_identity_unassigned_atoms()
    test_unknown_transition_rows_are_not_assigned_to_an_atom()
    test_uncertain_gap_breaks_the_atom_without_claiming_different_identity()
    test_conflicting_ledgers_fail_closed()
    test_future_boundary_is_not_reported_in_scope()
    test_unknown_range_requires_stable_right_frame_after_it()
    print("OK: 6 track-atom builder tests passed")
