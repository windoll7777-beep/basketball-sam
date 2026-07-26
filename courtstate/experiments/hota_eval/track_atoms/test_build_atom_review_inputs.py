from __future__ import annotations

from build_atom_review_inputs import build_review_inputs, contiguous_ranges, majority_team


def source_row(frame: int, atom_id: str | None, observed_team: str = "A") -> dict:
    return {
        "frame_idx": frame,
        "box_key": f"t:0:24:{frame}",
        "raw_tracklet_key": "0:24",
        "track_atom_id": atom_id,
        "x1": 1,
        "y1": 2,
        "x2": 30,
        "y2": 50,
        "score": 0.9,
        "observed_team": observed_team,
    }


def test_atoms_get_local_handles_and_unknown_transition_gets_gid_zero() -> None:
    rows = [
        source_row(0, "0:24#a00", "B"),
        source_row(1, "0:24#a00", "B"),
        source_row(2, None, "A"),
        source_row(3, "0:24#a01", "A"),
    ]
    prefill, identities, gid_atom = build_review_inputs(rows)
    assert [row["gid"] for row in prefill] == [1, 1, 0, 2]
    assert [identity["label"] for identity in identities] == ["atom 0:24#a00", "atom 0:24#a01"]
    assert gid_atom == {1: "0:24#a00", 2: "0:24#a01"}
    assert prefill[2]["identity_assignment_status"] == "unknown_transition"


def test_team_requires_stable_supermajority() -> None:
    assert majority_team([source_row(0, "a", "A"), source_row(1, "a", "A")]) == "A"
    assert majority_team([
        source_row(0, "a", "A"),
        source_row(1, "a", "A"),
        source_row(2, "a", "B"),
        source_row(3, "a", "B"),
    ]) == "unknown"


def test_frame_ranges_are_deterministic_and_contiguous_only() -> None:
    assert contiguous_ranges([5, 3, 4, 9, 9]) == [[3, 5], [9, 9]]


if __name__ == "__main__":
    test_atoms_get_local_handles_and_unknown_transition_gets_gid_zero()
    test_team_requires_stable_supermajority()
    test_frame_ranges_are_deterministic_and_contiguous_only()
    print("OK: 3 atom-review input tests passed")
