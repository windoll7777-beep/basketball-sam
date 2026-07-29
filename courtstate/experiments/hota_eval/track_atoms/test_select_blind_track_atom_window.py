from __future__ import annotations

from select_blind_track_atom_window import (
    intersection_over_min_area,
    select,
)


def row(frame: int, tracklet: int, team: str, box: list[int]) -> dict:
    return {
        "frame_idx": frame,
        "shot_id": 0,
        "tracklet_id": tracklet,
        "team": team,
        "x1": box[0],
        "y1": box[1],
        "x2": box[2],
        "y2": box[3],
    }


def fixture_rows() -> list[dict]:
    rows = []
    for frame in range(8):
        rows.append(row(frame, 1, "A", [0, 0, 20, 40]))
        if frame <= 2:
            rows.append(row(frame, 2, "A", [5, 5, 25, 45]))
        elif frame >= 4:
            rows.append(row(frame, 3, "B", [40, 0, 60, 40]))
    return rows


def test_overlap_uses_smaller_box_area() -> None:
    left = row(0, 1, "A", [0, 0, 10, 10])
    right = row(0, 2, "A", [5, 0, 15, 10])
    assert intersection_over_min_area(left, right) == 0.5


def test_hard_same_team_contact_wins_blind_selection() -> None:
    report = select(
        fixture_rows(),
        candidate_range=(0, 7),
        window_frames=3,
        stride=1,
        excluded=[],
        contact_ioa=0.1,
        high_ioa=0.3,
        top_k=3,
    )
    assert report["labels_used"] is False
    assert report["review_opened"] is False
    assert report["detector_outputs_opened"] is False
    assert report["freeze_policy"] == (
        "freeze selected interval before detector outputs or human review are opened"
    )
    assert "Window 4" not in report["freeze_policy"]
    assert report["selected"]["start"] == 0
    assert report["selected"]["same_team_contact_pair_events"] == 3


def test_excluded_range_is_never_selected() -> None:
    report = select(
        fixture_rows(),
        candidate_range=(0, 7),
        window_frames=3,
        stride=1,
        excluded=[(0, 2)],
        contact_ioa=0.1,
        high_ioa=0.3,
        top_k=3,
    )
    assert all(candidate["start"] >= 3 for candidate in report["top_candidates"])


if __name__ == "__main__":
    test_overlap_uses_smaller_box_area()
    test_hard_same_team_contact_wins_blind_selection()
    test_excluded_range_is_never_selected()
    print("OK: 3 blind Window selection tests passed")
