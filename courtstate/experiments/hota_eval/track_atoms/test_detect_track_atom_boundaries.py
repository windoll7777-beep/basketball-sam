from __future__ import annotations

import tempfile
from pathlib import Path

import cv2
import numpy as np

from detect_track_atom_boundaries import detect_events, risk_score


def write_frame(path: Path, jersey_bgr: tuple[int, int, int]) -> None:
    image = np.full((180, 240, 3), 80, dtype=np.uint8)
    cv2.rectangle(image, (80, 35), (140, 135), jersey_bgr, -1)
    assert cv2.imwrite(str(path), image)


def row(frame: int, team: str) -> dict:
    return {
        "frame_idx": frame,
        "shot_id": 0,
        "tracklet_id": 7,
        "x1": 80,
        "y1": 30,
        "x2": 140,
        "y2": 150,
        "team": team,
    }


def test_colour_and_team_change_is_ranked() -> None:
    with tempfile.TemporaryDirectory() as directory:
        frames = Path(directory)
        for frame in (0, 1):
            write_frame(frames / f"f{frame:06d}.jpg", (235, 235, 235))
        for frame in (5, 6):
            write_frame(frames / f"f{frame:06d}.jpg", (45, 25, 15))
        events = detect_events(
            [row(0, "B"), row(1, "B"), row(5, "A"), row(6, "A")], frames
        )
        assert len(events) == 1
        assert events[0]["boundary_candidate"] is True
        assert "observed_team_flip" in events[0]["reasons"]
        assert "jersey_colour_change" in events[0]["reasons"]


def test_same_appearance_gap_is_not_boundary() -> None:
    with tempfile.TemporaryDirectory() as directory:
        frames = Path(directory)
        for frame in (0, 1, 5, 6):
            write_frame(frames / f"f{frame:06d}.jpg", (235, 235, 235))
        events = detect_events(
            [row(0, "B"), row(1, "B"), row(5, "B"), row(6, "B")], frames
        )
        assert len(events) == 1
        assert events[0]["boundary_candidate"] is False


def test_contiguous_track_has_no_gap_event() -> None:
    with tempfile.TemporaryDirectory() as directory:
        frames = Path(directory)
        for frame in range(4):
            write_frame(frames / f"f{frame:06d}.jpg", (45, 25, 15))
        assert detect_events([row(frame, "A") for frame in range(4)], frames) == []


def test_gap_risk_is_time_equivalent_across_fps() -> None:
    reference = risk_score(10, None, False, 0.0, 0.0, gap_saturation_frames=10)
    target = risk_score(20, None, False, 0.0, 0.0, gap_saturation_frames=20)
    assert reference == target == 0.1


if __name__ == "__main__":
    test_colour_and_team_change_is_ranked()
    test_same_appearance_gap_is_not_boundary()
    test_contiguous_track_has_no_gap_event()
    test_gap_risk_is_time_equivalent_across_fps()
    print("OK: 4 track-atom boundary tests passed")
