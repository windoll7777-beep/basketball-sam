from __future__ import annotations

import tempfile
from pathlib import Path

import cv2
import numpy as np

from detect_contiguous_track_drift import detect_contiguous_drift


def write_frame(path: Path, jersey_bgr: tuple[int, int, int]) -> None:
    image = np.full((180, 240, 3), 80, dtype=np.uint8)
    cv2.rectangle(image, (80, 35), (140, 135), jersey_bgr, -1)
    assert cv2.imwrite(str(path), image)


def row(frame: int, team: str) -> dict:
    return {
        "frame_idx": frame,
        "tracklet_key": "0:7",
        "x1": 80,
        "y1": 30,
        "x2": 140,
        "y2": 150,
        "observed_team": team,
    }


def detect(rows: list[dict], frames: Path) -> list[dict]:
    candidates, _ = detect_contiguous_drift(
        rows,
        frames,
        context_frames=3,
        guard_frames=1,
        min_context_frames=3,
        separation_frames=4,
    )
    return candidates


def test_sustained_contiguous_identity_change_is_ranked() -> None:
    with tempfile.TemporaryDirectory() as directory:
        frames = Path(directory)
        rows = []
        for frame in range(14):
            changed = frame >= 7
            write_frame(frames / f"f{frame:06d}.jpg", (235, 235, 235) if not changed else (45, 25, 15))
            rows.append(row(frame, "B" if not changed else "A"))
        candidates = detect(rows, frames)
        assert len(candidates) == 1
        assert candidates[0]["tracklet_key"] == "0:7"
        assert candidates[0]["left_stable_frame"] < candidates[0]["right_stable_frame"]
        assert "sustained_observed_team_flip" in candidates[0]["reasons"]


def test_same_identity_motion_is_not_ranked() -> None:
    with tempfile.TemporaryDirectory() as directory:
        frames = Path(directory)
        rows = []
        for frame in range(14):
            write_frame(frames / f"f{frame:06d}.jpg", (45, 25, 15))
            item = row(frame, "A")
            item["x1"] += frame
            item["x2"] += frame
            rows.append(item)
        assert detect(rows, frames) == []


def test_one_frame_occluder_is_absorbed_by_stable_windows() -> None:
    with tempfile.TemporaryDirectory() as directory:
        frames = Path(directory)
        rows = []
        for frame in range(15):
            colour = (235, 235, 235) if frame == 7 else (45, 25, 15)
            write_frame(frames / f"f{frame:06d}.jpg", colour)
            rows.append(row(frame, "A"))
        assert detect(rows, frames) == []


def test_gap_is_left_to_gap_detector() -> None:
    with tempfile.TemporaryDirectory() as directory:
        frames = Path(directory)
        rows = []
        for frame in list(range(7)) + list(range(10, 17)):
            changed = frame >= 10
            write_frame(frames / f"f{frame:06d}.jpg", (235, 235, 235) if not changed else (45, 25, 15))
            rows.append(row(frame, "B" if not changed else "A"))
        assert detect(rows, frames) == []


if __name__ == "__main__":
    test_sustained_contiguous_identity_change_is_ranked()
    test_same_identity_motion_is_not_ranked()
    test_one_frame_occluder_is_absorbed_by_stable_windows()
    test_gap_is_left_to_gap_detector()
    print("OK: 4 contiguous drift tests passed")
