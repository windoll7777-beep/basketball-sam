from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

import cv2
import numpy as np

import prepare_box_gt_window as prepare


def test_window_validation() -> None:
    assert prepare.parse_window("2:4") == prepare.Window(2, 4)
    assert prepare.validate_windows([prepare.Window(8, 9), prepare.Window(2, 4)]) == [
        prepare.Window(2, 4), prepare.Window(8, 9)
    ]
    try:
        prepare.validate_windows([prepare.Window(2, 4), prepare.Window(4, 6)])
    except ValueError as exc:
        assert "overlapping windows" in str(exc)
    else:
        raise AssertionError("overlapping windows were accepted")


def test_prepare_end_to_end() -> None:
    with tempfile.TemporaryDirectory() as temp_dir:
        root = Path(temp_dir)
        video = root / "input.avi"
        writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"MJPG"), 10.0, (64, 48))
        assert writer.isOpened()
        for frame_idx in range(8):
            frame = np.full((48, 64, 3), frame_idx * 20, dtype=np.uint8)
            writer.write(frame)
        writer.release()

        tracklets = root / "tracklets.jsonl"
        rows = [
            {"video_frame_idx": 2, "shot_id": 0, "tracklet_id": 1, "score": 0.8,
             "team": "A", "x1": 1, "y1": 2, "x2": 20, "y2": 40},
            {"video_frame_idx": 3, "shot_id": 0, "tracklet_id": 1, "score": 0.9,
             "team": "B", "x1": 2, "y1": 2, "x2": 21, "y2": 40},
            {"video_frame_idx": 3, "shot_id": 0, "tracklet_id": 2, "score": 0.7,
             "team": "B", "x1": 30, "y1": 3, "x2": 50, "y2": 42},
            {"video_frame_idx": 4, "shot_id": 0, "tracklet_id": 2, "score": 0.85,
             "team": "B", "x1": 31, "y1": 3, "x2": 51, "y2": 42},
        ]
        tracklets.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
        identities = root / "identities.json"
        identities.write_text(json.dumps([
            {"gid": 1, "team": "A", "label": "A1", "members": ["0:1"]},
            {"gid": 2, "team": "B", "label": "B2", "members": ["0:2"]},
        ]), encoding="utf-8")
        detections = root / "detections.jsonl"
        detections.write_text(json.dumps({
            "frame_idx": 3, "cls": "player", "x1": 2, "y1": 2,
            "x2": 21, "y2": 40, "score": 0.95,
        }) + "\n", encoding="utf-8")

        output = root / "prepared"
        original_argv = sys.argv
        sys.argv = [
            "prepare_box_gt_window.py",
            "--video", str(video),
            "--tracklets", str(tracklets),
            "--identities", str(identities),
            "--detections", str(detections),
            "--window", "2:4",
            "--output", str(output),
        ]
        try:
            assert prepare.main() == 0
        finally:
            sys.argv = original_argv

        prefill = json.loads((output / "prefill.json").read_text(encoding="utf-8"))
        assert len(prefill) == 4
        assert {row["box_key"] for row in prefill} == {
            "t:0:1:2", "t:0:1:3", "t:0:2:3", "t:0:2:4"
        }
        flipped = next(row for row in prefill if row["box_key"] == "t:0:1:3")
        assert flipped["team"] == "A"
        assert flipped["observed_team"] == "B"
        manifest = json.loads((output / "manifest.json").read_text(encoding="utf-8"))
        assert manifest["counts"] == {
            "frames": 3,
            "prefill_boxes": 4,
            "prefill_gids": 2,
            "identity_rows": 2,
            "detection_candidates": 1,
            "empty_prefill_frames": 0,
        }
        assert len(list((output / "frames").glob("*.jpg"))) == 3
        assert len(list((output / "thumbs").glob("*.jpg"))) == 2


def main() -> int:
    test_window_validation()
    print("[OK] test_window_validation", flush=True)
    test_prepare_end_to_end()
    print("[OK] test_prepare_end_to_end", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
