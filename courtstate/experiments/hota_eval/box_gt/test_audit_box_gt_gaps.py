from __future__ import annotations

import json
import tempfile
from pathlib import Path

import cv2
import numpy as np

import audit_box_gt_gaps as audit


def test_two_sided_flow_suggests_moving_box() -> None:
    with tempfile.TemporaryDirectory() as temp_dir:
        root = Path(temp_dir)
        frames = root / "frames"
        frames.mkdir()
        detections = []
        reviewed = []
        for frame_idx in range(6):
            x1 = 12 + frame_idx * 3
            box = [x1, 18, x1 + 22, 48]
            image = np.zeros((64, 96, 3), dtype=np.uint8)
            cv2.rectangle(image, (box[0], box[1]), (box[2], box[3]), (255, 255, 255), -1)
            cv2.line(image, (box[0], box[1]), (box[2], box[3]), (80, 80, 80), 2)
            assert cv2.imwrite(str(frames / f"f{frame_idx:06d}.jpg"), image)
            if frame_idx in (0, 5):
                reviewed.append({
                    "frame_idx": frame_idx,
                    "gid": 1,
                    "x1": box[0], "y1": box[1], "x2": box[2], "y2": box[3],
                    "attrs": {"role": "player"},
                })
            else:
                detections.append({
                    "frame_idx": frame_idx,
                    "x1": box[0], "y1": box[1], "x2": box[2], "y2": box[3],
                    "score": 0.9,
                })
        reviewed_path = root / "reviewed_boxes.jsonl"
        reviewed_path.write_text(
            "".join(json.dumps(row) + "\n" for row in reviewed), encoding="utf-8",
        )
        detections_path = root / "detections.json"
        detections_path.write_text(json.dumps(detections), encoding="utf-8")

        report = audit.analyze(
            reviewed_path, frames, detections_path, [1], 0, 5,
            max_gap=5, min_flow_iou=0.7, min_candidate_iou=0.7,
            max_candidate_existing_iou=0.5, min_features=3,
        )
        assert report["summary"] == {"gaps": 1, "missing_frames": 4, "suggested_frames": 4}
        gap = report["gaps"][0]
        assert gap["previous_anchor"] == 0
        assert gap["next_anchor"] == 5
        assert all(row["suggested"] for row in gap["frames"])
        assert all(row["flow_agreement_iou"] > 0.9 for row in gap["frames"])


def test_boundary_gap_is_not_suggested() -> None:
    with tempfile.TemporaryDirectory() as temp_dir:
        root = Path(temp_dir)
        frames = root / "frames"
        frames.mkdir()
        for frame_idx in range(3):
            assert cv2.imwrite(
                str(frames / f"f{frame_idx:06d}.jpg"),
                np.zeros((32, 32, 3), dtype=np.uint8),
            )
        reviewed_path = root / "reviewed_boxes.jsonl"
        reviewed_path.write_text(json.dumps({
            "frame_idx": 2, "gid": 1,
            "x1": 1, "y1": 1, "x2": 10, "y2": 20,
            "attrs": {"role": "player"},
        }) + "\n", encoding="utf-8")
        detections_path = root / "detections.json"
        detections_path.write_text("[]", encoding="utf-8")

        report = audit.analyze(
            reviewed_path, frames, detections_path, [1], 0, 2,
            max_gap=5, min_flow_iou=0.5, min_candidate_iou=0.5,
            max_candidate_existing_iou=0.5, min_features=3,
        )
        assert report["summary"]["suggested_frames"] == 0
        assert report["gaps"][0]["status"] == "boundary_or_too_long"


def test_candidate_overlapping_existing_player_is_not_suggested() -> None:
    with tempfile.TemporaryDirectory() as temp_dir:
        root = Path(temp_dir)
        frames = root / "frames"
        frames.mkdir()
        reviewed = []
        detections = []
        for frame_idx in range(4):
            x1 = 10 + frame_idx * 2
            box = [x1, 10, x1 + 18, 38]
            image = np.zeros((48, 72, 3), dtype=np.uint8)
            cv2.rectangle(image, (box[0], box[1]), (box[2], box[3]), (255, 255, 255), -1)
            cv2.line(image, (box[0], box[1]), (box[2], box[3]), (80, 80, 80), 2)
            assert cv2.imwrite(str(frames / f"f{frame_idx:06d}.jpg"), image)
            if frame_idx in (0, 3):
                reviewed.append({
                    "frame_idx": frame_idx, "gid": 1,
                    "x1": box[0], "y1": box[1], "x2": box[2], "y2": box[3],
                    "attrs": {"role": "player"},
                })
            else:
                reviewed.append({
                    "frame_idx": frame_idx, "gid": 2,
                    "x1": box[0], "y1": box[1], "x2": box[2], "y2": box[3],
                    "attrs": {"role": "player"},
                })
                detections.append({
                    "frame_idx": frame_idx,
                    "x1": box[0], "y1": box[1], "x2": box[2], "y2": box[3],
                    "score": 0.95,
                })
        reviewed_path = root / "reviewed_boxes.jsonl"
        reviewed_path.write_text(
            "".join(json.dumps(row) + "\n" for row in reviewed), encoding="utf-8",
        )
        detections_path = root / "detections.json"
        detections_path.write_text(json.dumps(detections), encoding="utf-8")

        report = audit.analyze(
            reviewed_path, frames, detections_path, [1], 0, 3,
            max_gap=3, min_flow_iou=0.7, min_candidate_iou=0.7,
            max_candidate_existing_iou=0.5, min_features=3,
        )
        assert report["summary"]["suggested_frames"] == 0
        rows = report["gaps"][0]["frames"]
        assert all(row["candidate_existing_iou"] > 0.99 for row in rows)


def main() -> int:
    test_two_sided_flow_suggests_moving_box()
    print("[OK] test_two_sided_flow_suggests_moving_box", flush=True)
    test_boundary_gap_is_not_suggested()
    print("[OK] test_boundary_gap_is_not_suggested", flush=True)
    test_candidate_overlapping_existing_player_is_not_suggested()
    print("[OK] test_candidate_overlapping_existing_player_is_not_suggested", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
