"""Phase 2 — 生成 player GT 草稿 + 修正模板 + review 视频。

Env:
    ANNOT_TRACKS      input tracks.jsonl
    ANNOT_VIDEO       input video
    ANNOT_MAX_FRAMES  max frames, default 300
    ANNOT_OUT_DIR     output dir, writes gt_draft.txt/corrections.csv/review.mp4
"""
from __future__ import annotations

import csv
import json
import os
import sys
from collections import defaultdict
from pathlib import Path

import cv2

TRACKS = Path(os.environ.get("ANNOT_TRACKS", "runs/cba2_occ_rec2/tracks.jsonl"))
VIDEO = Path(os.environ.get("ANNOT_VIDEO", "input_video/cba_test1.mov"))
MAX_FRAMES = int(os.environ.get("ANNOT_MAX_FRAMES", "300"))
OUT_DIR = Path(os.environ.get("ANNOT_OUT_DIR", "/tmp/hota_annot"))

PLAYER_PALETTE = [
    (0, 255, 0),
    (255, 0, 0),
    (0, 165, 255),
    (255, 0, 255),
    (0, 255, 255),
    (255, 255, 0),
    (0, 128, 255),
    (203, 192, 255),
    (180, 105, 255),
    (128, 0, 128),
]


def color_for(obj_id: int) -> tuple[int, int, int]:
    return PLAYER_PALETTE[obj_id % len(PLAYER_PALETTE)]


def load_players(path: Path, max_frames: int) -> dict[int, list[dict[str, int | float]]]:
    by_frame: dict[int, list[dict[str, int | float]]] = defaultdict(list)
    with path.open() as f:
        for line in f:
            row = json.loads(line)
            frame_idx = int(row["frame_idx"])
            if frame_idx >= max_frames or row.get("cls") != "player":
                continue
            by_frame[frame_idx].append(
                {
                    "frame_idx": frame_idx,
                    "obj_id": int(row["obj_id"]),
                    "x1": int(row["x1"]),
                    "y1": int(row["y1"]),
                    "x2": int(row["x2"]),
                    "y2": int(row["y2"]),
                }
            )
    return by_frame


def write_gt_draft(by_frame: dict[int, list[dict[str, int | float]]], out_path: Path) -> int:
    rows = 0
    with out_path.open("w") as f:
        for frame_idx in sorted(by_frame):
            for row in sorted(by_frame[frame_idx], key=lambda item: int(item["obj_id"])):
                x1 = float(row["x1"])
                y1 = float(row["y1"])
                w = float(row["x2"]) - x1
                h = float(row["y2"]) - y1
                f.write(
                    f"{frame_idx + 1},{int(row['obj_id'])},{x1:.2f},{y1:.2f},{w:.2f},{h:.2f},-1.0000,1,1\n"
                )
                rows += 1
    return rows


def write_corrections_template(out_path: Path) -> None:
    with out_path.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["action", "frame", "id", "start_frame", "end_frame", "from_id", "to_id"])


def write_review_video(
    by_frame: dict[int, list[dict[str, int | float]]],
    video_path: Path,
    out_path: Path,
    max_frames: int,
) -> int:
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"cannot open video: {video_path}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    writer = cv2.VideoWriter(
        str(out_path),
        cv2.VideoWriter_fourcc(*"mp4v"),
        fps,
        (width, height),
    )
    if not writer.isOpened():
        raise RuntimeError(f"cannot open writer: {out_path}")

    frame_idx = 0
    while frame_idx < max_frames:
        ok, frame = cap.read()
        if not ok:
            break
        for row in by_frame.get(frame_idx, []):
            x1 = int(row["x1"])
            y1 = int(row["y1"])
            x2 = int(row["x2"])
            y2 = int(row["y2"])
            obj_id = int(row["obj_id"])
            color = color_for(obj_id)
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
            label = f"P{obj_id}"
            (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
            cv2.rectangle(frame, (x1, max(y1 - th - 6, 0)), (x1 + tw + 4, y1), color, -1)
            cv2.putText(
                frame,
                label,
                (x1 + 2, max(y1 - 4, 12)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (0, 0, 0),
                1,
                cv2.LINE_AA,
            )
        cv2.putText(
            frame,
            f"frame={frame_idx + 1}",
            (12, 28),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )
        writer.write(frame)
        frame_idx += 1

    cap.release()
    writer.release()
    return frame_idx


def main() -> int:
    if not TRACKS.exists():
        print(f"tracks not found: {TRACKS}", file=sys.stderr, flush=True)
        return 1
    if not VIDEO.exists():
        print(f"video not found: {VIDEO}", file=sys.stderr, flush=True)
        return 1

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    gt_path = OUT_DIR / "gt_draft.txt"
    corrections_path = OUT_DIR / "corrections.csv"
    review_path = OUT_DIR / "review.mp4"

    players = load_players(TRACKS, MAX_FRAMES)
    gt_rows = write_gt_draft(players, gt_path)
    write_corrections_template(corrections_path)
    review_frames = write_review_video(players, VIDEO, review_path, MAX_FRAMES)

    print(f"players_frames={len(players)} gt_rows={gt_rows}", flush=True)
    print(f"wrote {gt_path}", flush=True)
    print(f"wrote {corrections_path}", flush=True)
    print(f"wrote {review_path} frames={review_frames}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
