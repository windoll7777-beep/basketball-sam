"""Extract global and pose-guided visible-part ReID embeddings."""
from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np


PART_KEYPOINTS = {
    "head": [0, 1, 2, 3, 4],
    "torso": [5, 6, 11, 12],
    "left_arm": [5, 7, 9],
    "right_arm": [6, 8, 10],
    "left_leg": [11, 13, 15],
    "right_leg": [12, 14, 16],
    "shoes": [15, 16],
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--video", type=Path)
    parser.add_argument("--samples", type=Path)
    parser.add_argument("--pose", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--reid", default="osnet_x1_0_msmt17.pt")
    parser.add_argument("--device", default="0")
    parser.add_argument("--padding", type=float, default=0.18)
    parser.add_argument("--self-test", action="store_true")
    return parser.parse_args()


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def part_box(points: list, indexes: list[int], frame_shape: tuple[int, int], padding: float) -> list[int] | None:
    valid = [points[index] for index in indexes if index < len(points) and points[index] is not None]
    minimum = 1 if len(indexes) <= 2 else 2
    if len(valid) < minimum:
        return None
    xs = [float(point[0]) for point in valid]
    ys = [float(point[1]) for point in valid]
    width = max(xs) - min(xs)
    height = max(ys) - min(ys)
    base = max(width, height, 12.0)
    pad = base * padding
    if len(indexes) == 2:
        pad = max(pad, 10.0)
    frame_height, frame_width = frame_shape
    x1 = max(0, int(min(xs) - pad))
    y1 = max(0, int(min(ys) - pad))
    x2 = min(frame_width, int(max(xs) + pad) + 1)
    y2 = min(frame_height, int(max(ys) + pad) + 1)
    return [x1, y1, x2, y2] if x2 - x1 >= 8 and y2 - y1 >= 8 else None


def self_test() -> int:
    points = [None] * 17
    points[5] = [20, 20]
    points[6] = [40, 20]
    points[11] = [22, 60]
    points[12] = [38, 60]
    assert part_box(points, PART_KEYPOINTS["torso"], (100, 100), 0.1) is not None
    assert part_box(points, PART_KEYPOINTS["head"], (100, 100), 0.1) is None
    print("ok", flush=True)
    return 0


def main() -> int:
    args = parse_args()
    if args.self_test:
        return self_test()
    if args.video is None or args.samples is None or args.pose is None or args.output is None:
        raise ValueError("--video, --samples, --pose, and --output required")
    samples = read_jsonl(args.samples)
    poses = read_jsonl(args.pose)
    pose_by_key = {(int(row["frame_idx"]), int(row["obj_id"])): row["pose"] for row in poses}
    by_frame: dict[int, list[dict]] = defaultdict(list)
    for sample in samples:
        by_frame[int(sample["frame_idx"])].append(sample)

    from boxmot.reid.core.reid import ReID

    model = ReID(args.reid, device=args.device, half=True).model
    cap = cv2.VideoCapture(str(args.video))
    if not cap.isOpened():
        raise RuntimeError(f"cannot open {args.video}")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    written = 0
    visibility_counts = defaultdict(int)
    with args.output.open("w") as target:
        for frame_idx in sorted(by_frame):
            cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
            ok, frame = cap.read()
            if not ok:
                continue
            frame_height, frame_width = frame.shape[:2]
            requests = []
            records = []
            for sample in by_frame[frame_idx]:
                pose = pose_by_key.get((frame_idx, int(sample["source_tracklet_id"])), {"keypoints": [None] * 17, "pose_quality": 0.0})
                boxes = {"global": [int(value) for value in sample["bbox"]]}
                for part, indexes in PART_KEYPOINTS.items():
                    boxes[part] = part_box(pose.get("keypoints", []), indexes, (frame_height, frame_width), args.padding)
                record = {
                    "sample_id": sample["sample_id"],
                    "frame_idx": frame_idx,
                    "shot_id": sample["shot_id"],
                    "source_tracklet_id": sample["source_tracklet_id"],
                    "positive_group_key": sample["positive_group_key"],
                    "pose_quality": float(pose.get("pose_quality", 0.0)),
                    "part_boxes": boxes,
                    "visibility": {name: box is not None for name, box in boxes.items()},
                    "embeddings": {},
                }
                records.append(record)
                for name, box in boxes.items():
                    if box is not None:
                        requests.append((len(records) - 1, name, box))
            if requests:
                features = model.get_features(np.asarray([request[2] for request in requests], dtype=float), frame)
                for (record_index, name, _), feature in zip(requests, features):
                    records[record_index]["embeddings"][name] = [round(float(value), 4) for value in feature]
                    visibility_counts[name] += 1
            for record in records:
                target.write(json.dumps(record, ensure_ascii=False, sort_keys=True) + "\n")
                written += 1
            if frame_idx % 20 == 0:
                print(f"frame {frame_idx} written={written}", flush=True)
    cap.release()
    print(json.dumps({"written": written, "visible_embeddings": dict(visibility_counts)}, sort_keys=True), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
