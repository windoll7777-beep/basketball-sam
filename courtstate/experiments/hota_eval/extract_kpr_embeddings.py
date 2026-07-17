"""Run KPR on basketball crops with target and negative pose prompts."""
from __future__ import annotations

import argparse
import json
import os
import sys
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", required=True, type=Path)
    parser.add_argument("--samples", required=True, type=Path)
    parser.add_argument("--pose", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--kpr-root", required=True, type=Path)
    parser.add_argument("--config", default="configs/kpr/imagenet/kpr_occ_posetrack_test.yaml")
    parser.add_argument("--batch-size", type=int, default=8)
    return parser.parse_args()


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def shifted_keypoints(points: list, bbox: list[int], crop_shape: tuple[int, int]) -> np.ndarray:
    output = np.zeros((17, 3), dtype=np.float32)
    height, width = crop_shape
    for index, point in enumerate(points[:17]):
        if point is None:
            continue
        x = float(point[0]) - bbox[0]
        y = float(point[1]) - bbox[1]
        if 0 <= x < width and 0 <= y < height:
            output[index] = [x, y, 1.0]
    return output


def main() -> int:
    args = parse_args()
    os.environ.setdefault("WANDB_MODE", "disabled")
    os.chdir(args.kpr_root)
    sys.path.insert(0, str(args.kpr_root))
    import matplotlib
    import matplotlib.cm
    import torch

    matplotlib.cm.get_cmap = matplotlib.colormaps.get_cmap
    from torchreid.scripts.builder import build_config
    from torchreid.tools.feature_extractor import KPRFeatureExtractor

    config = build_config(config_path=args.config)
    config.use_gpu = torch.cuda.is_available()
    extractor = KPRFeatureExtractor(config)

    samples = read_jsonl(args.samples)
    poses = read_jsonl(args.pose)
    pose_by_key = {(int(row["frame_idx"]), int(row["obj_id"])): row["pose"] for row in poses}
    pose_by_box = {(int(row["frame_idx"]), tuple(map(int, row["box"]))): row for row in poses}
    poses_by_frame: dict[int, list[tuple[int, dict]]] = defaultdict(list)
    for row in poses:
        poses_by_frame[int(row["frame_idx"])].append((int(row["obj_id"]), row["pose"]))

    args.output.parent.mkdir(parents=True, exist_ok=True)
    written = target_prompt_missing = 0
    with args.output.open("w") as target:
        for start in range(0, len(samples), args.batch_size):
            rows = samples[start : start + args.batch_size]
            batch = []
            metadata = []
            for row in rows:
                image = cv2.imread(str(args.dataset / row["bbox_crop_path"]))
                if image is None:
                    continue
                frame_idx = int(row["frame_idx"])
                matched_pose = pose_by_box.get((frame_idx, tuple(map(int, row["bbox"]))))
                matched_obj_id = int(matched_pose["obj_id"]) if matched_pose else int(row["source_tracklet_id"])
                pose = matched_pose["pose"] if matched_pose else pose_by_key.get(
                    (frame_idx, matched_obj_id), {"keypoints": [None] * 17}
                )
                target_points = shifted_keypoints(pose.get("keypoints", []), row["bbox"], image.shape[:2])
                if not target_points[:, 2].any():
                    target_prompt_missing += 1
                negatives = []
                for tracklet_id, other_pose in poses_by_frame[frame_idx]:
                    if tracklet_id == matched_obj_id:
                        continue
                    points = shifted_keypoints(other_pose.get("keypoints", []), row["bbox"], image.shape[:2])
                    if points[:, 2].any():
                        negatives.append(points)
                batch.append(
                    {
                        "image": image,
                        "keypoints_xyc": target_points,
                        "negative_kps": np.asarray(negatives, dtype=np.float32) if negatives else np.empty((0, 17, 3), dtype=np.float32),
                    }
                )
                metadata.append(row)
            if not batch:
                continue
            updated, embeddings, visibility, parts_masks = extractor(batch)
            embeddings_np = embeddings.detach().cpu().numpy() if hasattr(embeddings, "detach") else np.asarray(embeddings)
            visibility_np = visibility.detach().cpu().numpy() if hasattr(visibility, "detach") else np.asarray(visibility)
            for row, embedding, visible in zip(metadata, embeddings_np, visibility_np):
                record = {
                    "sample_id": row["sample_id"],
                    "frame_idx": row["frame_idx"],
                    "shot_id": row["shot_id"],
                    "source_tracklet_id": row["source_tracklet_id"],
                    "positive_group_key": row["positive_group_key"],
                    "embedding": np.asarray(embedding).round(5).tolist(),
                    "visibility_scores": np.asarray(visible, dtype=np.float32).round(5).tolist(),
                }
                target.write(json.dumps(record, ensure_ascii=False, sort_keys=True) + "\n")
                written += 1
            print(f"batch {start // args.batch_size + 1} written={written}", flush=True)
    print(json.dumps({"written": written, "target_prompt_missing": target_prompt_missing}, sort_keys=True), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
