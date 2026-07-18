"""Build SAM-assisted ReID crops from conservative player tracklets."""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import statistics
import sys
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np


SCHEMA_VERSION = 1


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--video", required=True, type=Path)
    parser.add_argument("--tracklets", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--start-frame", required=True, type=int)
    parser.add_argument("--frames", type=int, default=100)
    parser.add_argument("--frame-key", choices=("frame_idx", "clip_frame"), default="frame_idx")
    parser.add_argument("--sam-config", default="sam2_hiera_b+.yaml")
    parser.add_argument("--sam-weights", required=True, type=Path)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--min-width", type=int, default=20)
    parser.add_argument("--min-height", type=int, default=40)
    parser.add_argument("--min-mask-area", type=int, default=400)
    parser.add_argument("--min-mask-fill", type=float, default=0.12)
    parser.add_argument("--max-mask-fill", type=float, default=0.95)
    parser.add_argument("--min-group-median-sam-score", type=float, default=0.75)
    parser.add_argument(
        "--group-score-policy",
        choices=("median_drop", "sample_gate"),
        default="median_drop",
        help="R7 drops a whole low-median group; recovery mode keeps its samples for the unchanged per-sample gate.",
    )
    parser.add_argument("--allowed-court-regions", default="inside")
    parser.add_argument("--contact-samples", type=int, default=60)
    parser.add_argument("--seed", type=int, default=198)
    return parser.parse_args()


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_rows(path: Path, start: int, end: int, frame_key: str = "frame_idx") -> dict[int, list[dict]]:
    if frame_key not in {"frame_idx", "clip_frame"}:
        raise ValueError(f"unsupported frame key: {frame_key}")
    rows: dict[int, list[dict]] = defaultdict(list)
    with path.open() as source:
        for line in source:
            row = json.loads(line)
            video_frame_idx = int(row[frame_key])
            if start <= video_frame_idx < end and row.get("cls", "player") == "player":
                rows[video_frame_idx].append(row)
    return rows


def write_image(path: Path, image: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(path), image):
        raise RuntimeError(f"failed to write {path}")


def make_contact_sheet(samples: list[dict], output: Path, limit: int) -> int:
    selected = sorted(samples, key=lambda row: (row["quality_score"], row["sample_id"]))[:limit]
    tiles: list[np.ndarray] = []
    for row in selected:
        bbox = cv2.imread(str(output / row["bbox_crop_path"]))
        masked = cv2.imread(str(output / row["masked_crop_path"]))
        frame = cv2.imread(str(output / row["frame_crop_path"]))
        if bbox is None or masked is None or frame is None:
            continue
        height = 180
        panels = []
        for image in (frame, bbox, masked):
            scale = height / image.shape[0]
            panels.append(cv2.resize(image, (max(1, int(image.shape[1] * scale)), height)))
        tile = np.hstack(panels)
        cv2.putText(tile, row["sample_id"], (6, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)
        tiles.append(tile)
    if not tiles:
        return 0
    columns = min(4, len(tiles))
    tile_width = max(tile.shape[1] for tile in tiles)
    padded = [cv2.copyMakeBorder(tile, 0, 0, 0, tile_width - tile.shape[1], cv2.BORDER_CONSTANT) for tile in tiles]
    blank = np.zeros_like(padded[0])
    rows = []
    for start in range(0, len(padded), columns):
        row = padded[start : start + columns]
        rows.append(np.hstack(row + [blank] * (columns - len(row))))
    write_image(output / "contact_sheet.jpg", np.vstack(rows))
    return len(padded)


def build_pairs(samples: list[dict], seed: int) -> tuple[list[dict], list[dict], list[dict]]:
    by_group: dict[str, list[dict]] = defaultdict(list)
    by_frame: dict[int, list[dict]] = defaultdict(list)
    for sample in samples:
        by_group[sample["positive_group_key"]].append(sample)
        by_frame[sample["frame_idx"]].append(sample)

    positives = []
    for group, group_rows in sorted(by_group.items()):
        ordered = sorted(group_rows, key=lambda row: row["frame_idx"])
        positives.extend(
            {"a": left["sample_id"], "b": right["sample_id"], "label": "same", "group": group}
            for left, right in zip(ordered, ordered[1:])
        )

    negatives = []
    for frame_idx, frame_rows in sorted(by_frame.items()):
        for index, left in enumerate(frame_rows):
            for right in frame_rows[index + 1 :]:
                same_team = left.get("team_id") is not None and left.get("team_id") == right.get("team_id")
                negatives.append(
                    {
                        "a": left["sample_id"],
                        "b": right["sample_id"],
                        "label": "different",
                        "frame_idx": frame_idx,
                        "hard_negative": same_team,
                    }
                )

    random.Random(seed).shuffle(negatives)
    positive_by_group = defaultdict(list)
    for pair in positives:
        positive_by_group[pair["group"]].append(pair)
    negative_by_anchor = defaultdict(list)
    for pair in negatives:
        negative_by_anchor[pair["a"]].append(pair["b"])
        negative_by_anchor[pair["b"]].append(pair["a"])
    triplets = []
    for group_pairs in positive_by_group.values():
        for pair in group_pairs:
            candidates = negative_by_anchor.get(pair["a"], [])
            if candidates:
                triplets.append({"anchor": pair["a"], "positive": pair["b"], "negative": candidates[0]})
    return positives, negatives, triplets


def write_jsonl(path: Path, rows: list[dict]) -> None:
    with path.open("w") as output:
        for row in rows:
            output.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")


def main() -> int:
    args = parse_args()
    if not args.video.exists() or not args.tracklets.exists() or not args.sam_weights.exists():
        raise FileNotFoundError("video, tracklets, or SAM weights missing")
    end_frame = args.start_frame + args.frames
    rows_by_frame = load_rows(args.tracklets, args.start_frame, end_frame, args.frame_key)
    allowed_court_regions = {value.strip() for value in args.allowed_court_regions.split(",") if value.strip()}
    args.output.mkdir(parents=True, exist_ok=True)

    import torch
    from sam2.build_sam import build_sam2
    from sam2.sam2_image_predictor import SAM2ImagePredictor

    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")
    predictor = SAM2ImagePredictor(build_sam2(args.sam_config, str(args.sam_weights), device=args.device))
    cap = cv2.VideoCapture(str(args.video))
    if not cap.isOpened():
        raise RuntimeError(f"cannot open {args.video}")

    samples: list[dict] = []
    rejected = Counter()
    detections = 0
    for video_frame_idx in range(args.start_frame, end_frame):
        cap.set(cv2.CAP_PROP_POS_FRAMES, video_frame_idx)
        ok, frame = cap.read()
        if not ok:
            rejected["frame_read"] += len(rows_by_frame.get(video_frame_idx, []))
            continue
        height, width = frame.shape[:2]
        frame_rows = rows_by_frame.get(video_frame_idx, [])
        if not frame_rows:
            continue
        predictor.set_image(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        for row in frame_rows:
            detections += 1
            if row.get("court_region", "unknown") not in allowed_court_regions:
                rejected["court_region"] += 1
                continue
            x1 = max(0, min(width - 1, int(round(float(row["x1"])))))
            y1 = max(0, min(height - 1, int(round(float(row["y1"])))))
            x2 = max(x1 + 1, min(width, int(round(float(row["x2"])))))
            y2 = max(y1 + 1, min(height, int(round(float(row["y2"])))))
            if x2 - x1 < args.min_width or y2 - y1 < args.min_height:
                rejected["small_bbox"] += 1
                continue
            masks, scores, _ = predictor.predict(box=np.array([x1, y1, x2, y2]), multimask_output=False)
            mask = masks[0].astype(np.uint8)
            crop_mask = mask[y1:y2, x1:x2]
            mask_area = int(crop_mask.sum())
            box_area = int((x2 - x1) * (y2 - y1))
            fill = mask_area / box_area
            if mask_area < args.min_mask_area:
                rejected["small_mask"] += 1
                continue
            if fill < args.min_mask_fill or fill > args.max_mask_fill:
                rejected["mask_fill"] += 1
                continue

            shot_id = int(row.get("shot_id", 0))
            tracklet_id = int(row.get("tracklet_id", row.get("obj_id")))
            source_frame_idx = int(row["frame_idx"])
            sample_id = f"f{source_frame_idx:06d}_s{shot_id:03d}_t{tracklet_id:04d}"
            relative_dir = Path(f"samples/{sample_id}")
            bbox_crop = frame[y1:y2, x1:x2]
            masked_crop = np.zeros_like(bbox_crop)
            masked_crop[crop_mask > 0] = bbox_crop[crop_mask > 0]
            rgba = cv2.cvtColor(bbox_crop, cv2.COLOR_BGR2BGRA)
            rgba[:, :, 3] = crop_mask * 255
            frame_crop = frame[max(0, y1 - 20) : min(height, y2 + 20), max(0, x1 - 20) : min(width, x2 + 20)].copy()
            cv2.rectangle(frame_crop, (min(20, x1), min(20, y1)), (min(frame_crop.shape[1] - 1, x2 - max(0, x1 - 20)), min(frame_crop.shape[0] - 1, y2 - max(0, y1 - 20))), (0, 255, 0), 2)

            paths = {
                "mask_path": str(relative_dir / "mask.png"),
                "bbox_crop_path": str(relative_dir / "bbox.jpg"),
                "masked_crop_path": str(relative_dir / "masked.jpg"),
                "rgba_crop_path": str(relative_dir / "rgba.png"),
                "frame_crop_path": str(relative_dir / "frame.jpg"),
            }
            write_image(args.output / paths["mask_path"], crop_mask * 255)
            write_image(args.output / paths["bbox_crop_path"], bbox_crop)
            write_image(args.output / paths["masked_crop_path"], masked_crop)
            write_image(args.output / paths["rgba_crop_path"], rgba)
            write_image(args.output / paths["frame_crop_path"], frame_crop)
            quality_score = float(scores[0]) * min(1.0, fill / 0.35)
            samples.append(
                {
                    "sample_id": sample_id,
                    "frame_idx": source_frame_idx,
                    "video_frame_idx": video_frame_idx,
                    "shot_id": shot_id,
                    "source_tracklet_id": tracklet_id,
                    "sam_object_id": sample_id,
                    "positive_group_key": f"shot{shot_id}:tracklet{tracklet_id}",
                    "team_id": row.get("team_id") or row.get("team"),
                    "bbox": [x1, y1, x2, y2],
                    "crop_size": [x2 - x1, y2 - y1],
                    "mask_area": mask_area,
                    "mask_fill": fill,
                    "sam_score": float(scores[0]),
                    "quality_score": quality_score,
                    "visibility": "border" if x1 == 0 or y1 == 0 or x2 == width or y2 == height else "full",
                    **paths,
                }
            )
        if (video_frame_idx - args.start_frame + 1) % 10 == 0:
            print(
                f"video_frame {video_frame_idx} samples={len(samples)} "
                f"rejected={sum(rejected.values())}",
                flush=True,
            )
    cap.release()

    scores_by_group: dict[str, list[float]] = defaultdict(list)
    for sample in samples:
        scores_by_group[sample["positive_group_key"]].append(sample["sam_score"])
    low_score_groups = {
        group for group, scores in scores_by_group.items() if statistics.median(scores) < args.min_group_median_sam_score
    }
    rejected_groups = low_score_groups if args.group_score_policy == "median_drop" else set()
    if rejected_groups:
        kept_samples = [sample for sample in samples if sample["positive_group_key"] not in rejected_groups]
        rejected["low_group_sam_score"] += len(samples) - len(kept_samples)
        samples = kept_samples

    positives, negatives, triplets = build_pairs(samples, args.seed)
    write_jsonl(args.output / "samples.jsonl", samples)
    write_jsonl(args.output / "positive_pairs.jsonl", positives)
    write_jsonl(args.output / "negative_pairs.jsonl", negatives)
    write_jsonl(args.output / "triplets.jsonl", triplets)
    contact_count = make_contact_sheet(samples, args.output, args.contact_samples)
    stats = {
        "detections": detections,
        "valid_samples": len(samples),
        "sam_success_rate": len(samples) / detections if detections else 0.0,
        "rejected": dict(rejected),
        "rejected_groups": sorted(rejected_groups),
        "low_score_groups": sorted(low_score_groups),
        "positive_groups": len({row["positive_group_key"] for row in samples}),
        "positive_pairs": len(positives),
        "negative_pairs": len(negatives),
        "hard_negative_pairs": sum(bool(row["hard_negative"]) for row in negatives),
        "triplets": len(triplets),
        "contact_samples": contact_count,
    }
    manifest = {
        "schema_version": SCHEMA_VERSION,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "video": str(args.video),
        "video_sha256": sha256(args.video),
        "tracklets": str(args.tracklets),
        "tracklets_sha256": sha256(args.tracklets),
        "sam_weights": str(args.sam_weights),
        "sam_weights_sha256": sha256(args.sam_weights),
        "parameters": vars(args) | {"video": str(args.video), "tracklets": str(args.tracklets), "output": str(args.output), "sam_weights": str(args.sam_weights)},
        "stats": stats,
    }
    (args.output / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True) + "\n")
    print(json.dumps(stats, ensure_ascii=False, sort_keys=True), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
