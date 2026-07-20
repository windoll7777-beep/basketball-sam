"""Masked-crop ReID pair evaluation: does SAM-cleaned evidence help?

For each frozen GT pair (blind review, CBA), compute prototype cosine
similarity twice per tracklet: once from raw box crops (production path,
boxmot OSNet) and once from SAM2-masked frames (background suppressed before
the same OSNet call). Scored against human GT (same/different) with AUC and
zero-false-merge recall. This is a feature-quality A/B; it does not change
the frozen association pipeline.
"""
from __future__ import annotations

import argparse
import json
import os

os.environ.pop("CUDA_VISIBLE_DEVICES", None)  # bb198 sets it to a literal "cuda"
os.environ["CUDA_VISIBLE_DEVICES"] = "0"

from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--video", required=True, type=Path)
    parser.add_argument("--tracklets", required=True, type=Path)
    parser.add_argument("--gt", required=True, type=Path)
    parser.add_argument("--reid", required=True, type=Path)
    parser.add_argument("--sam", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--frames-per-side", type=int, default=3)
    parser.add_argument("--device", default="0")
    return parser.parse_args()


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def key_parts(key: str) -> tuple[int, int]:
    shot, tracklet = key.split(":")
    return int(shot), int(tracklet)


def auc(positives: list[float], negatives: list[float]) -> float | None:
    if not positives or not negatives:
        return None
    wins = total = 0
    for pos in positives:
        for neg in negatives:
            total += 1
            wins += 1.0 if pos > neg else 0.5 if pos == neg else 0.0
    return wins / total


def zero_fp_recall(positives: list[float], negatives: list[float]) -> float | None:
    """Recall at the strictest threshold that keeps every negative below it."""
    if not positives or not negatives:
        return None
    threshold = max(negatives)
    return sum(1 for pos in positives if pos > threshold) / len(positives)


def best_f1(positives: list[float], negatives: list[float]) -> tuple[float, float]:
    candidates = sorted(set(positives + negatives), reverse=True)
    best = (0.0, 0.0)
    for threshold in candidates:
        tp = sum(1 for pos in positives if pos >= threshold)
        fp = sum(1 for neg in negatives if neg >= threshold)
        fn = len(positives) - tp
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        if f1 > best[0]:
            best = (f1, threshold)
    return best


def main() -> int:
    args = parse_args()
    gt_rows = [row for row in read_jsonl(args.gt) if row["gt_label"] in ("same", "different")]
    if not gt_rows:
        raise RuntimeError("no decisive GT labels")

    track_rows: dict[tuple[int, int], list[dict]] = defaultdict(list)
    for row in read_jsonl(args.tracklets):
        key = (int(row.get("shot_id", 0)), int(row.get("tracklet_id", row.get("obj_id"))))
        track_rows[key].append(row)
    for rows in track_rows.values():
        rows.sort(key=lambda row: int(row["video_frame_idx"]))

    wanted: dict[int, list[tuple[dict, dict]]] = defaultdict(list)  # frame -> [(row, side_tag)]
    pair_plan: list[dict] = []
    for gt in gt_rows:
        left_key = key_parts(gt["left_tracklet_key"])
        right_key = key_parts(gt["right_tracklet_key"])
        if left_key not in track_rows or right_key not in track_rows:
            raise RuntimeError(f"tracklet key missing: {gt['left_tracklet_key']} or {gt['right_tracklet_key']}")
        left_sample = track_rows[left_key][-args.frames_per_side :]
        right_sample = track_rows[right_key][: args.frames_per_side]
        pair_plan.append({"gt": gt, "left": left_sample, "right": right_sample})
        for row in left_sample + right_sample:
            wanted[int(row["video_frame_idx"])].append((row, None))

    from ultralytics import SAM

    sam = SAM(str(args.sam))
    from boxmot.reid.core.reid import ReID

    reid = ReID(str(args.reid), device=args.device, half=True).model

    cap = cv2.VideoCapture(str(args.video))
    if not cap.isOpened():
        raise RuntimeError(f"cannot open {args.video}")

    feat_raw: dict[int, np.ndarray] = {}
    feat_masked: dict[int, np.ndarray] = {}
    fallback = 0
    for frame_idx in sorted(wanted):
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
        ok, frame = cap.read()
        if not ok:
            raise RuntimeError(f"cannot decode frame {frame_idx}")
        rows = [row for row, _ in wanted[frame_idx]]
        bboxes = np.array([[r["x1"], r["y1"], r["x2"], r["y2"]] for r in rows], dtype=float)
        raw_feats = reid.get_features(bboxes, frame)
        result = sam(frame, bboxes=bboxes.tolist(), verbose=False)
        masks = result[0].masks
        for pos, (row, bbox) in enumerate(zip(rows, bboxes)):
            masked = frame
            used_mask = False
            if masks is not None and len(masks.data) > pos:
                mask = masks.data[pos].cpu().numpy()
                if mask.shape != frame.shape[:2]:
                    mask = cv2.resize(mask.astype(np.uint8), (frame.shape[1], frame.shape[0]))
                if mask[int((bbox[1] + bbox[3]) / 2), int((bbox[0] + bbox[2]) / 2)] > 0:
                    masked = (frame * mask[:, :, None]).astype(frame.dtype)
                    used_mask = True
            if not used_mask:
                fallback += 1
            masked_feat = reid.get_features(bbox[None, :], masked)[0]
            feat_raw[id(row)] = np.asarray(raw_feats[pos], dtype=float)
            feat_masked[id(row)] = np.asarray(masked_feat, dtype=float)
        if frame_idx % 100 == 0:
            print(f"frame {frame_idx} rows={len(feat_raw)}", flush=True)
    cap.release()

    def prototype(samples: list[dict], feats: dict[int, np.ndarray]) -> np.ndarray:
        vectors = []
        for row in samples:
            vec = feats[id(row)]
            norm = np.linalg.norm(vec)
            vectors.append(vec / norm if norm else vec)
        proto = np.mean(vectors, axis=0)
        norm = np.linalg.norm(proto)
        return proto / norm if norm else proto

    results = []
    for plan in pair_plan:
        gt = plan["gt"]
        record = {
            "review_id": gt["review_id"],
            "gt_label": gt["gt_label"],
            "review_kind": gt["review_kind"],
            "candidate_flags": gt["candidate_flags"],
            "left_tracklet_key": gt["left_tracklet_key"],
            "right_tracklet_key": gt["right_tracklet_key"],
            "cos_raw": float(np.dot(prototype(plan["left"], feat_raw), prototype(plan["right"], feat_raw))),
            "cos_masked": float(np.dot(prototype(plan["left"], feat_masked), prototype(plan["right"], feat_masked))),
        }
        results.append(record)

    def summary(field: str, rows: list[dict]) -> dict:
        pos = [row[field] for row in rows if row["gt_label"] == "same"]
        neg = [row[field] for row in rows if row["gt_label"] == "different"]
        f1, threshold = best_f1(pos, neg)
        return {
            "same_n": len(pos),
            "different_n": len(neg),
            "same_mean": round(float(np.mean(pos)), 4) if pos else None,
            "different_mean": round(float(np.mean(neg)), 4) if neg else None,
            "auc": round(auc(pos, neg), 4) if auc(pos, neg) is not None else None,
            "recall_at_zero_fp": round(zero_fp_recall(pos, neg), 4) if zero_fp_recall(pos, neg) is not None else None,
            "best_f1": round(f1, 4),
            "best_f1_threshold": round(threshold, 4),
        }

    report = {
        "pairs": len(results),
        "sam_fallback_rows": fallback,
        "raw": summary("cos_raw", results),
        "masked": summary("cos_masked", results),
        "continuation_only": {
            "raw": summary("cos_raw", [r for r in results if r["review_kind"] == "continuation"]),
            "masked": summary("cos_masked", [r for r in results if r["review_kind"] == "continuation"]),
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w") as handle:
        for record in results:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
    (args.output.parent / f"{args.output.stem}-summary.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(report, ensure_ascii=False), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
