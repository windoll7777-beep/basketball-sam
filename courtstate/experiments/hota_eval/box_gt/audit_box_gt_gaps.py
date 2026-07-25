"""Rank box-GT identity gaps with two-sided optical-flow evidence.

This tool is deliberately advisory: it never emits corrections and never marks
a frame reviewed.  It propagates the last/next reviewed box through real pixels,
checks forward/backward agreement, and aligns the fused prediction with frozen
detection candidates.  Reviewers can use the JSON report to focus on gaps that
have independent motion and detector evidence without treating interpolation as
ground truth.
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path

import cv2
import numpy as np


@dataclass(frozen=True)
class Box:
    x1: float
    y1: float
    x2: float
    y2: float

    @classmethod
    def from_row(cls, row: dict[str, object]) -> "Box":
        return cls(*(float(row[key]) for key in ("x1", "y1", "x2", "y2")))


@dataclass(frozen=True)
class FlowStep:
    box: Box
    features: int
    median_fb_error: float
    displacement_mad: float


def box_iou(left: Box, right: Box) -> float:
    x1, y1 = max(left.x1, right.x1), max(left.y1, right.y1)
    x2, y2 = min(left.x2, right.x2), min(left.y2, right.y2)
    intersection = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    left_area = max(0.0, left.x2 - left.x1) * max(0.0, left.y2 - left.y1)
    right_area = max(0.0, right.x2 - right.x1) * max(0.0, right.y2 - right.y1)
    union = left_area + right_area - intersection
    return intersection / union if union > 0 else 0.0


def fuse_boxes(left: Box, right: Box) -> Box:
    return Box(
        0.5 * (left.x1 + right.x1),
        0.5 * (left.y1 + right.y1),
        0.5 * (left.x2 + right.x2),
        0.5 * (left.y2 + right.y2),
    )


def consecutive_runs(values: list[int]) -> list[list[int]]:
    runs: list[list[int]] = []
    for value in sorted(values):
        if not runs or value > runs[-1][-1] + 1:
            runs.append([value])
        else:
            runs[-1].append(value)
    return runs


def load_reviewed_boxes(path: Path) -> tuple[dict[tuple[int, int], Box], dict[int, list[Box]]]:
    by_identity: dict[tuple[int, int], Box] = {}
    by_frame: dict[int, list[Box]] = defaultdict(list)
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        row = json.loads(line)
        if row.get("attrs", {}).get("role") != "player":
            continue
        key = (int(row["frame_idx"]), int(row["gid"]))
        if key in by_identity:
            raise RuntimeError(f"{path}:{line_number}: duplicate player identity {key}")
        box = Box.from_row(row)
        by_identity[key] = box
        by_frame[key[0]].append(box)
    return by_identity, by_frame


def load_detections(path: Path) -> dict[int, list[tuple[Box, float]]]:
    rows = json.loads(path.read_text(encoding="utf-8"))
    detections: dict[int, list[tuple[Box, float]]] = defaultdict(list)
    for row in rows:
        detections[int(row["frame_idx"])].append((Box.from_row(row), float(row["score"])))
    return detections


def load_gray_frames(frames_dir: Path, frame_start: int, frame_end: int) -> dict[int, np.ndarray]:
    frames: dict[int, np.ndarray] = {}
    for frame_idx in range(frame_start, frame_end + 1):
        path = frames_dir / f"f{frame_idx:06d}.jpg"
        image = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
        if image is None:
            raise RuntimeError(f"cannot read frame {path}")
        frames[frame_idx] = image
    return frames


def track_step(previous: np.ndarray, current: np.ndarray, box: Box) -> FlowStep | None:
    height, width = previous.shape[:2]
    x1 = max(0, min(width - 1, round(box.x1)))
    y1 = max(0, min(height - 1, round(box.y1)))
    x2 = max(x1 + 1, min(width, round(box.x2)))
    y2 = max(y1 + 1, min(height, round(box.y2)))
    mask = np.zeros_like(previous)
    mask[y1:y2, x1:x2] = 255
    points = cv2.goodFeaturesToTrack(
        previous, mask=mask, maxCorners=120, qualityLevel=0.01,
        minDistance=4, blockSize=5,
    )
    if points is None or len(points) < 3:
        return None
    forward, status_forward, _ = cv2.calcOpticalFlowPyrLK(
        previous, current, points, None,
        winSize=(21, 21), maxLevel=3,
        criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01),
    )
    if forward is None or status_forward is None:
        return None
    backward, status_backward, _ = cv2.calcOpticalFlowPyrLK(
        current, previous, forward, None,
        winSize=(21, 21), maxLevel=3,
        criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01),
    )
    if backward is None or status_backward is None:
        return None
    source = points.reshape(-1, 2)
    target = forward.reshape(-1, 2)
    returned = backward.reshape(-1, 2)
    fb_error = np.linalg.norm(source - returned, axis=1)
    valid = (
        status_forward.reshape(-1).astype(bool)
        & status_backward.reshape(-1).astype(bool)
        & np.isfinite(target).all(axis=1)
        & (fb_error <= 1.5)
    )
    if int(valid.sum()) < 3:
        return None
    displacement = target[valid] - source[valid]
    median = np.median(displacement, axis=0)
    distance = np.linalg.norm(displacement - median, axis=1)
    mad = float(np.median(distance))
    inliers = distance <= max(2.0, 3.0 * mad)
    if int(inliers.sum()) < 3:
        return None
    dx, dy = np.median(displacement[inliers], axis=0)
    tracked = Box(
        max(0.0, min(width - 1.0, box.x1 + float(dx))),
        max(0.0, min(height - 1.0, box.y1 + float(dy))),
        max(1.0, min(float(width), box.x2 + float(dx))),
        max(1.0, min(float(height), box.y2 + float(dy))),
    )
    return FlowStep(
        box=tracked,
        features=int(inliers.sum()),
        median_fb_error=float(np.median(fb_error[valid][inliers])),
        displacement_mad=mad,
    )


def propagate(
    frames: dict[int, np.ndarray], anchor_frame: int, anchor_box: Box, target_frame: int,
) -> tuple[Box, list[FlowStep]] | None:
    direction = 1 if target_frame > anchor_frame else -1
    box = anchor_box
    steps: list[FlowStep] = []
    for previous_idx in range(anchor_frame, target_frame, direction):
        current_idx = previous_idx + direction
        step = track_step(frames[previous_idx], frames[current_idx], box)
        if step is None:
            return None
        box = step.box
        steps.append(step)
    return box, steps


def analyze(
    reviewed_boxes: Path,
    frames_dir: Path,
    detections_path: Path,
    expected_gids: list[int],
    frame_start: int,
    frame_end: int,
    max_gap: int,
    min_flow_iou: float,
    min_candidate_iou: float,
    max_candidate_existing_iou: float,
    min_features: int,
) -> dict[str, object]:
    by_identity, by_frame = load_reviewed_boxes(reviewed_boxes)
    detections = load_detections(detections_path)
    frames = load_gray_frames(frames_dir, frame_start, frame_end)
    gaps: list[dict[str, object]] = []
    suggested_frames = 0
    for gid in expected_gids:
        missing = [frame for frame in range(frame_start, frame_end + 1)
                   if (frame, gid) not in by_identity]
        for run in consecutive_runs(missing):
            previous_anchor = next(
                (frame for frame in range(run[0] - 1, frame_start - 1, -1)
                 if (frame, gid) in by_identity), None,
            )
            next_anchor = next(
                (frame for frame in range(run[-1] + 1, frame_end + 1)
                 if (frame, gid) in by_identity), None,
            )
            gap_row: dict[str, object] = {
                "gid": gid,
                "start": run[0],
                "end": run[-1],
                "length": len(run),
                "previous_anchor": previous_anchor,
                "next_anchor": next_anchor,
                "frames": [],
            }
            if previous_anchor is None or next_anchor is None or len(run) > max_gap:
                gap_row["status"] = "boundary_or_too_long"
                gaps.append(gap_row)
                continue
            frame_rows: list[dict[str, object]] = []
            for frame_idx in run:
                forward = propagate(
                    frames, previous_anchor, by_identity[(previous_anchor, gid)], frame_idx,
                )
                backward = propagate(
                    frames, next_anchor, by_identity[(next_anchor, gid)], frame_idx,
                )
                if forward is None or backward is None:
                    frame_rows.append({"frame_idx": frame_idx, "status": "flow_failed"})
                    continue
                forward_box, forward_steps = forward
                backward_box, backward_steps = backward
                fused = fuse_boxes(forward_box, backward_box)
                candidates = detections.get(frame_idx, [])
                best_box, best_score = max(
                    candidates, key=lambda item: box_iou(item[0], fused),
                    default=(None, 0.0),
                )
                flow_iou = box_iou(forward_box, backward_box)
                candidate_iou = box_iou(best_box, fused) if best_box is not None else 0.0
                existing_iou = max(
                    (box_iou(best_box, existing) for existing in by_frame.get(frame_idx, [])),
                    default=0.0,
                ) if best_box is not None else 0.0
                forward_features = min(step.features for step in forward_steps)
                backward_features = min(step.features for step in backward_steps)
                suggested = (
                    flow_iou >= min_flow_iou
                    and candidate_iou >= min_candidate_iou
                    and existing_iou <= max_candidate_existing_iou
                    and forward_features >= min_features
                    and backward_features >= min_features
                )
                suggested_frames += int(suggested)
                frame_rows.append({
                    "frame_idx": frame_idx,
                    "status": "suggested_for_visual_review" if suggested else "manual_review",
                    "suggested": suggested,
                    "forward_box": asdict(forward_box),
                    "backward_box": asdict(backward_box),
                    "fused_box": asdict(fused),
                    "candidate_box": asdict(best_box) if best_box is not None else None,
                    "candidate_score": round(best_score, 6),
                    "flow_agreement_iou": round(flow_iou, 6),
                    "candidate_iou": round(candidate_iou, 6),
                    "candidate_existing_iou": round(existing_iou, 6),
                    "forward_min_features": forward_features,
                    "backward_min_features": backward_features,
                })
            gap_row["status"] = "analyzed"
            gap_row["frames"] = frame_rows
            gaps.append(gap_row)
    return {
        "schema_version": 1,
        "advisory_only": True,
        "policy": "suggestions require visual review and never imply frame_status=reviewed",
        "parameters": {
            "expected_gids": expected_gids,
            "frame_start": frame_start,
            "frame_end": frame_end,
            "max_gap": max_gap,
            "min_flow_iou": min_flow_iou,
            "min_candidate_iou": min_candidate_iou,
            "max_candidate_existing_iou": max_candidate_existing_iou,
            "min_features": min_features,
        },
        "summary": {
            "gaps": len(gaps),
            "missing_frames": sum(row["length"] for row in gaps),
            "suggested_frames": suggested_frames,
        },
        "gaps": gaps,
    }


def parse_gids(value: str) -> list[int]:
    gids = [int(item) for item in value.split(",") if item.strip()]
    if not gids or any(gid <= 0 for gid in gids) or len(set(gids)) != len(gids):
        raise argparse.ArgumentTypeError("expected unique positive gids separated by commas")
    return gids


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reviewed-boxes", required=True, type=Path)
    parser.add_argument("--frames-dir", required=True, type=Path)
    parser.add_argument("--det-candidates", required=True, type=Path)
    parser.add_argument("--expected-gids", required=True, type=parse_gids)
    parser.add_argument("--frame-start", required=True, type=int)
    parser.add_argument("--frame-end", required=True, type=int)
    parser.add_argument("--max-gap", type=int, default=12)
    parser.add_argument("--min-flow-iou", type=float, default=0.5)
    parser.add_argument("--min-candidate-iou", type=float, default=0.5)
    parser.add_argument("--max-candidate-existing-iou", type=float, default=0.5)
    parser.add_argument("--min-features", type=int, default=4)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    if args.frame_start > args.frame_end:
        parser.error("--frame-start must be <= --frame-end")
    report = analyze(
        args.reviewed_boxes, args.frames_dir, args.det_candidates,
        args.expected_gids, args.frame_start, args.frame_end,
        args.max_gap, args.min_flow_iou, args.min_candidate_iou,
        args.max_candidate_existing_iou, args.min_features,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    summary = report["summary"]
    print(
        f"gaps={summary['gaps']} missing_frames={summary['missing_frames']} "
        f"suggested_frames={summary['suggested_frames']} -> {args.output}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
