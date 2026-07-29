"""Rank raw-track gaps that may cross an identity boundary.

The detector is advisory-only.  It combines a gap-local jersey colour change,
observed-team change, motion residual, and box-scale change.  It never emits a
cut or identity label; reviewers must compare the event with Gold evidence.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_jsonl(path: Path) -> list[dict]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def frame_of(row: dict) -> int:
    return int(row["video_frame_idx"] if "video_frame_idx" in row else row["frame_idx"])


def tracklet_key_of(row: dict) -> str:
    return (
        f"{int(row.get('shot_id', 0))}:{int(row.get('tracklet_id', row.get('obj_id')))}"
    )


def resolve_frame(frames_dir: Path, frame_idx: int) -> Path | None:
    for name in (f"f{frame_idx:06d}.jpg", f"f{frame_idx}.jpg", f"{frame_idx:06d}.jpg"):
        path = frames_dir / name
        if path.exists():
            return path
    return None


def _clip_box(row: dict, width: int, height: int) -> tuple[int, int, int, int] | None:
    x1 = max(0, min(width, int(round(float(row["x1"])))))
    y1 = max(0, min(height, int(round(float(row["y1"])))))
    x2 = max(0, min(width, int(round(float(row["x2"])))))
    y2 = max(0, min(height, int(round(float(row["y2"])))))
    if x2 - x1 < 8 or y2 - y1 < 16:
        return None
    return x1, y1, x2, y2


def jersey_histogram(image: np.ndarray, row: dict) -> np.ndarray | None:
    """Return a normalized HSV torso histogram, excluding most head/legs."""
    height, width = image.shape[:2]
    box = _clip_box(row, width, height)
    if box is None:
        return None
    x1, y1, x2, y2 = box
    box_width, box_height = x2 - x1, y2 - y1
    torso_x1 = x1 + round(0.15 * box_width)
    torso_x2 = x2 - round(0.15 * box_width)
    torso_y1 = y1 + round(0.08 * box_height)
    torso_y2 = y1 + round(0.58 * box_height)
    torso = image[torso_y1:torso_y2, torso_x1:torso_x2]
    if torso.size < 64:
        return None
    hsv = cv2.cvtColor(torso, cv2.COLOR_BGR2HSV)
    histogram = cv2.calcHist(
        [hsv], [0, 1, 2], None, [12, 4, 4], [0, 180, 0, 256, 0, 256]
    )
    histogram = cv2.normalize(histogram, None, alpha=1.0, norm_type=cv2.NORM_L1)
    return histogram.reshape(-1)


def mean_descriptor(
    rows: list[dict], frames_dir: Path
) -> tuple[np.ndarray | None, list[int]]:
    descriptors = []
    used_frames = []
    for row in rows:
        frame_idx = frame_of(row)
        path = resolve_frame(frames_dir, frame_idx)
        image = cv2.imread(str(path)) if path else None
        if image is None:
            continue
        descriptor = jersey_histogram(image, row)
        if descriptor is not None:
            descriptors.append(descriptor)
            used_frames.append(frame_idx)
    if not descriptors:
        return None, used_frames
    mean = np.mean(np.stack(descriptors), axis=0)
    total = float(mean.sum())
    return (mean / total if total else mean), used_frames


def appearance_distance(
    left: np.ndarray | None, right: np.ndarray | None
) -> float | None:
    if left is None or right is None:
        return None
    return float(
        cv2.compareHist(
            left.astype(np.float32), right.astype(np.float32), cv2.HISTCMP_BHATTACHARYYA
        )
    )


def stable_team(rows: list[dict]) -> str | None:
    values = [str(row.get("team")) for row in rows if row.get("team") in {"A", "B"}]
    if not values:
        return None
    counts = Counter(values)
    value, count = counts.most_common(1)[0]
    return value if count > len(values) / 2 else None


def footpoint(row: dict) -> np.ndarray:
    return np.array([(float(row["x1"]) + float(row["x2"])) / 2.0, float(row["y2"])])


def motion_residual(left_rows: list[dict], right_row: dict) -> float:
    """Residual at recovery, normalized by average person-box height."""
    left = left_rows[-1]
    velocity = np.zeros(2, dtype=np.float64)
    if len(left_rows) >= 2:
        first = left_rows[0]
        delta_frames = max(1, frame_of(left) - frame_of(first))
        velocity = (footpoint(left) - footpoint(first)) / delta_frames
    elapsed = frame_of(right_row) - frame_of(left)
    prediction = footpoint(left) + velocity * elapsed
    residual_px = float(np.linalg.norm(footpoint(right_row) - prediction))
    left_height = float(left["y2"]) - float(left["y1"])
    right_height = float(right_row["y2"]) - float(right_row["y1"])
    return residual_px / max(1.0, (left_height + right_height) / 2.0)


def scale_change(left_row: dict, right_row: dict) -> float:
    left_height = max(1.0, float(left_row["y2"]) - float(left_row["y1"]))
    right_height = max(1.0, float(right_row["y2"]) - float(right_row["y1"]))
    return abs(math.log(right_height / left_height))


def risk_score(
    missing_frames: int,
    colour_distance: float | None,
    team_flip: bool,
    normalized_motion_residual: float,
    log_scale_change: float,
    *,
    gap_saturation_frames: int = 10,
) -> float:
    if gap_saturation_frames < 1:
        raise ValueError("gap_saturation_frames must be positive")
    appearance_term = (
        0.0 if colour_distance is None else min(1.0, colour_distance / 0.65)
    )
    score = (
        0.50 * appearance_term
        + 0.25 * float(team_flip)
        + 0.10 * min(1.0, missing_frames / gap_saturation_frames)
        + 0.10 * min(1.0, normalized_motion_residual / 1.5)
        + 0.05 * min(1.0, log_scale_change / 0.40)
    )
    return min(1.0, score)


def detect_events(
    tracklets: list[dict],
    frames_dir: Path,
    frame_start: int | None = None,
    frame_end: int | None = None,
    context_frames: int = 3,
    min_missing_frames: int = 1,
    score_threshold: float = 0.55,
    appearance_threshold: float = 0.38,
    gap_saturation_frames: int = 10,
) -> list[dict]:
    grouped: dict[str, list[dict]] = defaultdict(list)
    for row in tracklets:
        frame_idx = frame_of(row)
        if frame_start is not None and frame_idx < frame_start:
            continue
        if frame_end is not None and frame_idx > frame_end:
            continue
        grouped[tracklet_key_of(row)].append(row)

    events = []
    for key, rows in sorted(grouped.items()):
        rows.sort(key=frame_of)
        for left_index, (left, right) in enumerate(zip(rows, rows[1:])):
            missing = frame_of(right) - frame_of(left) - 1
            if missing < min_missing_frames:
                continue
            left_context = rows[
                max(0, left_index - context_frames + 1) : left_index + 1
            ]
            right_context = rows[left_index + 1 : left_index + 1 + context_frames]
            left_descriptor, left_descriptor_frames = mean_descriptor(
                left_context, frames_dir
            )
            right_descriptor, right_descriptor_frames = mean_descriptor(
                right_context, frames_dir
            )
            colour_distance = appearance_distance(left_descriptor, right_descriptor)
            left_team = stable_team(left_context)
            right_team = stable_team(right_context)
            team_flip = (
                left_team is not None
                and right_team is not None
                and left_team != right_team
            )
            residual = motion_residual(left_context, right)
            scale = scale_change(left, right)
            score = risk_score(
                missing,
                colour_distance,
                team_flip,
                residual,
                scale,
                gap_saturation_frames=gap_saturation_frames,
            )
            strong_identity_cue = team_flip or (
                colour_distance is not None and colour_distance >= appearance_threshold
            )
            candidate = score >= score_threshold and strong_identity_cue
            reasons = []
            if team_flip:
                reasons.append("observed_team_flip")
            if colour_distance is None:
                reasons.append("appearance_unavailable")
            elif colour_distance >= appearance_threshold:
                reasons.append("jersey_colour_change")
            if residual >= 1.0:
                reasons.append("large_motion_residual")
            if scale >= 0.30:
                reasons.append("large_scale_change")
            events.append(
                {
                    "tracklet_key": key,
                    "left_frame": frame_of(left),
                    "right_frame": frame_of(right),
                    "missing_frames": missing,
                    "score": round(score, 6),
                    "boundary_candidate": candidate,
                    "reasons": reasons,
                    "features": {
                        "jersey_colour_distance": None
                        if colour_distance is None
                        else round(colour_distance, 6),
                        "left_observed_team": left_team,
                        "right_observed_team": right_team,
                        "observed_team_flip": team_flip,
                        "motion_residual_box_heights": round(residual, 6),
                        "log_box_height_change": round(scale, 6),
                        "left_descriptor_frames": left_descriptor_frames,
                        "right_descriptor_frames": right_descriptor_frames,
                    },
                }
            )
    return events


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tracklets", required=True, type=Path)
    parser.add_argument("--frames-dir", required=True, type=Path)
    parser.add_argument("--frame-start", type=int)
    parser.add_argument("--frame-end", type=int)
    parser.add_argument("--context-frames", type=int, default=3)
    parser.add_argument("--min-missing-frames", type=int, default=1)
    parser.add_argument("--score-threshold", type=float, default=0.55)
    parser.add_argument("--appearance-threshold", type=float, default=0.38)
    parser.add_argument("--gap-saturation-frames", type=int, default=10)
    parser.add_argument("--output", required=True, type=Path)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.context_frames < 1 or args.gap_saturation_frames < 1:
        raise ValueError(
            "--context-frames and --gap-saturation-frames must be positive"
        )
    if (
        args.frame_start is not None
        and args.frame_end is not None
        and args.frame_end < args.frame_start
    ):
        raise ValueError("--frame-end must be >= --frame-start")
    events = detect_events(
        load_jsonl(args.tracklets),
        args.frames_dir,
        args.frame_start,
        args.frame_end,
        args.context_frames,
        args.min_missing_frames,
        args.score_threshold,
        args.appearance_threshold,
        args.gap_saturation_frames,
    )
    report = {
        "schema_version": 1,
        "advisory_only": True,
        "policy": "boundary candidates require Gold review and never cut tracks automatically",
        "inputs": {
            "tracklets": {
                "path": str(args.tracklets),
                "sha256": sha256_file(args.tracklets),
            },
            "frames_dir": str(args.frames_dir),
            "frame_start": args.frame_start,
            "frame_end": args.frame_end,
        },
        "parameters": {
            "context_frames": args.context_frames,
            "min_missing_frames": args.min_missing_frames,
            "score_threshold": args.score_threshold,
            "appearance_threshold": args.appearance_threshold,
            "gap_saturation_frames": args.gap_saturation_frames,
        },
        "summary": {
            "gap_events": len(events),
            "boundary_candidates": sum(event["boundary_candidate"] for event in events),
            "appearance_unavailable": sum(
                event["features"]["jersey_colour_distance"] is None for event in events
            ),
        },
        "events": events,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(report["summary"], ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
