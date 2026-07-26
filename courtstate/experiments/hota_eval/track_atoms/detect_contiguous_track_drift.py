"""Rank identity drift inside frame-contiguous raw tracks.

This advisory detector compares stable windows on both sides of a possible
change point.  A guard band keeps the most overlapped frames out of both
descriptors.  It never chooses an identity or cuts a track automatically.
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np

from detect_track_atom_boundaries import (
    appearance_distance,
    frame_of,
    jersey_histogram,
    resolve_frame,
    sha256_file,
)


def load_rows(path: Path) -> list[dict]:
    """Load either a JSON array or JSON Lines track file."""
    text = path.read_text(encoding="utf-8")
    stripped = text.lstrip()
    if stripped.startswith("["):
        payload = json.loads(text)
        if not isinstance(payload, list):
            raise ValueError("JSON track input must be an array")
        return payload
    return [json.loads(line) for line in text.splitlines() if line.strip()]


def tracklet_key_of(row: dict) -> str:
    if row.get("tracklet_key") is not None:
        return str(row["tracklet_key"])
    tracklet_id = row.get("tracklet_id", row.get("obj_id"))
    if tracklet_id is None:
        raise KeyError("track row has no tracklet_key, tracklet_id, or obj_id")
    return f'{int(row.get("shot_id", 0))}:{int(tracklet_id)}'


def observed_team_of(row: dict) -> str | None:
    value = row.get("observed_team", row.get("team"))
    return str(value) if value in {"A", "B"} else None


def stable_observed_team(rows: list[dict]) -> str | None:
    values = [value for row in rows if (value := observed_team_of(row)) is not None]
    if not values:
        return None
    value, count = Counter(values).most_common(1)[0]
    return value if count > len(values) / 2 else None


def row_key(row: dict) -> tuple[str, int]:
    return tracklet_key_of(row), frame_of(row)


def precompute_descriptors(
    tracklets: list[dict], frames_dir: Path
) -> tuple[dict[tuple[str, int], np.ndarray | None], int]:
    """Decode every needed frame once, then discard it before the next frame."""
    by_frame: dict[int, list[dict]] = defaultdict(list)
    for row in tracklets:
        by_frame[frame_of(row)].append(row)

    descriptors: dict[tuple[str, int], np.ndarray | None] = {}
    missing_images = 0
    for frame_idx, rows in sorted(by_frame.items()):
        frame_path = resolve_frame(frames_dir, frame_idx)
        image = cv2.imread(str(frame_path)) if frame_path else None
        if image is None:
            missing_images += 1
            for row in rows:
                descriptors[row_key(row)] = None
            continue
        for row in rows:
            descriptors[row_key(row)] = jersey_histogram(image, row)
    return descriptors, missing_images


def mean_descriptor(
    rows: list[dict], descriptors: dict[tuple[str, int], np.ndarray | None]
) -> tuple[np.ndarray | None, list[int]]:
    values = []
    frames = []
    for row in rows:
        descriptor = descriptors.get(row_key(row))
        if descriptor is None:
            continue
        values.append(descriptor)
        frames.append(frame_of(row))
    if not values:
        return None, frames
    mean = np.mean(np.stack(values), axis=0)
    total = float(mean.sum())
    return (mean / total if total else mean), frames


def is_frame_contiguous(rows: list[dict]) -> bool:
    frames = [frame_of(row) for row in rows]
    return all(right == left + 1 for left, right in zip(frames, frames[1:]))


def drift_score(colour_distance: float | None, team_flip: bool) -> float:
    appearance_term = 0.0 if colour_distance is None else min(1.0, colour_distance / 0.65)
    return min(1.0, 0.65 * appearance_term + 0.35 * float(team_flip))


def _suppress_nearby(candidates: list[dict], separation_frames: int) -> list[dict]:
    """Keep the strongest candidate in each local change-point cluster."""
    kept: list[dict] = []
    for candidate in sorted(candidates, key=lambda item: (-item["score"], item["split_after_frame"])):
        if any(
            candidate["tracklet_key"] == other["tracklet_key"]
            and abs(candidate["split_after_frame"] - other["split_after_frame"]) <= separation_frames
            for other in kept
        ):
            continue
        kept.append(candidate)
    return sorted(kept, key=lambda item: (item["tracklet_key"], item["split_after_frame"]))


def detect_contiguous_drift(
    tracklets: list[dict],
    frames_dir: Path,
    *,
    frame_start: int | None = None,
    frame_end: int | None = None,
    context_frames: int = 4,
    guard_frames: int = 2,
    min_context_frames: int = 3,
    score_threshold: float = 0.55,
    appearance_threshold: float = 0.38,
    separation_frames: int = 8,
) -> tuple[list[dict], dict]:
    filtered = [
        row
        for row in tracklets
        if (frame_start is None or frame_of(row) >= frame_start)
        and (frame_end is None or frame_of(row) <= frame_end)
    ]
    descriptors, missing_images = precompute_descriptors(filtered, frames_dir)
    grouped: dict[str, list[dict]] = defaultdict(list)
    for row in filtered:
        grouped[tracklet_key_of(row)].append(row)

    evaluated_splits = 0
    unavailable_splits = 0
    raw_candidates = []
    for tracklet_key, rows in sorted(grouped.items()):
        rows.sort(key=frame_of)
        for split_index in range(len(rows) - 1):
            left = rows[split_index]
            right = rows[split_index + 1]
            if frame_of(right) != frame_of(left) + 1:
                continue

            left_end = split_index - guard_frames
            right_start = split_index + 1 + guard_frames
            left_start = max(0, left_end - context_frames + 1)
            right_end = min(len(rows), right_start + context_frames)
            left_context = rows[left_start:left_end + 1]
            right_context = rows[right_start:right_end]
            if len(left_context) < min_context_frames or len(right_context) < min_context_frames:
                continue
            guard_span = rows[left_end:right_start + 1]
            if (
                not is_frame_contiguous(left_context)
                or not is_frame_contiguous(guard_span)
                or not is_frame_contiguous(right_context)
            ):
                continue

            evaluated_splits += 1
            left_descriptor, left_frames = mean_descriptor(left_context, descriptors)
            right_descriptor, right_frames = mean_descriptor(right_context, descriptors)
            colour_distance = appearance_distance(left_descriptor, right_descriptor)
            if colour_distance is None:
                unavailable_splits += 1
            left_team = stable_observed_team(left_context)
            right_team = stable_observed_team(right_context)
            team_flip = left_team is not None and right_team is not None and left_team != right_team
            score = drift_score(colour_distance, team_flip)
            strong_identity_cue = team_flip or (
                colour_distance is not None and colour_distance >= appearance_threshold
            )
            if score < score_threshold or not strong_identity_cue:
                continue

            reasons = []
            if team_flip:
                reasons.append("sustained_observed_team_flip")
            if colour_distance is not None and colour_distance >= appearance_threshold:
                reasons.append("stable_window_colour_change")
            raw_candidates.append({
                "tracklet_key": tracklet_key,
                "split_after_frame": frame_of(left),
                "left_stable_frame": frame_of(left_context[-1]),
                "right_stable_frame": frame_of(right_context[0]),
                "ambiguous_frame_start": frame_of(left_context[-1]) + 1,
                "ambiguous_frame_end": frame_of(right_context[0]) - 1,
                "score": round(score, 6),
                "boundary_candidate": True,
                "reasons": reasons,
                "features": {
                    "stable_window_colour_distance": (
                        None if colour_distance is None else round(colour_distance, 6)
                    ),
                    "left_observed_team": left_team,
                    "right_observed_team": right_team,
                    "observed_team_flip": team_flip,
                    "left_descriptor_frames": left_frames,
                    "right_descriptor_frames": right_frames,
                },
            })

    candidates = _suppress_nearby(raw_candidates, separation_frames)
    summary = {
        "tracklets": len(grouped),
        "evaluated_contiguous_splits": evaluated_splits,
        "raw_boundary_candidates": len(raw_candidates),
        "boundary_candidates_after_suppression": len(candidates),
        "appearance_unavailable_splits": unavailable_splits,
        "missing_frame_images": missing_images,
    }
    return candidates, summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tracklets", required=True, type=Path)
    parser.add_argument("--frames-dir", required=True, type=Path)
    parser.add_argument("--frame-start", type=int)
    parser.add_argument("--frame-end", type=int)
    parser.add_argument("--context-frames", type=int, default=4)
    parser.add_argument("--guard-frames", type=int, default=2)
    parser.add_argument("--min-context-frames", type=int, default=3)
    parser.add_argument("--score-threshold", type=float, default=0.55)
    parser.add_argument("--appearance-threshold", type=float, default=0.38)
    parser.add_argument("--separation-frames", type=int, default=8)
    parser.add_argument("--output", required=True, type=Path)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.context_frames < 1 or args.min_context_frames < 1:
        raise ValueError("context frame counts must be positive")
    if args.guard_frames < 0 or args.separation_frames < 0:
        raise ValueError("guard and separation frame counts must be non-negative")
    if args.min_context_frames > args.context_frames:
        raise ValueError("--min-context-frames cannot exceed --context-frames")
    if args.frame_start is not None and args.frame_end is not None and args.frame_end < args.frame_start:
        raise ValueError("--frame-end must be >= --frame-start")

    candidates, summary = detect_contiguous_drift(
        load_rows(args.tracklets),
        args.frames_dir,
        frame_start=args.frame_start,
        frame_end=args.frame_end,
        context_frames=args.context_frames,
        guard_frames=args.guard_frames,
        min_context_frames=args.min_context_frames,
        score_threshold=args.score_threshold,
        appearance_threshold=args.appearance_threshold,
        separation_frames=args.separation_frames,
    )
    report = {
        "schema_version": 1,
        "advisory_only": True,
        "policy": "candidates require Gold review; ambiguous guard frames remain unknown",
        "inputs": {
            "tracklets": {"path": str(args.tracklets), "sha256": sha256_file(args.tracklets)},
            "frames_dir": str(args.frames_dir),
            "frame_start": args.frame_start,
            "frame_end": args.frame_end,
        },
        "parameters": {
            "context_frames": args.context_frames,
            "guard_frames": args.guard_frames,
            "min_context_frames": args.min_context_frames,
            "score_threshold": args.score_threshold,
            "appearance_threshold": args.appearance_threshold,
            "separation_frames": args.separation_frames,
        },
        "summary": summary,
        "candidates": candidates,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(
        f"wrote {len(candidates)} advisory candidates from "
        f"{summary['evaluated_contiguous_splits']} contiguous splits to {args.output}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
