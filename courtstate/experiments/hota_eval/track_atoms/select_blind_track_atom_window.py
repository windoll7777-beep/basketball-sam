"""Select a held-out track-atom window without reading identity labels.

Ranking uses only frozen observation geometry, observed team, raw-track gaps,
and track start/end churn.  The chosen interval must be frozen before detector
outputs or human review are opened.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

from detect_contiguous_track_drift import load_rows, tracklet_key_of
from detect_track_atom_boundaries import frame_of, sha256_file


def parse_range(value: str) -> tuple[int, int]:
    try:
        start_text, end_text = value.split(":", 1)
        start, end = int(start_text), int(end_text)
    except (ValueError, TypeError) as error:
        raise argparse.ArgumentTypeError("range must be START:END inclusive") from error
    if start < 0 or end < start:
        raise argparse.ArgumentTypeError("range must satisfy 0 <= START <= END")
    return start, end


def intersection_over_min_area(left: dict, right: dict) -> float:
    intersection_width = max(
        0.0,
        min(float(left["x2"]), float(right["x2"]))
        - max(float(left["x1"]), float(right["x1"])),
    )
    intersection_height = max(
        0.0,
        min(float(left["y2"]), float(right["y2"]))
        - max(float(left["y1"]), float(right["y1"])),
    )
    intersection = intersection_width * intersection_height
    left_area = max(0.0, float(left["x2"]) - float(left["x1"])) * max(
        0.0, float(left["y2"]) - float(left["y1"])
    )
    right_area = max(0.0, float(right["x2"]) - float(right["x1"])) * max(
        0.0, float(right["y2"]) - float(right["y1"])
    )
    denominator = min(left_area, right_area)
    return intersection / denominator if denominator > 0 else 0.0


def prepare(rows: list[dict]) -> tuple[dict[int, list[dict]], dict[str, list[int]]]:
    by_frame: dict[int, list[dict]] = defaultdict(list)
    frames_by_track: dict[str, list[int]] = defaultdict(list)
    seen = set()
    for row in rows:
        frame_idx = frame_of(row)
        tracklet_key = tracklet_key_of(row)
        key = (tracklet_key, frame_idx)
        if key in seen:
            raise ValueError(f"duplicate track observation: {key}")
        seen.add(key)
        by_frame[frame_idx].append(row)
        frames_by_track[tracklet_key].append(frame_idx)
    for frame_rows in by_frame.values():
        frame_rows.sort(key=tracklet_key_of)
    for track_frames in frames_by_track.values():
        track_frames.sort()
    return by_frame, frames_by_track


def window_metrics(
    by_frame: dict[int, list[dict]],
    frames_by_track: dict[str, list[int]],
    start: int,
    end: int,
    contact_ioa: float,
    high_ioa: float,
) -> dict:
    rows = 0
    tracks = set()
    contact_pairs = same_team_contacts = high_overlap_pairs = 0
    contact_frames = same_team_contact_frames = high_overlap_frames = 0
    for frame_idx in range(start, end + 1):
        frame_rows = by_frame.get(frame_idx, [])
        rows += len(frame_rows)
        tracks.update(tracklet_key_of(row) for row in frame_rows)
        frame_contact = frame_same_team = frame_high = False
        for left_index, left in enumerate(frame_rows):
            for right in frame_rows[left_index + 1 :]:
                overlap = intersection_over_min_area(left, right)
                if overlap >= contact_ioa:
                    contact_pairs += 1
                    frame_contact = True
                    if left.get("team") in {"A", "B"} and left.get("team") == right.get(
                        "team"
                    ):
                        same_team_contacts += 1
                        frame_same_team = True
                if overlap >= high_ioa:
                    high_overlap_pairs += 1
                    frame_high = True
        contact_frames += frame_contact
        same_team_contact_frames += frame_same_team
        high_overlap_frames += frame_high

    gap_events = track_starts = track_ends = 0
    for tracklet_key, track_frames in frames_by_track.items():
        if start <= track_frames[0] <= end:
            track_starts += 1
        if start <= track_frames[-1] <= end:
            track_ends += 1
        selected = [frame for frame in track_frames if start <= frame <= end]
        gap_events += sum(
            right > left + 1 for left, right in zip(selected, selected[1:])
        )
    return {
        "start": start,
        "end": end,
        "frame_count": end - start + 1,
        "observation_rows": rows,
        "unique_tracks": len(tracks),
        "contact_pair_events": contact_pairs,
        "contact_frames": contact_frames,
        "same_team_contact_pair_events": same_team_contacts,
        "same_team_contact_frames": same_team_contact_frames,
        "high_overlap_pair_events": high_overlap_pairs,
        "high_overlap_frames": high_overlap_frames,
        "gap_events": gap_events,
        "track_start_events": track_starts,
        "track_end_events": track_ends,
        "track_churn_events": track_starts + track_ends,
    }


def rank_key(metrics: dict) -> tuple:
    return (
        metrics["same_team_contact_pair_events"],
        metrics["high_overlap_pair_events"],
        metrics["gap_events"],
        metrics["track_churn_events"],
        metrics["contact_pair_events"],
        metrics["observation_rows"],
        -metrics["start"],
    )


def overlaps_excluded(start: int, end: int, excluded: list[tuple[int, int]]) -> bool:
    return any(
        start <= excluded_end and excluded_start <= end
        for excluded_start, excluded_end in excluded
    )


def select(
    rows: list[dict],
    candidate_range: tuple[int, int],
    window_frames: int,
    stride: int,
    excluded: list[tuple[int, int]],
    contact_ioa: float,
    high_ioa: float,
    top_k: int,
) -> dict:
    if window_frames < 2 or stride < 1 or top_k < 1:
        raise ValueError("window-frames must be >=2; stride/top-k must be positive")
    if not 0 <= contact_ioa <= high_ioa <= 1:
        raise ValueError("overlap thresholds must satisfy 0 <= contact <= high <= 1")
    by_frame, frames_by_track = prepare(rows)
    candidate_start, candidate_end = candidate_range
    last_start = candidate_end - window_frames + 1
    candidates = []
    for start in range(candidate_start, last_start + 1, stride):
        end = start + window_frames - 1
        if overlaps_excluded(start, end, excluded):
            continue
        candidates.append(
            window_metrics(
                by_frame,
                frames_by_track,
                start,
                end,
                contact_ioa,
                high_ioa,
            )
        )
    if not candidates:
        raise ValueError("no eligible candidate windows")
    ranked = sorted(candidates, key=rank_key, reverse=True)
    return {
        "schema_version": 1,
        "labels_used": False,
        "review_opened": False,
        "detector_outputs_opened": False,
        "selection_fields": [
            "frame_idx",
            "shot_id+tracklet_id",
            "bbox_geometry",
            "observed_team_alias=team",
        ],
        "freeze_policy": (
            "freeze selected interval before detector outputs or human review are opened"
        ),
        "parameters": {
            "candidate_range": list(candidate_range),
            "window_frames": window_frames,
            "stride": stride,
            "excluded_ranges": [list(value) for value in excluded],
            "contact_ioa": contact_ioa,
            "high_ioa": high_ioa,
            "rank_order": [
                "same_team_contact_pair_events",
                "high_overlap_pair_events",
                "gap_events",
                "track_churn_events",
                "contact_pair_events",
                "observation_rows",
                "earlier_start_tiebreak",
            ],
        },
        "eligible_windows": len(candidates),
        "selected": ranked[0],
        "top_candidates": ranked[:top_k],
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tracklets", required=True, type=Path)
    parser.add_argument("--candidate-range", required=True, type=parse_range)
    parser.add_argument("--window-frames", type=int, default=121)
    parser.add_argument("--stride", type=int, default=1)
    parser.add_argument("--exclude", action="append", type=parse_range, default=[])
    parser.add_argument("--contact-ioa", type=float, default=0.10)
    parser.add_argument("--high-ioa", type=float, default=0.30)
    parser.add_argument("--top-k", type=int, default=20)
    parser.add_argument("--output", required=True, type=Path)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    report = select(
        load_rows(args.tracklets),
        args.candidate_range,
        args.window_frames,
        args.stride,
        args.exclude,
        args.contact_ioa,
        args.high_ioa,
        args.top_k,
    )
    report["input"] = {
        "path": str(args.tracklets),
        "sha256": sha256_file(args.tracklets),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(
        json.dumps(report["selected"], ensure_ascii=False, sort_keys=True), flush=True
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
