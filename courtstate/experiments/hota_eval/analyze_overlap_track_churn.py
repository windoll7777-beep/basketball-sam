"""Measure overlap-associated track fragmentation without claiming identity accuracy."""
from __future__ import annotations

import argparse
import bisect
import json
import statistics
from collections import defaultdict
from pathlib import Path

from bbox_overlap import intersection_over_area


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--tracklets", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--overlap-ioa", type=float, default=0.25)
    parser.add_argument("--duplicate-ioa", type=float, default=0.80)
    parser.add_argument("--event-window", type=int, default=3)
    parser.add_argument("--jump-height-ratio", type=float, default=0.75)
    return parser.parse_args()


def bbox(row: dict) -> list[int]:
    return [int(row[key]) for key in ("x1", "y1", "x2", "y2")]


def symmetric_ioa(left: dict, right: dict) -> float:
    return max(intersection_over_area(bbox(left), bbox(right)), intersection_over_area(bbox(right), bbox(left)))


def near_any(frame: int, ordered_frames: list[int], window: int) -> bool:
    index = bisect.bisect_left(ordered_frames, frame)
    return any(abs(ordered_frames[candidate] - frame) <= window for candidate in (index - 1, index) if 0 <= candidate < len(ordered_frames))


def analyze(rows: list[dict], overlap_ioa: float, duplicate_ioa: float, event_window: int, jump_height_ratio: float) -> dict:
    by_frame: dict[tuple[int, int], list[dict]] = defaultdict(list)
    by_track: dict[tuple[int, int], list[dict]] = defaultdict(list)
    for row in rows:
        shot_id = int(row.get("shot_id", 0))
        frame_idx = int(row["frame_idx"])
        tracklet_id = int(row.get("tracklet_id", row["obj_id"]))
        by_frame[(shot_id, frame_idx)].append(row)
        by_track[(shot_id, tracklet_id)].append(row)

    crowded_by_shot: dict[int, set[int]] = defaultdict(set)
    duplicate_pairs = 0
    for (shot_id, frame_idx), frame_rows in by_frame.items():
        for left_index, left in enumerate(frame_rows):
            for right in frame_rows[left_index + 1 :]:
                ioa = symmetric_ioa(left, right)
                if ioa >= overlap_ioa:
                    crowded_by_shot[shot_id].add(frame_idx)
                if ioa >= duplicate_ioa:
                    duplicate_pairs += 1

    shot_bounds: dict[int, tuple[int, int]] = {}
    for shot_id, frame_idx in by_frame:
        lower, upper = shot_bounds.get(shot_id, (frame_idx, frame_idx))
        shot_bounds[shot_id] = (min(lower, frame_idx), max(upper, frame_idx))

    lengths: list[int] = []
    short_tracklets = 0
    crowd_starts = 0
    crowd_ends = 0
    jump_events = 0
    event_frames: set[tuple[int, int]] = set()
    event_details: set[tuple[str, int, int, int]] = set()
    for (shot_id, tracklet_id), track_rows in by_track.items():
        ordered = sorted(track_rows, key=lambda row: int(row["frame_idx"]))
        lengths.append(len(ordered))
        short_tracklets += len(ordered) < 10
        crowded = sorted(crowded_by_shot[shot_id])
        shot_start, shot_end = shot_bounds[shot_id]
        start = int(ordered[0]["frame_idx"])
        end = int(ordered[-1]["frame_idx"])
        if start > shot_start and near_any(start, crowded, event_window):
            crowd_starts += 1
            event_frames.add((shot_id, start))
            event_details.add(("crowd_start", shot_id, tracklet_id, start))
        if end < shot_end and near_any(end, crowded, event_window):
            crowd_ends += 1
            event_frames.add((shot_id, end))
            event_details.add(("crowd_end", shot_id, tracklet_id, end))
        for previous, current in zip(ordered, ordered[1:]):
            gap = int(current["frame_idx"]) - int(previous["frame_idx"])
            if gap < 1 or gap > 2:
                continue
            previous_height = max(1.0, float(previous["y2"]) - float(previous["y1"]))
            current_height = max(1.0, float(current["y2"]) - float(current["y1"]))
            previous_center = ((float(previous["x1"]) + float(previous["x2"])) / 2, (float(previous["y1"]) + float(previous["y2"])) / 2)
            current_center = ((float(current["x1"]) + float(current["x2"])) / 2, (float(current["y1"]) + float(current["y2"])) / 2)
            distance = ((current_center[0] - previous_center[0]) ** 2 + (current_center[1] - previous_center[1]) ** 2) ** 0.5
            if distance / ((previous_height + current_height) / 2) >= jump_height_ratio:
                jump_events += 1
                event_frames.add((shot_id, int(current["frame_idx"])))
                event_details.add(("normalized_jump", shot_id, tracklet_id, int(current["frame_idx"])))

    return {
        "schema_version": 1,
        "rows": len(rows),
        "tracklets": len(by_track),
        "short_tracklets_lt10": short_tracklets,
        "tracklet_length_median": statistics.median(lengths) if lengths else 0,
        "crowded_frames": sum(len(frames) for frames in crowded_by_shot.values()),
        "crowd_associated_starts": crowd_starts,
        "crowd_associated_ends": crowd_ends,
        "crowd_fragmentation_proxy": crowd_starts + crowd_ends,
        "high_overlap_duplicate_pairs": duplicate_pairs,
        "normalized_jump_events": jump_events,
        "diagnostic_event_frames": [
            {"shot_id": shot_id, "frame_idx": frame_idx} for shot_id, frame_idx in sorted(event_frames)
        ],
        "diagnostic_events": [
            {"kind": kind, "shot_id": shot_id, "tracklet_id": tracklet_id, "frame_idx": frame_idx}
            for kind, shot_id, tracklet_id, frame_idx in sorted(event_details, key=lambda item: item[1:])
        ],
        "warning": "Proxy metrics only; true ID switches require human identity GT.",
    }


def main() -> int:
    args = parse_args()
    rows = [json.loads(line) for line in args.tracklets.read_text().splitlines() if line.strip()]
    result = analyze(rows, args.overlap_ioa, args.duplicate_ioa, args.event_window, args.jump_height_ratio)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(result, ensure_ascii=False), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
