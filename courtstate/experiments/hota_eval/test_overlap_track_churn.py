"""Tests for overlap-associated track churn proxy metrics."""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from analyze_overlap_track_churn import analyze


def row(frame: int, track: int, box: tuple[int, int, int, int]) -> dict:
    return {
        "shot_id": 0,
        "frame_idx": frame,
        "tracklet_id": track,
        "obj_id": track,
        "x1": box[0],
        "y1": box[1],
        "x2": box[2],
        "y2": box[3],
    }


def t_overlap_near_track_end_and_start_is_counted() -> None:
    rows = [
        row(0, 1, (0, 0, 10, 20)),
        row(1, 1, (5, 0, 15, 20)),
        row(1, 2, (6, 0, 16, 20)),
        row(2, 2, (10, 0, 20, 20)),
        row(2, 3, (12, 0, 22, 20)),
        row(3, 2, (14, 0, 24, 20)),
    ]
    result = analyze(rows, overlap_ioa=0.25, duplicate_ioa=0.80, event_window=1, jump_height_ratio=2.0)
    assert result["crowded_frames"] == 2
    assert result["crowd_associated_ends"] >= 1
    assert result["crowd_associated_starts"] >= 1
    assert result["high_overlap_duplicate_pairs"] >= 1


def t_large_same_id_jump_is_diagnostic_only() -> None:
    rows = [row(0, 1, (0, 0, 10, 20)), row(1, 1, (30, 0, 40, 20))]
    result = analyze(rows, overlap_ioa=0.25, duplicate_ioa=0.80, event_window=1, jump_height_ratio=0.75)
    assert result["normalized_jump_events"] == 1
    assert result["diagnostic_events"] == [
        {"kind": "normalized_jump", "shot_id": 0, "tracklet_id": 1, "frame_idx": 1}
    ]
    assert "identity GT" in result["warning"]


def main() -> int:
    tests = [value for name, value in sorted(globals().items()) if name.startswith("t_") and callable(value)]
    for test in tests:
        test()
        print(f"[OK] {test.__name__}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
