"""Synthetic tests for source-fps propagation through R9 motion evidence."""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

import associate_global_motion as association
from court_kalman import filter_measurements
from tracklet_summary import summarize


def track_row(frame: int, x: int) -> dict:
    return {
        "shot_id": 0,
        "tracklet_id": 1,
        "frame_idx": frame,
        "x1": x,
        "y1": 0,
        "x2": x + 20,
        "y2": 40,
        "score": 0.9,
        "court_x": None,
        "court_y": None,
        "team": None,
    }


def t_summary_velocity_uses_source_fps() -> None:
    rows = [track_row(0, 0), track_row(50, 100)]
    at_25 = summarize([dict(row) for row in rows], frame_rate=25.0)
    at_50 = summarize([dict(row) for row in rows], frame_rate=50.0)
    assert at_25["vx_px"] == 50.0
    assert at_50["vx_px"] == 100.0
    assert at_50["frame_rate"] == 50.0


def t_kalman_filter_uses_source_fps() -> None:
    measurements = [(0, 0.0, 0.0), (50, 100.0, 0.0)]
    state_25, _ = filter_measurements(measurements, fps=25.0)
    state_50, _ = filter_measurements(measurements, fps=50.0)
    assert state_50[2] > state_25[2]


def t_association_velocity_gate_uses_source_fps() -> None:
    left = {
        "tracklet_key": "0:1",
        "shot_id": 0,
        "start_frame": 0,
        "end_frame": 0,
        "length": 5,
        "cx_first": 0.0,
        "cy_first": 0.0,
        "cx_last": 0.0,
        "cy_last": 0.0,
        "vx_px": 0.0,
        "vy_px": 0.0,
        "team_id": None,
        "appearance_emb": None,
    }
    right = dict(
        left,
        tracklet_key="0:2",
        tracklet_id=2,
        start_frame=25,
        end_frame=25,
        cx_first=400.0,
        cx_last=400.0,
    )
    original = association.ALLOW_SAME_SHOT, association.FRAME_RATE
    association.ALLOW_SAME_SHOT = True
    try:
        association.FRAME_RATE = 25.0
        assert association.edge_components(left, right)["allowed"] is True
        association.FRAME_RATE = 50.0
        evidence = association.edge_components(left, right)
        assert evidence["allowed"] is False
        assert evidence["hard_rejection"] == "velocity_exceed"
    finally:
        association.ALLOW_SAME_SHOT, association.FRAME_RATE = original


def t_time_limits_scale_to_source_fps() -> None:
    assert association.frames_for_seconds(6.0, 25.0) == 150
    assert association.frames_for_seconds(6.0, 50.0) == 300
    assert association.frames_for_seconds(1.0, 50.0) == 50


def main() -> int:
    tests = [value for name, value in sorted(globals().items()) if name.startswith("t_") and callable(value)]
    for test in tests:
        test()
        print(f"[OK] {test.__name__}", flush=True)
    print("all passed", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
