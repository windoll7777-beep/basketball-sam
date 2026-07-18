"""Phase D.2 — 关联 synthetic tests（prd acceptance）。

覆盖：同 shot 互斥、时间顺序、速度越界、遮挡恢复、ambiguous。
"""
from __future__ import annotations

import sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).parent))
import associate_global_motion as assoc
from associate_global_motion import assign_global_ids, edge_cost
from court_kalman import CHI2_GATE_2D_99, filter_measurements, innovation_statistics
from court_project_tracklets import project_foot_to_court, project_foot_to_court_status

def t_pixel_to_court_projection() -> None:
    H = np.array([[2.0, 0.0, 100.0], [0.0, 2.0, 50.0], [0.0, 0.0, 1.0]])
    row = {"x1": 280.0, "x2": 320.0, "y2": 450.0}
    court_x, court_y = project_foot_to_court(H, row)
    assert (court_x, court_y) == (100.0, 200.0), (court_x, court_y)

def t_court_region_margin() -> None:
    H = np.eye(3)
    inside = {"x1": 0.0, "x2": 200.0, "y2": 100.0}
    outside = {"x1": 3000.0, "x2": 3100.0, "y2": 100.0}
    margin = {"x1": 2780.0, "x2": 3020.0, "y2": 100.0}
    assert project_foot_to_court_status(H, inside, 100)[2] == "inside"
    assert project_foot_to_court_status(H, outside, 100)[2] == "outside"
    assert project_foot_to_court_status(H, margin, 100)[2] == "inside"


def t_same_shot_no_edge() -> None:
    a = {"shot_id": 1, "end_frame": 100, "cx_last": 100, "cy_last": 100, "vx_px": 0, "vy_px": 0}
    b = {"shot_id": 1, "start_frame": 101, "cx_first": 105, "cy_first": 100}
    cost, reasons = edge_cost(a, b)
    assert cost is None and "same_shot" in reasons, f"same_shot not rejected: {cost} {reasons}"

def t_same_shot_fragment_with_court() -> None:
    old_same, old_court = assoc.ALLOW_SAME_SHOT, assoc.USE_COURT
    assoc.ALLOW_SAME_SHOT = assoc.USE_COURT = True
    try:
        a = {"shot_id": 1, "end_frame": 100, "cx_last": 100, "cy_last": 100, "vx_px": 0, "vy_px": 0,
             "court_x_last": 1000, "court_y_last": 700, "court_vx": 100, "court_vy": 0}
        b = {"shot_id": 1, "start_frame": 110, "cx_first": 800, "cy_first": 300,
             "court_x_first": 1040, "court_y_first": 700}
        cost, reasons = edge_cost(a, b)
        assert cost is not None and cost < 0.2, f"same-shot court fragment rejected: {cost} {reasons}"
    finally:
        assoc.ALLOW_SAME_SHOT, assoc.USE_COURT = old_same, old_court

def t_within_shot_only_resets_at_cut() -> None:
    old_same = assoc.ALLOW_SAME_SHOT
    old_within = assoc.WITHIN_SHOT_ONLY
    assoc.ALLOW_SAME_SHOT = True
    assoc.WITHIN_SHOT_ONLY = True
    try:
        a = {"shot_id": 0, "end_frame": 465}
        b = {"shot_id": 2, "start_frame": 548}
        components = assoc.edge_components(a, b)
        assert components["allowed"] is False, components
        assert components["hard_rejection"] == "cross_shot_reset", components
    finally:
        assoc.ALLOW_SAME_SHOT = old_same
        assoc.WITHIN_SHOT_ONLY = old_within

def t_short_track_team_mismatch_long_gap_recovers() -> None:
    old_same, old_court = assoc.ALLOW_SAME_SHOT, assoc.USE_COURT
    assoc.ALLOW_SAME_SHOT = assoc.USE_COURT = True
    try:
        a = {"shot_id": 1, "end_frame": 248, "length": 174, "team_id": "B", "team_confidence": 1.0,
             "cx_last": 427.5, "cy_last": 341.5, "vx_px": -31.7, "vy_px": 12.2,
             "court_x_last": 2146.4, "court_y_last": 961.1, "court_vx": -56.1, "court_vy": -3.0}
        b = {"shot_id": 1, "start_frame": 316, "length": 3, "team_id": "A", "team_confidence": 1.0,
             "cx_first": 509.0, "cy_first": 324.5, "court_x_first": 2447.9, "court_y_first": 955.2}
        cost, reasons = edge_cost(a, b)
        assert cost is not None and cost < 0.75, f"short-track recovery failed: {cost} {reasons}"
        assert reasons[0].startswith("court_endpoint_err="), reasons
    finally:
        assoc.ALLOW_SAME_SHOT, assoc.USE_COURT = old_same, old_court


def t_time_order() -> None:
    a = {"shot_id": 1, "end_frame": 200, "cx_last": 0, "cy_last": 0, "vx_px": 0, "vy_px": 0}
    b = {"shot_id": 2, "start_frame": 150, "cx_first": 0, "cy_first": 0}
    cost, reasons = edge_cost(a, b)
    assert cost is None and "time_order" in reasons, f"time_order not rejected: {cost} {reasons}"


def t_velocity_exceed() -> None:
    # gap=4 帧（0.16s），位移 1000px → 6250 px/s，超 VEL_MAX
    a = {"shot_id": 1, "end_frame": 100, "cx_last": 0, "cy_last": 0, "vx_px": 0, "vy_px": 0}
    b = {"shot_id": 2, "start_frame": 104, "cx_first": 1000, "cy_first": 0}
    cost, reasons = edge_cost(a, b)
    assert cost is None and "velocity_exceed" in reasons, f"velocity not rejected: {cost} {reasons}"


def t_gap_too_large() -> None:
    a = {"shot_id": 1, "end_frame": 100, "cx_last": 0, "cy_last": 0, "vx_px": 0, "vy_px": 0}
    b = {"shot_id": 2, "start_frame": 1000, "cx_first": 0, "cy_first": 0}
    cost, reasons = edge_cost(a, b)
    assert cost is None and "gap_too_large" in reasons, f"gap not rejected: {cost} {reasons}"


def t_occlusion_recovery_ok() -> None:
    # 遮挡恢复：gap=10 帧，小位移，速度正常 → 应连
    a = {"shot_id": 1, "end_frame": 100, "cx_last": 100, "cy_last": 100, "vx_px": 5, "vy_px": 0}
    b = {"shot_id": 1 + 1, "start_frame": 110, "cx_first": 102, "cy_first": 100}
    cost, reasons = edge_cost(a, b)
    assert cost is not None, f"valid edge rejected: {reasons}"
    assert cost < 0.5, f"cost too high for valid edge: {cost}"


def t_ambiguous_high_cost() -> None:
    # 高 cost 但不违反 hard constraint（大外推误差）→ 连但 cost 高
    a = {"shot_id": 1, "end_frame": 100, "cx_last": 0, "cy_last": 0, "vx_px": 0, "vy_px": 0}
    b = {"shot_id": 2, "start_frame": 110, "cx_first": 150, "cy_first": 150}
    cost, reasons = edge_cost(a, b)
    assert cost is not None and cost > 0.5, f"expected high cost: {cost}"

def t_ambiguous_edges_do_not_merge() -> None:
    summaries = [
        {"tracklet_key": "1:1", "start_frame": 0, "end_frame": 1, "length": 2},
        {"tracklet_key": "1:2", "start_frame": 3, "end_frame": 4, "length": 2},
        {"tracklet_key": "1:3", "start_frame": 6, "end_frame": 7, "length": 2},
    ]
    gids, qa = assign_global_ids(summaries, [(0, 1, 0.10, []), (0, 2, 0.15, [])])
    assert len(set(gids.values())) == 3, gids
    assert any(q["tracklet_key"] == "1:1" and q["status"] == "uncertain" for q in qa), qa

def t_reciprocal_confident_edge_merges() -> None:
    summaries = [
        {"tracklet_key": "1:1", "start_frame": 0, "end_frame": 1, "length": 2},
        {"tracklet_key": "1:2", "start_frame": 3, "end_frame": 4, "length": 2},
    ]
    gids, _ = assign_global_ids(summaries, [(0, 1, 0.10, [])])
    assert gids[0] == gids[1], gids

def t_short_gap_same_shot_bypasses_margin() -> None:
    summaries = [
        {"tracklet_key": "5:19", "shot_id": 5, "start_frame": 1748, "end_frame": 1796},
        {"tracklet_key": "5:25", "shot_id": 5, "start_frame": 1799, "end_frame": 1964},
        {"tracklet_key": "5:21", "shot_id": 5, "start_frame": 1820, "end_frame": 1850},
    ]
    gids, _ = assign_global_ids(summaries, [(0, 1, 0.193, []), (0, 2, 0.312, [])])
    assert gids[0] == gids[1], gids
    assert gids[0] != gids[2], gids

def t_court_velocity_exceed() -> None:
    old = assoc.USE_COURT
    assoc.USE_COURT = True
    try:
        a = {"shot_id": 1, "end_frame": 100, "cx_last": 0, "cy_last": 0, "vx_px": 0, "vy_px": 0,
             "court_x_last": 0, "court_y_last": 0, "court_vx": 0, "court_vy": 0}
        b = {"shot_id": 2, "start_frame": 125, "cx_first": 0, "cy_first": 0,
             "court_x_first": 2000, "court_y_first": 0}
        cost, reasons = edge_cost(a, b)
        assert cost is None and "court_velocity_exceed" in reasons, f"court speed not rejected: {cost} {reasons}"
    finally:
        assoc.USE_COURT = old

def t_court_motion_ignores_camera_jump() -> None:
    old = assoc.USE_COURT
    assoc.USE_COURT = True
    try:
        a = {"shot_id": 1, "end_frame": 100, "cx_last": 50, "cy_last": 50, "vx_px": 0, "vy_px": 0,
             "court_x_last": 1000, "court_y_last": 700, "court_vx": 100, "court_vy": 0}
        b = {"shot_id": 2, "start_frame": 125, "cx_first": 1000, "cy_first": 500,
             "court_x_first": 1100, "court_y_first": 700}
        cost, reasons = edge_cost(a, b)
        assert cost is not None and cost < 0.2, f"court motion rejected camera jump: {cost} {reasons}"
        assert reasons[0].startswith("court_extrap_err="), reasons
    finally:
        assoc.USE_COURT = old


def t_court_kalman_filter_is_deterministic_and_covariance_grows() -> None:
    measurements = [(frame, frame * 4.0, 500.0) for frame in range(20)]
    state1, covariance1 = filter_measurements(measurements)
    state2, covariance2 = filter_measurements(measurements)
    assert np.allclose(state1, state2)
    assert np.allclose(covariance1, covariance2)
    eigenvalues = np.linalg.eigvalsh(np.asarray(covariance1))
    assert np.all(eigenvalues >= -1e-8), eigenvalues
    short = innovation_statistics(state1, covariance1, state1[0], state1[1], 0.2)
    long = innovation_statistics(state1, covariance1, state1[0], state1[1], 1.0)
    assert long["innovation_covariance"][0][0] > short["innovation_covariance"][0][0]


def t_court_kalman_accepts_consistent_candidate() -> None:
    old_court, old_kalman = assoc.USE_COURT, assoc.USE_COURT_KALMAN
    assoc.USE_COURT = assoc.USE_COURT_KALMAN = True
    try:
        measurements = [(frame, frame * 4.0, 500.0) for frame in range(20)]
        state, covariance = filter_measurements(measurements)
        a = {
            "shot_id": 1, "end_frame": 19,
            "court_x_last": 76.0, "court_y_last": 500.0,
            "court_vx": 100.0, "court_vy": 0.0,
            "court_kf_state": state, "court_kf_covariance": covariance,
        }
        b = {
            "shot_id": 2, "start_frame": 24,
            "court_x_first": 96.0, "court_y_first": 500.0,
        }
        components = assoc.edge_components(a, b)
        assert components["allowed"], components
        assert components["evidence_mode"] == "court_kalman", components
        assert components["total_cost"] < 0.2, components
    finally:
        assoc.USE_COURT, assoc.USE_COURT_KALMAN = old_court, old_kalman


def t_court_kalman_rejects_statistical_outlier() -> None:
    old_court, old_kalman = assoc.USE_COURT, assoc.USE_COURT_KALMAN
    assoc.USE_COURT = assoc.USE_COURT_KALMAN = True
    try:
        measurements = [(frame, 0.0, 500.0) for frame in range(20)]
        state, covariance = filter_measurements(measurements)
        a = {
            "shot_id": 1, "end_frame": 19,
            "court_x_last": 0.0, "court_y_last": 500.0,
            "court_vx": 0.0, "court_vy": 0.0,
            "court_kf_state": state, "court_kf_covariance": covariance,
        }
        b = {
            "shot_id": 2, "start_frame": 44,
            "court_x_first": 1100.0, "court_y_first": 500.0,
        }
        components = assoc.edge_components(a, b)
        assert not components["allowed"], components
        assert components["hard_rejection"] == "court_kalman_gate", components
        assert components["mahalanobis_sq"] > CHI2_GATE_2D_99, components
    finally:
        assoc.USE_COURT, assoc.USE_COURT_KALMAN = old_court, old_kalman


def t_court_kalman_missing_state_falls_back_exactly() -> None:
    old_court, old_kalman = assoc.USE_COURT, assoc.USE_COURT_KALMAN
    assoc.USE_COURT = True
    try:
        a = {
            "shot_id": 1, "end_frame": 100,
            "court_x_last": 1000.0, "court_y_last": 700.0,
            "court_vx": 100.0, "court_vy": 0.0,
        }
        b = {
            "shot_id": 2, "start_frame": 110,
            "court_x_first": 1040.0, "court_y_first": 700.0,
        }
        assoc.USE_COURT_KALMAN = False
        baseline = assoc.edge_components(a, b)
        assoc.USE_COURT_KALMAN = True
        fallback = assoc.edge_components(a, b)
        assert fallback == baseline, (baseline, fallback)
    finally:
        assoc.USE_COURT, assoc.USE_COURT_KALMAN = old_court, old_kalman


def main() -> int:
    tests = [v for k, v in sorted(globals().items()) if k.startswith("t_") and callable(v)]
    for t in tests:
        try:
            t()
            print(f"[OK] {t.__name__}", flush=True)
        except AssertionError as e:
            print(f"[FAIL] {t.__name__}: {e}", flush=True)
            return 1
    print("all passed", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
