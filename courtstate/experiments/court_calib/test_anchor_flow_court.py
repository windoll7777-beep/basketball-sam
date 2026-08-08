"""Unit tests for anchor_flow_court.py (pure-function logic, no GPU/KaliCalib)."""

from __future__ import annotations

import copy

import cv2
import numpy as np
import pytest

from anchor_flow_court import (
    AnchorFlowParams,
    corner_displacement,
    estimate_anchor_flow_homography,
    fit_homography_quality,
    flow_homography,
    fuse_detection,
    select_anchor,
)


# ---------------------------------------------------------------------------
# 合成数据辅助
# ---------------------------------------------------------------------------

def _grid_template(nx: int = 10, ny: int = 6, step: float = 280.0) -> np.ndarray:
    """(nx*ny, 2) 网格点，模拟 FIBA template cm 坐标。"""
    pts = []
    for i in range(nx):
        for j in range(ny):
            pts.append([i * step, j * step])
    return np.array(pts, dtype=np.float32)


def _apply_H(template: np.ndarray, H: np.ndarray) -> dict[int, tuple[float, float]]:
    """template cm 经 H 变换到 px，返回 {idx: (x, y)}。"""
    src = template.reshape(1, -1, 2).astype(np.float32)
    dst = cv2.perspectiveTransform(src, H)[0]
    return {i: (float(dst[i, 0]), float(dst[i, 1])) for i in range(len(template))}


def _known_H() -> np.ndarray:
    """已知 cm->px 单应：缩放 0.2 + 平移 (50, 30)。"""
    H = np.array([[0.2, 0, 50.0], [0, 0.2, 30.0], [0, 0, 1]], dtype=np.float64)
    return H


def _params(**overrides) -> AnchorFlowParams:
    base = dict(
        template=_grid_template(),
        min_inliers=8,
        min_points_fit=6,
    )
    base.update(overrides)
    return AnchorFlowParams(**base)


# ---------------------------------------------------------------------------
# fit_homography_quality
# ---------------------------------------------------------------------------


def test_fit_exact_recovery_no_noise() -> None:
    tmpl = _grid_template()
    H = _known_H()
    det = _apply_H(tmpl, H)
    Hf, inl, err = fit_homography_quality(
        det, tmpl, ransac_thresh_px=1.0, min_inliers=8, min_points_fit=6
    )
    assert Hf is not None
    assert inl >= 50  # 全部 60 点应进内点
    assert err < 1.0
    # H 数值应接近已知 H。
    np.testing.assert_allclose(Hf, H, atol=1e-3)


def test_fit_outliers_rejected() -> None:
    tmpl = _grid_template()
    H = _known_H()
    det = _apply_H(tmpl, H)
    # 把 5 个点甩飞（模拟 KaliCalib 误检）。
    for k in list(det)[:5]:
        x, y = det[k]
        det[k] = (x + 500.0, y + 500.0)
    Hf, inl, err = fit_homography_quality(
        det, tmpl, ransac_thresh_px=5.0, min_inliers=8, min_points_fit=6
    )
    assert Hf is not None
    assert inl >= 50  # 5 离群被排除，55 内点
    assert err < 5.0


def test_fit_insufficient_points_returns_none() -> None:
    tmpl = _grid_template()
    det = {0: (1.0, 2.0), 1: (3.0, 4.0)}  # 仅 2 点 < min_points_fit=6
    Hf, inl, err = fit_homography_quality(
        det, tmpl, ransac_thresh_px=5.0, min_inliers=8, min_points_fit=6
    )
    assert Hf is None
    assert inl == 0
    assert err == float("inf")


def test_fit_ignores_out_of_range_detection_keys() -> None:
    """检测 key 超出 template 索引范围应被静默忽略，不抛异常（fail-safe）。"""
    tmpl = _grid_template()  # 60 点，索引 0..59
    H = _known_H()
    det = _apply_H(tmpl, H)
    det[99] = (12345.0, 99999.0)  # 越界 key，应忽略
    det[-1] = (0.0, 0.0)          # 负索引，应忽略
    Hf, inl, err = fit_homography_quality(
        det, tmpl, ransac_thresh_px=1.0, min_inliers=8, min_points_fit=6
    )
    assert Hf is not None
    assert inl >= 50
    assert err < 1.0


def test_fit_low_inliers_returns_none() -> None:
    tmpl = _grid_template()
    H = _known_H()
    det = _apply_H(tmpl, H)
    # 随机方向甩飞 40 点（破坏一致性，避免形成伪共识），只剩 20 个真内点；
    # min_inliers=30 → 拒绝。
    rng = np.random.default_rng(7)
    for k in list(det)[:40]:
        x, y = det[k]
        det[k] = (x + rng.uniform(-800, 800), y + rng.uniform(-800, 800))
    Hf, inl, err = fit_homography_quality(
        det, tmpl, ransac_thresh_px=5.0, min_inliers=30, min_points_fit=6
    )
    assert Hf is None
    assert err == float("inf")


# ---------------------------------------------------------------------------
# corner_displacement
# ---------------------------------------------------------------------------


def test_corner_displacement_known_translation() -> None:
    corners = np.array([[0, 0], [100, 0], [100, 100], [0, 100]], dtype=np.float32)
    Ha = np.eye(3)
    Hb = np.array([[1, 0, 10.0], [0, 1, 0], [0, 0, 1]], dtype=np.float64)
    # 四角都右移 10px → 平均位移 10。
    assert corner_displacement(Ha, Hb, corners) == pytest.approx(10.0, abs=1e-4)


def test_corner_displacement_none_is_inf() -> None:
    corners = np.array([[0, 0], [1, 0], [1, 1], [0, 1]], dtype=np.float32)
    assert corner_displacement(None, np.eye(3), corners) == float("inf")
    assert corner_displacement(np.eye(3), None, corners) == float("inf")


# ---------------------------------------------------------------------------
# select_anchor
# ---------------------------------------------------------------------------


def test_select_anchor_picks_highest_score() -> None:
    H = np.eye(3)
    per_frame = [
        (H, 20, 8.0),   # score = 20 - 0.5*8 = 16
        (H, 30, 5.0),   # score = 30 - 0.5*5 = 27.5  <- 最高
        (H, 25, 6.0),   # score = 25 - 0.5*6 = 22
    ]
    assert select_anchor(per_frame, inlier_err_scale=0.5) == 1


def test_select_anchor_all_failed_returns_none() -> None:
    per_frame = [(None, 0, float("inf")), (None, 0, float("inf"))]
    assert select_anchor(per_frame, inlier_err_scale=0.5) is None


# ---------------------------------------------------------------------------
# flow_homography
# ---------------------------------------------------------------------------


def _textured_frame(seed: int, size: int = 480) -> np.ndarray:
    """确定性带纹理灰度图（goodFeaturesToTrack 能找到大量点）。"""
    rng = np.random.default_rng(seed)
    img = rng.integers(0, 256, size=(size, size)).astype(np.uint8)
    # 模糊一下让 LK 稳定。
    img = cv2.GaussianBlur(img, (5, 5), 0)
    return img


def test_flow_homography_pure_translation() -> None:
    prev = _textured_frame(0)
    curr = np.zeros_like(prev)
    tx, ty = 5, -3
    # curr[x,y] = prev[x-tx, y-ty]
    H, W = prev.shape
    curr[max(0, ty): H + min(0, ty), max(0, tx): W + min(0, tx)] = \
        prev[max(0, -ty): H + min(0, -ty), max(0, -tx): W + min(0, -tx)]
    W = flow_homography(
        prev, curr,
        lk=dict(winSize=(31, 31), maxLevel=4,
                criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01)),
        n_features=400, feature_quality=0.01, min_feature_dist=10,
        min_flow_matches=30, flow_ransac_thresh=2.0,
        flow_min_homography_matches=12,
    )
    assert W is not None
    # 平移矩阵 W ≈ [[1,0,tx],[0,1,ty],[0,0,1]]
    assert abs(W[0, 2] - tx) < 1.5
    assert abs(W[1, 2] - ty) < 1.5
    assert abs(W[0, 0] - 1.0) < 0.1 and abs(W[1, 1] - 1.0) < 0.1


def test_flow_homography_identical_frames_identity() -> None:
    prev = _textured_frame(1)
    W = flow_homography(
        prev, prev,
        lk=dict(winSize=(31, 31), maxLevel=4,
                criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01)),
        n_features=400, feature_quality=0.01, min_feature_dist=10,
        min_flow_matches=30, flow_ransac_thresh=2.0,
        flow_min_homography_matches=12,
    )
    assert W is not None
    np.testing.assert_allclose(W, np.eye(3), atol=1e-4)


def test_flow_homography_blank_returns_none() -> None:
    blank = np.zeros((200, 200), dtype=np.uint8)
    W = flow_homography(
        blank, blank,
        lk=dict(winSize=(31, 31), maxLevel=4,
                criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01)),
        n_features=400, feature_quality=0.01, min_feature_dist=10,
        min_flow_matches=30, flow_ransac_thresh=2.0,
        flow_min_homography_matches=12,
    )
    assert W is None  # 无特征点


# ---------------------------------------------------------------------------
# fuse_detection
# ---------------------------------------------------------------------------

_CORNERS = np.array([[0, 0], [100, 0], [100, 100], [0, 100]], dtype=np.float32)


def test_fuse_det_none_returns_flow() -> None:
    Hf = np.eye(3)
    H, beta, src = fuse_detection(Hf, None, float("inf"), 0.0, _CORNERS,
                                  base_beta=0.2, err_scale=0.3,
                                  gap_cap_px=200.0, gap_cap_beta=0.02)
    assert src == "flowed"
    assert beta == 0.0
    np.testing.assert_array_equal(H, Hf)


def test_fuse_flow_none_returns_anchored() -> None:
    Hd = np.eye(3)
    H, beta, src = fuse_detection(None, Hd, 5.0, 0.0, _CORNERS,
                                  base_beta=0.2, err_scale=0.3,
                                  gap_cap_px=200.0, gap_cap_beta=0.02)
    assert src == "anchored"
    assert beta == 0.0
    np.testing.assert_array_equal(H, Hd)


def test_fuse_beta_formula_normal() -> None:
    Hf = np.eye(3)
    Hd = np.eye(3)
    H, beta, src = fuse_detection(Hf, Hd, det_err=5.0, gap_px=10.0,
                                  corner_pts_cm=_CORNERS,
                                  base_beta=0.2, err_scale=0.3,
                                  gap_cap_px=200.0, gap_cap_beta=0.02)
    assert src == "fused"
    expected = 0.2 / (1.0 + 0.3 * 5.0)
    assert beta == pytest.approx(expected, rel=1e-6)


def test_fuse_gap_cap_clamps_beta() -> None:
    Hf = np.eye(3)
    # 把 H 偏移一点制造 gap（>cap=10）。
    Hd = np.array([[1, 0, 50.0], [0, 1, 0], [0, 0, 1]], dtype=np.float64)
    H, beta, src = fuse_detection(Hf, Hd, det_err=3.0, gap_px=500.0,
                                  corner_pts_cm=_CORNERS,
                                  base_beta=0.2, err_scale=0.3,
                                  gap_cap_px=200.0, gap_cap_beta=0.02)
    assert src == "fused"
    assert beta <= 0.02 + 1e-9


# ---------------------------------------------------------------------------
# estimate_anchor_flow_homography
# ---------------------------------------------------------------------------


def _synthetic_shot(n_frames: int = 5):
    """造一个合成 shot：每帧检测 = 已知 H(idx) 变换，灰度图用纹理帧。"""
    tmpl = _grid_template()
    H = _known_H()
    grays = [_textured_frame(i, size=320) for i in range(n_frames)]
    # 每帧检测用同一 H（静态场地近似），加微抖。
    rng = np.random.default_rng(42)
    dets = []
    for _ in range(n_frames):
        d = _apply_H(tmpl, H)
        d = {k: (v[0] + rng.normal(0, 0.5), v[1] + rng.normal(0, 0.5))
             for k, v in d.items()}
        dets.append(d)
    return grays, dets, tmpl


def test_estimate_no_valid_anchor_fail_closed() -> None:
    grays, dets, tmpl = _synthetic_shot(n_frames=4)
    # 把所有检测清空 → 全帧拟合失败。
    empty = [{} for _ in dets]
    params = AnchorFlowParams(template=tmpl, min_inliers=8, min_points_fit=6)
    res = estimate_anchor_flow_homography(grays, empty, params=params)
    assert res.status == "no_valid_anchor"
    assert res.anchor_frame is None
    assert all(f.H is None for f in res.frames)
    assert all(f.h_source == "unavailable" for f in res.frames)


def test_estimate_anchor_frame_has_anchored_source() -> None:
    grays, dets, tmpl = _synthetic_shot(n_frames=5)
    params = AnchorFlowParams(template=tmpl, min_inliers=8, min_points_fit=6)
    res = estimate_anchor_flow_homography(grays, dets, params=params)
    assert res.status == "ok"
    assert res.anchor_frame is not None
    a = res.frames[res.anchor_frame]
    assert a.h_source == "anchored"
    assert a.H is not None
    assert a.inliers >= 8


def test_estimate_all_frames_get_h() -> None:
    grays, dets, tmpl = _synthetic_shot(n_frames=5)
    params = AnchorFlowParams(template=tmpl, min_inliers=8, min_points_fit=6)
    res = estimate_anchor_flow_homography(grays, dets, params=params)
    # 至少锚帧 + 大多数帧应有 H（光流合成帧能追）。
    have = [f for f in res.frames if f.H is not None]
    assert len(have) >= 3
    # 源标签合法。
    legal = {"anchored", "flowed", "fused", "unavailable"}
    assert all(f.h_source in legal for f in res.frames)


def test_estimate_determinism_same_input_same_output() -> None:
    grays, dets, tmpl = _synthetic_shot(n_frames=5)
    params = AnchorFlowParams(template=tmpl, min_inliers=8, min_points_fit=6)
    r1 = estimate_anchor_flow_homography(grays, copy.deepcopy(dets), params=params)
    r2 = estimate_anchor_flow_homography(grays, copy.deepcopy(dets), params=params)
    assert r1.anchor_frame == r2.anchor_frame
    for f1, f2 in zip(r1.frames, r2.frames):
        if f1.H is None:
            assert f2.H is None
        else:
            np.testing.assert_allclose(f1.H, f2.H, atol=1e-9)
        assert f1.h_source == f2.h_source


def test_estimate_length_mismatch_raises() -> None:
    grays, dets, tmpl = _synthetic_shot(n_frames=4)
    params = AnchorFlowParams(template=tmpl)
    with pytest.raises(ValueError, match="length mismatch"):
        estimate_anchor_flow_homography(grays[:-1], dets, params=params)


def test_params_snapshot_marks_advisory_not_test10() -> None:
    grays, dets, tmpl = _synthetic_shot(n_frames=3)
    params = AnchorFlowParams(template=tmpl, min_inliers=8, min_points_fit=6)
    res = estimate_anchor_flow_homography(grays, dets, params=params)
    snap = res.params_snapshot
    assert snap["test10_opened"] is False
    assert snap["advisory_only"] is True
    assert snap["rng_seed"] == 0
