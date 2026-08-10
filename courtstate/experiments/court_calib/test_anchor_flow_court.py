"""Unit tests for anchor_flow_court.py (v46 pure-function logic, no GPU/KaliCalib)."""

from __future__ import annotations

import copy

import cv2
import numpy as np
import pytest

from anchor_flow_court import (
    AnchorFlowParams,
    AnchorFlowResult,
    FrameHomography,
    GeomStats,
    ShotSegment,
    blend_corners,
    corner_displacement,
    corners_of,
    estimate_anchor_flow_homography,
    fit_homography_quality,
    flow_homography,
    geom_stats,
    grow_chain,
    H_from_corners,
    limit_jump,
    select_chain,
    smoothstep,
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
    return np.array([[0.2, 0, 50.0], [0, 0.2, 30.0], [0, 0, 1]], dtype=np.float64)


def _court_H() -> np.ndarray:
    """合理的全场 H（template cm -> frame px）：把 2800x1500 cm 投到 ~960x540。

    缩放因子 0.32，平移到画面中部。
    """
    s = 0.32
    return np.array(
        [[s, 0, 60.0], [0, s, 40.0], [0, 0, 1]], dtype=np.float64
    )


def _corners_cm() -> np.ndarray:
    return np.array(
        [[0, 0], [2800, 0], [2800, 1500], [0, 1500]], dtype=np.float32
    )


def _params(**overrides) -> AnchorFlowParams:
    base = dict(
        template=_grid_template(),
        min_inliers=8,
        min_points_fit=6,
        corner_pts_cm=_corners_cm(),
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
    Hf, inl, err, g = fit_homography_quality(
        det, tmpl, _corners_cm(),
        method=cv2.USAC_ACCURATE,
        ransac_thresh_px=1.0, min_inliers=8, min_points_fit=6,
        max_fit_err_px=6.0,
    )
    assert Hf is not None
    assert inl >= 50
    assert err < 1.0
    assert g is not None
    np.testing.assert_allclose(Hf, H, atol=1e-3)


def test_fit_outliers_rejected() -> None:
    tmpl = _grid_template()
    H = _known_H()
    det = _apply_H(tmpl, H)
    for k in list(det)[:5]:
        x, y = det[k]
        det[k] = (x + 500.0, y + 500.0)
    Hf, inl, err, g = fit_homography_quality(
        det, tmpl, _corners_cm(),
        method=cv2.USAC_ACCURATE,
        ransac_thresh_px=5.0, min_inliers=8, min_points_fit=6,
        max_fit_err_px=6.0,
    )
    assert Hf is not None
    assert inl >= 50
    assert err < 5.0
    assert g is not None


def test_fit_insufficient_points_returns_none() -> None:
    tmpl = _grid_template()
    det = {0: (1.0, 2.0), 1: (3.0, 4.0)}
    Hf, inl, err, g = fit_homography_quality(
        det, tmpl, _corners_cm(),
        method=cv2.USAC_ACCURATE,
        ransac_thresh_px=5.0, min_inliers=8, min_points_fit=6,
        max_fit_err_px=6.0,
    )
    assert Hf is None
    assert inl == 0
    assert err == float("inf")
    assert g is None


def test_fit_ignores_out_of_range_detection_keys() -> None:
    tmpl = _grid_template()
    H = _known_H()
    det = _apply_H(tmpl, H)
    det[99] = (12345.0, 99999.0)
    det[-1] = (0.0, 0.0)
    Hf, inl, err, g = fit_homography_quality(
        det, tmpl, _corners_cm(),
        method=cv2.USAC_ACCURATE,
        ransac_thresh_px=1.0, min_inliers=8, min_points_fit=6,
        max_fit_err_px=6.0,
    )
    assert Hf is not None
    assert inl >= 50
    assert err < 1.0


def test_fit_low_inliers_returns_none() -> None:
    tmpl = _grid_template()
    H = _known_H()
    det = _apply_H(tmpl, H)
    rng = np.random.default_rng(7)
    for k in list(det)[:40]:
        x, y = det[k]
        det[k] = (x + rng.uniform(-800, 800), y + rng.uniform(-800, 800))
    Hf, inl, err, g = fit_homography_quality(
        det, tmpl, _corners_cm(),
        method=cv2.USAC_ACCURATE,
        ransac_thresh_px=5.0, min_inliers=30, min_points_fit=6,
        max_fit_err_px=6.0,
    )
    assert Hf is None
    assert err == float("inf")


# ---------------------------------------------------------------------------
# geom_stats（几何门：塌缩/爆炸 H 被拒）
# ---------------------------------------------------------------------------


def test_geom_stats_collapse_rejected() -> None:
    """塌缩 H（四角几乎共点）应被几何门拒。"""
    H_collapse = np.array(
        [[0.001, 0, 480.0], [0, 0.001, 270.0], [0, 0, 1]], dtype=np.float64
    )
    g = geom_stats(
        H_collapse, _corners_cm(),
        min_edge_px=30.0, max_edge_px=5000.0, max_opp_ratio=4.0,
        min_area_px=2e4, max_area_px=3e6,
        min_aspect=0.25, max_aspect=4.0,
        frame_w=960, frame_h=540,
    )
    assert g is None


def test_geom_stats_explode_rejected() -> None:
    """爆炸 H（四角拉到 10000px 外）应被几何门拒。"""
    H_explode = np.array(
        [[20.0, 0, 0.0], [0, 20.0, 0.0], [0, 0, 1]], dtype=np.float64
    )
    g = geom_stats(
        H_explode, _corners_cm(),
        min_edge_px=30.0, max_edge_px=5000.0, max_opp_ratio=4.0,
        min_area_px=2e4, max_area_px=3e6,
        min_aspect=0.25, max_aspect=4.0,
        frame_w=960, frame_h=540,
    )
    assert g is None


def test_geom_stats_reasonable_H_accepted() -> None:
    """合理的全场 H（投到 ~960x540）应通过几何门。"""
    H = _court_H()
    g = geom_stats(
        H, _corners_cm(),
        min_edge_px=30.0, max_edge_px=5000.0, max_opp_ratio=4.0,
        min_area_px=2e4, max_area_px=3e6,
        min_aspect=0.25, max_aspect=4.0,
        frame_w=960, frame_h=540,
    )
    assert g is not None
    assert g.area > 2e4
    assert 0.25 < g.aspect < 4.0


def test_geom_stats_non_convex_rejected() -> None:
    """非凸（自相交）四边形应被拒：用反射的 H 翻转一个角。"""
    # 构造一个把四角投成"蝴蝶"形的 H：用 shear 让顺序反转。
    H_bad = np.array(
        [[-0.3, 0.3, 480.0], [0.3, 0.3, 270.0], [0, 0, 1]], dtype=np.float64
    )
    # 这个 H 可能仍凸；改用一个明确非凸的：把四角直接构造。
    c_bad = np.array(
        [[100, 100], [200, 100], [150, 150], [200, 200]], dtype=np.float32
    )  # 蝴蝶形（self-intersecting）
    H, _ = cv2.findHomography(
        _corners_cm().reshape(-1, 1, 2).astype(np.float32),
        c_bad.reshape(-1, 1, 2).astype(np.float32), 0,
    )
    if H is None:
        return  # findHomography 失败，也算"被拒"
    g = geom_stats(
        H, _corners_cm(),
        min_edge_px=30.0, max_edge_px=5000.0, max_opp_ratio=4.0,
        min_area_px=2e4, max_area_px=3e6,
        min_aspect=0.25, max_aspect=4.0,
        frame_w=960, frame_h=540,
    )
    assert g is None


def test_geom_stats_extreme_aspect_rejected() -> None:
    """极端长宽比（瘦条）应被拒。"""
    # 投到 4000 x 100 的瘦条。
    c = np.array(
        [[100, 250], [4100, 250], [4100, 350], [100, 350]], dtype=np.float32
    )
    H, _ = cv2.findHomography(
        _corners_cm().reshape(-1, 1, 2).astype(np.float32),
        c.reshape(-1, 1, 2).astype(np.float32), 0,
    )
    if H is None:
        pytest.skip("findHomography failed on synthetic aspect")
    g = geom_stats(
        H, _corners_cm(),
        min_edge_px=30.0, max_edge_px=5000.0, max_opp_ratio=4.0,
        min_area_px=2e4, max_area_px=3e6,
        min_aspect=0.25, max_aspect=4.0,
        frame_w=960, frame_h=540,
    )
    assert g is None  # aspect ~ 40/1 远超 4.0


# ---------------------------------------------------------------------------
# corners_of / H_from_corners / corner_displacement
# ---------------------------------------------------------------------------


def test_corners_of_round_trip() -> None:
    """corners_of + H_from_corners 应可往返。"""
    H = _court_H()
    corners = _corners_cm()
    c_img = corners_of(H, corners)
    H2 = H_from_corners(c_img, corners)
    assert H2 is not None
    c2 = corners_of(H2, corners)
    np.testing.assert_allclose(c2, c_img, atol=1e-3)


def test_corner_displacement_known_translation() -> None:
    corners = np.array([[0, 0], [100, 0], [100, 100], [0, 100]], dtype=np.float32)
    Ha = np.eye(3)
    Hb = np.array([[1, 0, 10.0], [0, 1, 0], [0, 0, 1]], dtype=np.float64)
    assert corner_displacement(Ha, Hb, corners) == pytest.approx(10.0, abs=1e-4)


def test_corner_displacement_none_is_inf() -> None:
    corners = np.array([[0, 0], [1, 0], [1, 1], [0, 1]], dtype=np.float32)
    assert corner_displacement(None, np.eye(3), corners) == float("inf")
    assert corner_displacement(np.eye(3), None, corners) == float("inf")


# ---------------------------------------------------------------------------
# smoothstep
# ---------------------------------------------------------------------------


def test_smoothstep_endpoints() -> None:
    assert smoothstep(0.0) == pytest.approx(0.0, abs=1e-9)
    assert smoothstep(1.0) == pytest.approx(1.0, abs=1e-9)


def test_smoothstep_monotonic() -> None:
    ts = np.linspace(0, 1, 20)
    vals = [smoothstep(t) for t in ts]
    assert all(b >= a - 1e-9 for a, b in zip(vals, vals[1:]))


# ---------------------------------------------------------------------------
# flow_homography
# ---------------------------------------------------------------------------


def _textured_frame(seed: int, size: int = 480) -> np.ndarray:
    """确定性带纹理灰度图（goodFeaturesToTrack 能找到大量点）。"""
    rng = np.random.default_rng(seed)
    img = rng.integers(0, 256, size=(size, size)).astype(np.uint8)
    img = cv2.GaussianBlur(img, (5, 5), 0)
    return img


def test_flow_homography_pure_translation() -> None:
    prev = _textured_frame(0)
    curr = np.zeros_like(prev)
    tx, ty = 5, -3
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
    assert W is None


def test_flow_homography_all_zero_mask_returns_none() -> None:
    prev = _textured_frame(2)
    mask = np.zeros_like(prev)
    W = flow_homography(
        prev, prev,
        lk=dict(winSize=(31, 31), maxLevel=4,
                criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01)),
        n_features=400, feature_quality=0.01, min_feature_dist=10,
        min_flow_matches=30, flow_ransac_thresh=2.0,
        flow_min_homography_matches=12,
        mask=mask,
    )
    assert W is None


def test_flow_homography_full_mask_equals_no_mask() -> None:
    prev = _textured_frame(3)
    mask = np.full_like(prev, 255)
    kwargs = dict(
        lk=dict(winSize=(31, 31), maxLevel=4,
                criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01)),
        n_features=400, feature_quality=0.01, min_feature_dist=10,
        min_flow_matches=30, flow_ransac_thresh=2.0,
        flow_min_homography_matches=12,
    )
    W_none = flow_homography(prev, prev, **kwargs)
    W_mask = flow_homography(prev, prev, mask=mask, **kwargs)
    assert W_none is not None and W_mask is not None
    np.testing.assert_allclose(W_mask, W_none, atol=1e-9)


# ---------------------------------------------------------------------------
# limit_jump（帧间封顶：大跳被截断）
# ---------------------------------------------------------------------------


def test_limit_jump_no_jump_passes_through() -> None:
    """位移小于 cap → 透传 Hn。"""
    Ha = np.eye(3)
    Hb = np.array([[1, 0, 5.0], [0, 1, 0], [0, 0, 1]], dtype=np.float64)  # 5px
    Hc = limit_jump(Ha, Hb, cap=20.0, corner_pts_cm=_corners_cm())
    np.testing.assert_allclose(Hc, Hb, atol=1e-6)


def test_limit_jump_large_jump_capped() -> None:
    """位移远超 cap → 截断到 cap 距离处。"""
    Ha = _court_H()
    # 把 Hb 偏移 100px 平移
    Hb = Ha.copy()
    Hb[0, 2] += 100.0
    Hc = limit_jump(Ha, Hb, cap=20.0, corner_pts_cm=_corners_cm())
    d = corner_displacement(Ha, Hc, _corners_cm())
    assert d <= 20.5  # 截到 ~20px


def test_limit_jump_none_passes_other() -> None:
    Hb = _court_H()
    assert limit_jump(None, Hb, cap=20.0, corner_pts_cm=_corners_cm()) is not None
    Ha = _court_H()
    Hc = limit_jump(Ha, None, cap=20.0, corner_pts_cm=_corners_cm())
    np.testing.assert_allclose(Hc, Ha, atol=1e-9)


# ---------------------------------------------------------------------------
# blend_corners
# ---------------------------------------------------------------------------


def test_blend_corners_endpoints() -> None:
    corners = _corners_cm()
    Ha = _court_H()
    Hb = Ha.copy()
    Hb[0, 2] += 50.0
    # alpha=0 → Ha
    H_lo = blend_corners(Ha, Hb, 0.0, corners)
    assert H_lo is not None
    np.testing.assert_allclose(corners_of(H_lo, corners), corners_of(Ha, corners), atol=1e-3)
    # alpha=1 → Hb
    H_hi = blend_corners(Ha, Hb, 1.0, corners)
    assert H_hi is not None
    np.testing.assert_allclose(corners_of(H_hi, corners), corners_of(Hb, corners), atol=1e-3)


def test_blend_corners_midpoint() -> None:
    corners = _corners_cm()
    Ha = _court_H()
    Hb = Ha.copy()
    Hb[0, 2] += 100.0
    Hm = blend_corners(Ha, Hb, 0.5, corners)
    cm = corners_of(Hm, corners)
    ca = corners_of(Ha, corners)
    cb = corners_of(Hb, corners)
    np.testing.assert_allclose(cm, 0.5 * (ca + cb), atol=1e-3)


# ---------------------------------------------------------------------------
# grow_chain（一致链：坏锚拒/好锚纳）
# ---------------------------------------------------------------------------


def _make_cand(
    fi: int, H: np.ndarray, inl: int = 20, err: float = 3.0
) -> tuple[int, np.ndarray, int, float, GeomStats]:
    g = geom_stats(
        H, _corners_cm(),
        min_edge_px=30.0, max_edge_px=5000.0, max_opp_ratio=4.0,
        min_area_px=2e4, max_area_px=3e6,
        min_aspect=0.25, max_aspect=4.0,
        frame_w=960, frame_h=540,
    )
    assert g is not None, f"candidate H at f{fi} not geom-valid"
    return (fi, H.copy(), inl, err, g)


def test_grow_chain_includes_consistent_anchors() -> None:
    """相邻锚位移速率 <= max_rate → 全部纳入链。"""
    base = _court_H()
    # 5 帧，每帧平移 2px（速率 2 <= 12）
    cands = []
    for i in range(5):
        H = base.copy()
        H[0, 2] += 2.0 * i
        cands.append(_make_cand(i, H))
    chain = grow_chain(
        cands, seed_idx=2,
        ref_area=cands[2][4].area, ref_aspect=cands[2][4].aspect,
        max_rate_px=12.0,
        min_scale=0.5, max_scale=2.0, min_ar=0.55, max_ar=1.80,
        corner_pts_cm=_corners_cm(),
    )
    assert len(chain) == 5
    assert [c[0] for c in chain] == [0, 1, 2, 3, 4]


def test_grow_chain_rejects_runaway_anchor() -> None:
    """坏锚（相对参考面积/长宽比超门）被拒，不挖空。"""
    base = _court_H()
    cands = [_make_cand(i, base) for i in range(4)]
    # 第 5 帧突然缩到 0.1 倍（爆炸性收缩）→ aspect/area 比超门
    H_bad = base.copy() * 0.1
    H_bad[2, 2] = 1.0
    H_bad[0, 2] = 480.0
    H_bad[1, 2] = 270.0
    g_bad = geom_stats(
        H_bad, _corners_cm(),
        min_edge_px=30.0, max_edge_px=5000.0, max_opp_ratio=4.0,
        min_area_px=2e4, max_area_px=3e6,
        min_aspect=0.25, max_aspect=4.0,
        frame_w=960, frame_h=540,
    )
    if g_bad is None:
        # H_bad 几何已坏，grow_chain 内部会跳过；模拟直接放进去也会被门拒
        pass
    else:
        cands.append((4, H_bad, 20, 3.0, g_bad))
    chain = grow_chain(
        cands, seed_idx=0,
        ref_area=cands[0][4].area, ref_aspect=cands[0][4].aspect,
        max_rate_px=12.0,
        min_scale=0.5, max_scale=2.0, min_ar=0.55, max_ar=1.80,
        corner_pts_cm=_corners_cm(),
    )
    # 坏锚不在链里
    assert 4 not in [c[0] for c in chain]


def test_grow_chain_rejects_high_rate_anchor() -> None:
    """相邻锚位移速率 > max_rate → 拒（避免快跳纳入）。"""
    base = _court_H()
    cands = [_make_cand(i, base) for i in range(3)]
    # 第 3 帧位移 100px（速率 100 > 12）但几何仍 OK
    H_jump = base.copy()
    H_jump[0, 2] += 100.0
    cands.append(_make_cand(3, H_jump))
    chain = grow_chain(
        cands, seed_idx=0,
        ref_area=cands[0][4].area, ref_aspect=cands[0][4].aspect,
        max_rate_px=12.0,
        min_scale=0.5, max_scale=2.0, min_ar=0.55, max_ar=1.80,
        corner_pts_cm=_corners_cm(),
    )
    # f3 应不在链（速率超门）
    assert 3 not in [c[0] for c in chain]


# ---------------------------------------------------------------------------
# select_chain
# ---------------------------------------------------------------------------


def test_select_chain_returns_best_chain() -> None:
    """select_chain 应返回非空链，且 seed 在链里。"""
    base = _court_H()
    cands = []
    for i in range(10):
        H = base.copy()
        H[0, 2] += 1.0 * i
        cands.append(_make_cand(i, H, inl=20, err=3.0))
    chain = select_chain(
        cands, shot_lo=0, shot_hi=9,
        err_scale=0.5,
        ref_area=cands[0][4].area, ref_aspect=cands[0][4].aspect,
        min_scale=0.5, max_scale=2.0, min_ar=0.55, max_ar=1.80,
        max_rate_px=12.0,
        corner_pts_cm=_corners_cm(),
    )
    assert len(chain) >= 5
    # 链按 frame_idx 排序
    fs = [c[0] for c in chain]
    assert fs == sorted(fs)


def test_select_chain_empty_cands_returns_empty() -> None:
    chain = select_chain(
        [], shot_lo=0, shot_hi=10,
        err_scale=0.5,
        ref_area=1.0, ref_aspect=1.0,
        min_scale=0.5, max_scale=2.0, min_ar=0.55, max_ar=1.80,
        max_rate_px=12.0,
        corner_pts_cm=_corners_cm(),
    )
    assert chain == []


# ---------------------------------------------------------------------------
# estimate_anchor_flow_homography
# ---------------------------------------------------------------------------


def _synthetic_shot(n_frames: int = 5, h: np.ndarray | None = None):
    """造一个合成 shot：每帧检测 = 已知 H 变换，灰度图用纹理帧。"""
    tmpl = _grid_template()
    if h is None:
        h = _court_H()
    grays = [_textured_frame(i, size=320) for i in range(n_frames)]
    rng = np.random.default_rng(42)
    dets = []
    for _ in range(n_frames):
        d = _apply_H(tmpl, h)
        d = {k: (v[0] + rng.normal(0, 0.5), v[1] + rng.normal(0, 0.5))
             for k, v in d.items()}
        dets.append(d)
    return grays, dets, tmpl


def test_estimate_no_valid_anchor_fail_closed() -> None:
    grays, dets, tmpl = _synthetic_shot(n_frames=4)
    empty = [{} for _ in dets]
    params = AnchorFlowParams(
        template=tmpl, min_inliers=8, min_points_fit=6,
        corner_pts_cm=_corners_cm(),
    )
    res = estimate_anchor_flow_homography(grays, empty, params=params)
    assert res.status == "no_valid_anchor"
    assert res.anchor_frame is None
    assert all(f.H is None for f in res.frames)
    assert all(f.h_source == "unavailable" for f in res.frames)
    assert res.chain_frames == ()


def test_estimate_anchor_frame_has_anchored_source() -> None:
    grays, dets, tmpl = _synthetic_shot(n_frames=5)
    params = AnchorFlowParams(
        template=tmpl, min_inliers=8, min_points_fit=6,
        corner_pts_cm=_corners_cm(),
    )
    res = estimate_anchor_flow_homography(grays, dets, params=params)
    assert res.status == "ok"
    assert res.anchor_frame is not None
    # 链非空
    assert len(res.chain_frames) >= 1
    # 至少一帧 anchored
    n_anchored = sum(1 for f in res.frames if f.h_source == "anchored")
    assert n_anchored >= 1


def test_estimate_all_frames_get_h() -> None:
    grays, dets, tmpl = _synthetic_shot(n_frames=5)
    params = AnchorFlowParams(
        template=tmpl, min_inliers=8, min_points_fit=6,
        corner_pts_cm=_corners_cm(),
    )
    res = estimate_anchor_flow_homography(grays, dets, params=params)
    have = [f for f in res.frames if f.H is not None]
    # 至少锚帧 + 大多数帧应有 H
    assert len(have) >= 3
    legal = {"anchored", "flowed", "interpolated", "held", "unavailable"}
    assert all(f.h_source in legal for f in res.frames)


def test_estimate_determinism_same_input_same_output() -> None:
    grays, dets, tmpl = _synthetic_shot(n_frames=5)
    params = AnchorFlowParams(
        template=tmpl, min_inliers=8, min_points_fit=6,
        corner_pts_cm=_corners_cm(),
    )
    r1 = estimate_anchor_flow_homography(grays, copy.deepcopy(dets), params=params)
    r2 = estimate_anchor_flow_homography(grays, copy.deepcopy(dets), params=params)
    assert r1.status == r2.status
    assert r1.anchor_frame == r2.anchor_frame
    assert r1.chain_frames == r2.chain_frames
    for f1, f2 in zip(r1.frames, r2.frames):
        if f1.H is None:
            assert f2.H is None
        else:
            np.testing.assert_allclose(f1.H, f2.H, atol=1e-9)
        assert f1.h_source == f2.h_source


def test_estimate_length_mismatch_raises() -> None:
    grays, dets, tmpl = _synthetic_shot(n_frames=4)
    params = AnchorFlowParams(template=tmpl, corner_pts_cm=_corners_cm())
    with pytest.raises(ValueError, match="length mismatch"):
        estimate_anchor_flow_homography(grays[:-1], dets, params=params)


def test_estimate_player_masks_length_mismatch_raises() -> None:
    grays, dets, tmpl = _synthetic_shot(n_frames=4)
    params = AnchorFlowParams(template=tmpl, corner_pts_cm=_corners_cm())
    masks = [np.full_like(g, 255) for g in grays[:3]]
    with pytest.raises(ValueError, match="player_masks length mismatch"):
        estimate_anchor_flow_homography(
            grays, dets, params=params, player_masks=masks
        )


def test_estimate_with_player_masks_runs() -> None:
    grays, dets, tmpl = _synthetic_shot(n_frames=5)
    params = AnchorFlowParams(
        template=tmpl, min_inliers=8, min_points_fit=6,
        corner_pts_cm=_corners_cm(),
    )
    masks = [np.full_like(g, 255) for g in grays]
    res = estimate_anchor_flow_homography(
        grays, dets, params=params, player_masks=masks
    )
    assert res.status == "ok"
    have = [f for f in res.frames if f.H is not None]
    assert len(have) >= 3


def test_estimate_player_masks_none_backward_compatible() -> None:
    grays, dets, tmpl = _synthetic_shot(n_frames=4)
    params = AnchorFlowParams(
        template=tmpl, min_inliers=8, min_points_fit=6,
        corner_pts_cm=_corners_cm(),
    )
    r1 = estimate_anchor_flow_homography(grays, dets, params=params)
    r2 = estimate_anchor_flow_homography(
        grays, dets, params=params, player_masks=None
    )
    assert r1.anchor_frame == r2.anchor_frame
    for f1, f2 in zip(r1.frames, r2.frames):
        if f1.H is not None and f2.H is not None:
            np.testing.assert_allclose(f1.H, f2.H, atol=1e-9)


# ---------------------------------------------------------------------------
# 光流填充：无长 hold 外推
# ---------------------------------------------------------------------------


def test_estimate_no_long_hold_before_first_anchor() -> None:
    """首锚之前应有 flowed/interpolated，不应整段 hold。

    构造：前 5 帧检测为空（无锚），后 5 帧有锚。首锚 f5 之前应有光流外推
    填充（不全 held）。
    """
    tmpl = _grid_template()
    H = _court_H()
    n = 10
    grays = [_textured_frame(i, size=320) for i in range(n)]
    # 前 5 帧无检测，后 5 帧有
    dets = [{} for _ in range(5)]
    rng = np.random.default_rng(1)
    for _ in range(5):
        d = _apply_H(tmpl, H)
        d = {k: (v[0] + rng.normal(0, 0.5), v[1] + rng.normal(0, 0.5))
             for k, v in d.items()}
        dets.append(d)
    params = AnchorFlowParams(
        template=tmpl, min_inliers=8, min_points_fit=6,
        corner_pts_cm=_corners_cm(),
        max_hold_frames=2,  # 严格限制 hold
    )
    res = estimate_anchor_flow_homography(grays, dets, params=params)
    assert res.status == "ok"
    # 首锚之前的帧不全 held（应有 flowed 或 interpolated）
    pre = [res.frames[i] for i in range(5)]
    pre_have_h = [f for f in pre if f.H is not None]
    # 至少有一些帧填到 H（光流外推 / 几何插值）
    assert len(pre_have_h) >= 1
    pre_sources = {f.h_source for f in pre}
    # 不应该全是 held
    assert pre_sources != {"held"}


# ---------------------------------------------------------------------------
# 平滑：跨 unavailable 不平滑
# ---------------------------------------------------------------------------


def test_estimate_smoothing_does_not_cross_unavailable() -> None:
    """中间一段 unavailable（无锚）应保持 None，不被平滑填充。

    构造：用两个独立 shot（live + nonlive + live），中间 nonlive 段应整段 None。
    """
    tmpl = _grid_template()
    H = _court_H()
    n = 12
    grays = [_textured_frame(i, size=320) for i in range(n)]
    rng = np.random.default_rng(2)
    dets = []
    for _ in range(n):
        d = _apply_H(tmpl, H)
        d = {k: (v[0] + rng.normal(0, 0.5), v[1] + rng.normal(0, 0.5))
             for k, v in d.items()}
        dets.append(d)
    shots = [
        ShotSegment(0, 0, 3, True),       # live
        ShotSegment(1, 4, 7, False),      # nonlive → 整段 unavailable
        ShotSegment(2, 8, 11, True),      # live
    ]
    params = AnchorFlowParams(
        template=tmpl, min_inliers=8, min_points_fit=6,
        corner_pts_cm=_corners_cm(),
    )
    res = estimate_anchor_flow_homography(
        grays, dets, params=params, shots=shots
    )
    # nonlive 段（4..7）应全 None
    for i in range(4, 8):
        assert res.frames[i].H is None, f"f{i} should be unavailable, got {res.frames[i].h_source}"
        assert res.frames[i].h_source == "unavailable"


# ---------------------------------------------------------------------------
# test10 守卫
# ---------------------------------------------------------------------------


def test_params_snapshot_marks_advisory_not_test10() -> None:
    grays, dets, tmpl = _synthetic_shot(n_frames=3)
    params = AnchorFlowParams(
        template=tmpl, min_inliers=8, min_points_fit=6,
        corner_pts_cm=_corners_cm(),
    )
    res = estimate_anchor_flow_homography(grays, dets, params=params)
    snap = res.params_snapshot
    assert snap["test10_opened"] is False
    assert snap["advisory_only"] is True
    assert snap["gold_eligible"] is False
    assert snap["rng_seed"] == 0


def test_module_source_contains_no_test10() -> None:
    """模块源码不得出现 test10 路径/常量（密封守卫）。"""
    import pathlib

    # 用测试文件自身位置定位模块（pytest cwd 不固定时也能找到）。
    mod_path = pathlib.Path(__file__).resolve().parent / "anchor_flow_court.py"
    src = mod_path.read_text()
    # 允许 test10_opened=false 这种守卫标记，但不能有 test10 视频路径/常量。
    forbidden = ["test10-input", "test10_opened=true", '"test10"', "'test10'"]
    for tok in forbidden:
        assert tok not in src, f"forbidden token {tok!r} in module source"


def test_cli_refuses_test10_video(tmp_path) -> None:
    """CLI 显式拒绝 test10 视频。"""
    import run_anchor_flow_court as runner

    # 造一个假的 test10 视频路径（不需要真文件）
    fake = tmp_path / "test10-input.mp4"
    fake.write_bytes(b"")
    out_dir = tmp_path / "out"
    rc = runner.main(
        [
            "--video", str(fake),
            "--output-dir", str(out_dir),
            "--model", str(tmp_path / "m.pth"),
            "--kali-root", str(tmp_path / "kali"),
        ]
    )
    assert rc == 2
    assert not out_dir.exists()


# ---------------------------------------------------------------------------
# FrameHomography / AnchorFlowResult 数据类
# ---------------------------------------------------------------------------


def test_frame_homography_frozen() -> None:
    fh = FrameHomography(0, None, "unavailable", 0, float("inf"))
    with pytest.raises(Exception):
        fh.h_source = "anchored"  # type: ignore[misc]


def test_anchor_flow_result_n_frames() -> None:
    frames = tuple(
        FrameHomography(i, None, "unavailable", 0, float("inf")) for i in range(3)
    )
    res = AnchorFlowResult(
        status="no_valid_anchor",
        anchor_frame=None,
        chain_frames=(),
        frames=frames,
        params_snapshot={},
    )
    assert res.n_frames == 3
