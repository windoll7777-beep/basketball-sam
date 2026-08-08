"""Anchor-flow court homography estimator.

把"自动选最佳锚帧 + 稠密光流双向递推 + 质量加权检测融合"固化为可单测的纯函数模块。

设计要点（见 `.trellis/tasks/08-08-court-anchor-flow/prd.md` 合同对齐）：

- **依赖反转**：KaliCalib 关键点检测不在此模块内。调用方预先把每帧检测成
  ``dict[court_idx -> (x_px, y_px)]`` 注入；本模块只做 numpy/cv2，无 torch/GPU 依赖，
  可在无 GPU 环境 ``pytest``。
- **确定性**：入口 ``cv2.setRNGSeed`` 固定 findHomography RANSAC 的随机源；无时间戳；
  按 frame_idx 稳定排序；相同输入双跑逐字节一致。
- **fail-closed**：shot 内无任何可用锚帧 → ``status="no_valid_anchor"``，逐帧 H 标
  None + ``h_source="unavailable"``，不编造 H。
- **provenance**：每帧带 ``h_source`` ∈ ``anchored|flowed|fused|unavailable``，与
  ``h-temporal-smoothing.md`` 的 ``sampled|interpolated|representative_fallback`` 同族，
  接入 court_project 时再合并枚举。

非本模块职责：KaliCalib 推理、视频编解码、画线渲染、接入 court_project pipeline。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Sequence

import cv2
import numpy as np

# 光流 / 单应默认参数（来自 /tmp/auto_anchor.py 在 test9/test6 上验证过的配置）。
_DEFAULT_LK = dict(
    winSize=(41, 41),
    maxLevel=6,
    criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 50, 0.005),
)
_DEFAULT_CORNER_SUBPIX = dict(blockSize=7)


@dataclass(frozen=True)
class AnchorFlowParams:
    """锚-流估计的可调参数（冻结，确定性审计快照）。"""

    template: np.ndarray  # (N, 2) court cm 坐标，对应检测 kp 索引
    ransac_thresh_px: float = 15.0
    min_inliers: int = 12
    min_points_fit: int = 8
    # 锚帧评分：score = inliers - inlier_err_scale * median_reproj_err
    inlier_err_scale: float = 0.5
    # 光流
    lk: dict = field(default_factory=lambda: dict(_DEFAULT_LK))
    n_features: int = 600
    feature_quality: float = 0.01
    min_feature_dist: int = 15
    min_flow_matches: int = 30
    flow_ransac_thresh: float = 2.0
    flow_min_homography_matches: int = 12
    # 融合：beta = base_beta / (1 + err_scale * err)；gap>gap_cap 时夹到 gap_cap_beta
    fuse_base_beta: float = 0.20
    fuse_err_scale: float = 0.3
    fuse_gap_cap_px: float = 200.0
    fuse_gap_cap_beta: float = 0.02
    # 一致性位移度量用的模板四角（cm）。
    corner_pts_cm: np.ndarray = field(
        default_factory=lambda: np.array(
            [[0, 0], [2800, 0], [2800, 1500], [0, 1500]], dtype=np.float32
        )
    )
    rng_seed: int = 0


@dataclass(frozen=True)
class FrameHomography:
    """单帧 H 估计结果 + provenance。"""

    frame_idx: int
    H: np.ndarray | None  # (3,3) template(cm) -> frame(px)；None 表示该帧无可用 H
    h_source: str  # anchored | flowed | fused | unavailable
    inliers: int  # 检测拟合内点数（anchored/fused 帧；flowed 为 0）
    reprojection_err_px: float  # 内点中位重投影误差（flowed 帧为 inf）
    fused_beta: float  # 融合强度（anchored/flowed 为 0.0）


@dataclass(frozen=True)
class AnchorFlowResult:
    """整 shot 的锚-流估计结果。"""

    status: str  # ok | no_valid_anchor
    anchor_frame: int | None
    frames: tuple[FrameHomography, ...]
    params_snapshot: dict  # 确定性审计用的参数快照

    @property
    def n_frames(self) -> int:
        return len(self.frames)


# ---------------------------------------------------------------------------
# 纯函数：单应拟合 + 质度量 + 一致性
# ---------------------------------------------------------------------------

DetectionMap = dict[int, tuple[float, float]]


def fit_homography_quality(
    detection: DetectionMap,
    template: np.ndarray,
    *,
    ransac_thresh_px: float = 15.0,
    min_inliers: int = 12,
    min_points_fit: int = 8,
) -> tuple[np.ndarray | None, int, float]:
    """对单帧检测拟合 H（template cm -> frame px），返回 (H, 内点数, 内点中位残差)。

    内点不足 min_inliers 或点数不足 min_points_fit → (None, inliers, inf)，不编造 H。
    检测 key 超出 template 索引范围的点会被静默忽略（fail-safe）。
    """
    n_tmpl = len(template)
    idx = sorted(k for k in detection if 0 <= k < n_tmpl)
    if len(idx) < min_points_fit:
        return None, 0, float("inf")
    src = np.array([template[i] for i in idx], dtype=np.float32)
    dst = np.array([detection[i] for i in idx], dtype=np.float32)
    H, mask = cv2.findHomography(src, dst, cv2.RANSAC, ransac_thresh_px, maxIters=3000)
    if H is None or mask is None:
        return None, 0, float("inf")
    inliers = int(mask.ravel().sum())
    if inliers < min_inliers:
        return None, inliers, float("inf")
    proj = cv2.perspectiveTransform(src.reshape(1, -1, 2), H)[0]
    errs = np.hypot(proj[:, 0] - dst[:, 0], proj[:, 1] - dst[:, 1])
    inlier_mask = mask.ravel().astype(bool)
    med = float(np.median(errs[inlier_mask])) if inlier_mask.any() else float("inf")
    return H, inliers, med


def corner_displacement(
    Ha: np.ndarray | None, Hb: np.ndarray | None, corner_pts_cm: np.ndarray
) -> float:
    """两 H 在模板四角的平均投影位移（px）。任一 None → inf。"""
    if Ha is None or Hb is None:
        return float("inf")
    pts = corner_pts_cm.reshape(1, -1, 2).astype(np.float32)
    a = cv2.perspectiveTransform(pts, Ha)[0]
    b = cv2.perspectiveTransform(pts, Hb)[0]
    return float(np.mean(np.hypot(a[:, 0] - b[:, 0], a[:, 1] - b[:, 1])))


def select_anchor(
    per_frame: Sequence[tuple[np.ndarray | None, int, float]],
    *,
    inlier_err_scale: float = 0.5,
) -> int | None:
    """选最佳锚帧：在检测拟合成功的帧里，score=inliers - scale*err 最大者。

    全部帧拟合失败 → None（fail-closed，由调用方判定 no_valid_anchor）。
    """
    best_idx: int | None = None
    best_score = -np.inf
    for i, (H, inliers, err) in enumerate(per_frame):
        if H is None:
            continue
        score = inliers - inlier_err_scale * err
        if score > best_score:
            best_score = score
            best_idx = i
    return best_idx


# ---------------------------------------------------------------------------
# 纯函数：光流单应 + 融合
# ---------------------------------------------------------------------------


def flow_homography(
    gray_prev: np.ndarray,
    gray_curr: np.ndarray,
    *,
    lk: dict,
    n_features: int,
    feature_quality: float,
    min_feature_dist: int,
    min_flow_matches: int,
    flow_ransac_thresh: float,
    flow_min_homography_matches: int,
) -> np.ndarray | None:
    """估两帧间的图像单应 W（prev 坐标 -> curr 坐标）。失败 → None。

    确定性：goodFeaturesToTrack 无随机；findHomography RANSAC 由入口 setRNGSeed 固定。
    """
    feat = cv2.goodFeaturesToTrack(
        gray_prev, n_features, feature_quality, min_feature_dist
    )
    if feat is None or len(feat) < min_flow_matches:
        return None
    p1, st, _ = cv2.calcOpticalFlowPyrLK(gray_prev, gray_curr, feat, None, **lk)
    good = st.ravel().astype(bool)
    a = feat[good].reshape(-1, 2)
    b = p1[good].reshape(-1, 2)
    if len(a) < flow_min_homography_matches:
        return None
    W, _ = cv2.findHomography(a, b, cv2.RANSAC, flow_ransac_thresh, maxIters=2000)
    return W


def fuse_detection(
    H_flow: np.ndarray | None,
    H_det: np.ndarray | None,
    det_err: float,
    gap_px: float,
    corner_pts_cm: np.ndarray,
    *,
    base_beta: float,
    err_scale: float,
    gap_cap_px: float,
    gap_cap_beta: float,
) -> tuple[np.ndarray | None, float, str]:
    """把光流 H 与检测 H 融合，返回 (H_fused, beta, h_source)。

    - H_det 为 None（该帧检测拟合失败）→ 返回 (H_flow, 0.0, "flowed")。
    - H_flow 为 None（光流也失败）→ 返回 (H_det, 0.0, "anchored")。
    - 二者都在：beta = base_beta/(1+err_scale*err)；gap>gap_cap 时夹到 gap_cap_beta。
      融合 H = (1-beta)*H_flow + beta*H_det，归一化。
    """
    if H_det is None:
        return H_flow, 0.0, "flowed"
    if H_flow is None:
        return H_det, 0.0, "anchored"
    beta = base_beta / (1.0 + err_scale * det_err)
    if gap_px > gap_cap_px:
        beta = min(beta, gap_cap_beta)
    if beta <= 0.0:
        return H_flow, 0.0, "flowed"
    H = (1.0 - beta) * H_flow + beta * H_det
    H = H / H[2, 2]
    return H, beta, "fused"


# ---------------------------------------------------------------------------
# 编排：自动选锚 + 双向光流递推 + 质量加权融合
# ---------------------------------------------------------------------------

DetectFn = Callable[[np.ndarray], DetectionMap]


def estimate_anchor_flow_homography(
    grays: Sequence[np.ndarray],
    detections: Sequence[DetectionMap],
    *,
    params: AnchorFlowParams,
) -> AnchorFlowResult:
    """整 shot 锚-流估计。

    Args:
        grays: 每帧灰度图（同尺寸，建议 960×540）。
        detections: 每帧检测 ``{court_idx: (x_px, y_px)}``，与 grays 等长、同坐标系。
            检测 key 超出 template 索引范围的点会被静默忽略（fail-safe，不抛异常）。
        params: AnchorFlowParams（含 template）。

    Returns:
        AnchorFlowResult（逐帧 H + provenance + status）。
    """
    if len(grays) != len(detections):
        raise ValueError(
            f"grays/detections length mismatch: {len(grays)} vs {len(detections)}"
        )
    n = len(grays)
    snapshot = _params_snapshot(params)

    # 固定 findHomography RANSAC 随机源 → 确定性。
    # OpenCV 无 getRNGSeed API，故采用"入口固定 seed"作为模块约定（记入 snapshot）；
    # 调用方若需自有随机源，应在调用前后自行管理 cv2.setRNGSeed。
    cv2.setRNGSeed(params.rng_seed)

    # 1) 每帧检测拟合 + 质度量。检测 key 超出 template 范围的点忽略。
    n_tmpl = len(params.template)
    per_frame: list[tuple[np.ndarray | None, int, float]] = []
    for det in detections:
        det_safe = {k: v for k, v in det.items() if 0 <= k < n_tmpl}
        per_frame.append(
            fit_homography_quality(
                det_safe,
                params.template,
                ransac_thresh_px=params.ransac_thresh_px,
                min_inliers=params.min_inliers,
                min_points_fit=params.min_points_fit,
            )
        )

    # 2) 选锚帧。
    anchor = select_anchor(
        per_frame, inlier_err_scale=params.inlier_err_scale
    )
    if anchor is None:
        return AnchorFlowResult(
            status="no_valid_anchor",
            anchor_frame=None,
            frames=tuple(
                FrameHomography(i, None, "unavailable", 0, float("inf"), 0.0)
                for i in range(n)
            ),
            params_snapshot=snapshot,
        )

    # 3) 双向光流递推 + 融合。
    Hs: list[np.ndarray | None] = [None] * n
    sources: list[str] = ["unavailable"] * n
    inliers_out = [0] * n
    errs_out = [float("inf")] * n
    betas_out = [0.0] * n

    Ha, inla, ea = per_frame[anchor]
    Hs[anchor] = Ha
    sources[anchor] = "anchored"
    inliers_out[anchor] = inla
    errs_out[anchor] = ea

    def flow_kwargs() -> dict:
        return dict(
            lk=params.lk,
            n_features=params.n_features,
            feature_quality=params.feature_quality,
            min_feature_dist=params.min_feature_dist,
            min_flow_matches=params.min_flow_matches,
            flow_ransac_thresh=params.flow_ransac_thresh,
            flow_min_homography_matches=params.flow_min_homography_matches,
        )

    def fuse_kwargs() -> dict:
        return dict(
            base_beta=params.fuse_base_beta,
            err_scale=params.fuse_err_scale,
            gap_cap_px=params.fuse_gap_cap_px,
            gap_cap_beta=params.fuse_gap_cap_beta,
        )

    # 前向 anchor+1 .. n-1
    for i in range(anchor + 1, n):
        W = flow_homography(grays[i - 1], grays[i], **flow_kwargs())
        H = Hs[i - 1]
        if W is not None and H is not None:
            H = W @ H
            H = H / H[2, 2]
        Hd, inl, e = per_frame[i]
        gap = corner_displacement(H, Hd, params.corner_pts_cm)
        H, beta, src = fuse_detection(
            H, Hd, e, gap, params.corner_pts_cm, **fuse_kwargs()
        )
        Hs[i] = H
        sources[i] = src
        inliers_out[i] = inl if Hd is not None else 0
        errs_out[i] = e if Hd is not None else float("inf")
        betas_out[i] = beta

    # 后向 anchor-1 .. 0（用逆单应）
    for i in range(anchor - 1, -1, -1):
        W = flow_homography(grays[i + 1], grays[i], **flow_kwargs())
        H = Hs[i + 1]
        if W is not None and H is not None:
            Wi = np.linalg.inv(W)
            H = Wi @ H
            H = H / H[2, 2]
        Hd, inl, e = per_frame[i]
        gap = corner_displacement(H, Hd, params.corner_pts_cm)
        H, beta, src = fuse_detection(
            H, Hd, e, gap, params.corner_pts_cm, **fuse_kwargs()
        )
        Hs[i] = H
        sources[i] = src
        inliers_out[i] = inl if Hd is not None else 0
        errs_out[i] = e if Hd is not None else float("inf")
        betas_out[i] = beta

    frames = tuple(
        FrameHomography(
            frame_idx=i,
            H=Hs[i],
            h_source=sources[i],
            inliers=inliers_out[i],
            reprojection_err_px=errs_out[i],
            fused_beta=betas_out[i],
        )
        for i in range(n)
    )
    return AnchorFlowResult(
        status="ok",
        anchor_frame=anchor,
        frames=frames,
        params_snapshot=snapshot,
    )


def _params_snapshot(params: AnchorFlowParams) -> dict:
    """确定性审计用的参数快照（template 不入快照，体积大且由调用方负责）。"""
    return {
        "ransac_thresh_px": params.ransac_thresh_px,
        "min_inliers": params.min_inliers,
        "inlier_err_scale": params.inlier_err_scale,
        "n_features": params.n_features,
        "fuse_base_beta": params.fuse_base_beta,
        "fuse_err_scale": params.fuse_err_scale,
        "fuse_gap_cap_px": params.fuse_gap_cap_px,
        "fuse_gap_cap_beta": params.fuse_gap_cap_beta,
        "rng_seed": params.rng_seed,
        "test10_opened": False,
        "advisory_only": True,
    }
