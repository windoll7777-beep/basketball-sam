"""Anchor-flow court homography estimator (v46 固化).

把 v46 实验脚本（用户验收为最佳）的算法固化为可单测纯函数模块：

1. 每帧 USAC_ACCURATE 拟合 H（template cm -> frame px），记录 inl/err
2. **几何健全性门**（修 test5 收缩）：
   - 四角边长 30-5000px，对边比 <4
   - 面积 2e4-3e6，凸四边形，中心在画面附近
   - 长宽比 0.25-4.0
   - 相对 shot 早期参考：面积 [0.5,2.0]x，长宽比 [0.55,1.80]x
3. **一致锚链生长**：从质量最高 seed 向两端长，相邻锚每帧四角位移速率 <=12px
   且几何在范围内才纳入（拒坏锚，不挖空）
4. **无长 hold**（修全场快扫）：
   - 首锚之前 / 末锚之后 → 光流从锚点双向外推跟随镜头
   - 锚间 → 光流递推 + 两端锚四角 smoothstep 几何约束混合
   - 只在光流确实失效时才短 hold（<=max_hold_frames 帧）
5. **帧间封顶** 20px（防残余尖刺）
6. **连续段中值平滑**（窗口 ±7，不跨 unavailable）
7. nonlive 段由调用方在 shot 粒度过滤（is_live=False 的 shot 整段 unavailable）

设计要点（见 ``.trellis/tasks/08-08-court-anchor-flow/prd.md`` 合同对齐）：

- **依赖反转**：KaliCalib 关键点检测不在此模块内。调用方预先把每帧检测成
  ``dict[court_idx -> (x_px, y_px)]`` 注入；本模块只做 numpy/cv2，无 torch/GPU 依赖，
  可在无 GPU 环境 ``pytest``。
- **确定性**：入口 ``cv2.setRNGSeed`` 固定 findHomography RANSAC 的随机源；无时间戳；
  按 frame_idx 稳定排序；相同输入双跑逐字节一致。
- **fail-closed**：shot 内无任何可用锚帧 → ``status="no_valid_anchor"``，逐帧 H 标
  None + ``h_source="unavailable"``，不编造 H。
- **provenance**：每帧带 ``h_source`` ∈ ``anchored|flowed|interpolated|held|unavailable``，
  与 ``h-temporal-smoothing.md`` 的 ``sampled|interpolated|representative_fallback`` 同族，
  接入 court_project 时再合并枚举。

非本模块职责：KaliCalib 推理、视频编解码、画线渲染、接入 court_project pipeline。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Sequence

import cv2
import numpy as np

# 光流 / 单应默认参数（来自 /tmp/v46.py 在 test3-11 上验证过的配置）。
_DEFAULT_LK = dict(
    winSize=(41, 41),
    maxLevel=6,
    criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 50, 0.005),
)

# FIBA 全场四角（cm），用于一致性位移度量与几何门。与 kali_court.COURT_*_CM 对齐。
_DEFAULT_CORNERS_CM = np.array(
    [[0, 0], [2800, 0], [2800, 1500], [0, 1500]], dtype=np.float32
)


@dataclass(frozen=True)
class AnchorFlowParams:
    """锚-流估计的可调参数（冻结，确定性审计快照）。"""

    template: np.ndarray  # (N, 2) court cm 坐标，对应检测 kp 索引
    # ---- 检测拟合 ----
    fit_method: int = cv2.USAC_ACCURATE
    fit_ransac_thresh_px: float = 5.0
    min_inliers: int = 8
    min_points_fit: int = 8
    max_fit_err_px: float = 6.0  # 内点中位残差上限；超过的好帧也不当候选锚
    inlier_err_scale: float = 0.5  # score = inliers - scale * err
    # ---- 几何门（健全性 + 一致性）----
    geom_min_edge_px: float = 30.0
    geom_max_edge_px: float = 5000.0
    geom_max_opp_ratio: float = 4.0
    geom_min_area_px: float = 2e4
    geom_max_area_px: float = 3e6
    geom_min_aspect: float = 0.25
    geom_max_aspect: float = 4.0
    # 画面中心范围（用于"中心在画面附近"门）；默认 960x540。
    frame_w: int = 960
    frame_h: int = 540
    # shot 早期参考比例门（修 test5 收缩）
    ref_area_min_scale: float = 0.50
    ref_area_max_scale: float = 2.0
    ref_aspect_min_scale: float = 0.55
    ref_aspect_max_scale: float = 1.80
    # ---- 一致锚链 ----
    chain_max_rate_px: float = 12.0  # 相邻锚每帧四角位移速率上限
    chain_min_len: int = 3  # 链最短长度；不足回退到全部候选
    # 锚间/首尾光流填充
    flow_end_pull_geom_lo: float = 0.15  # 两端：信光流 0.85，信几何 0.15
    flow_end_pull_geom_hi: float = 0.50  # 中段：信光流 0.50，信几何 0.50
    # ---- 帧间封顶 + 平滑 ----
    frame_cap_px: float = 20.0
    smooth_win: int = 7
    max_hold_frames: int = 8  # 仅光流确实失效时才短 hold
    # ---- 光流 ----
    lk: dict = field(default_factory=lambda: dict(_DEFAULT_LK))
    n_features: int = 700
    feature_quality: float = 0.01
    min_feature_dist: int = 12
    min_flow_matches: int = 30
    flow_ransac_thresh: float = 3.0
    flow_min_homography_matches: int = 12
    flow_ransac_method: int = cv2.RANSAC
    flow_ransac_max_iters: int = 2000
    # ---- 几何度量用的模板四角（cm）----
    corner_pts_cm: np.ndarray = field(
        default_factory=lambda: np.array(_DEFAULT_CORNERS_CM, dtype=np.float32)
    )
    rng_seed: int = 0


@dataclass(frozen=True)
class FrameHomography:
    """单帧 H 估计结果 + provenance。"""

    frame_idx: int
    H: np.ndarray | None  # (3,3) template(cm) -> frame(px)；None 表示该帧无可用 H
    h_source: str  # anchored | flowed | interpolated | held | unavailable
    inliers: int  # 检测拟合内点数（anchored 帧；其余为 0）
    reprojection_err_px: float  # 内点中位重投影误差（无检测帧为 inf）


@dataclass(frozen=True)
class AnchorFlowResult:
    """整 shot 的锚-流估计结果。"""

    status: str  # ok | no_valid_anchor
    anchor_frame: int | None  # 主 seed 锚帧（链中质量最高者），无锚为 None
    chain_frames: tuple[int, ...]  # 锚链成员（排序后）；无锚为空
    frames: tuple[FrameHomography, ...]
    params_snapshot: dict  # 确定性审计用的参数快照

    @property
    def n_frames(self) -> int:
        return len(self.frames)


# ---------------------------------------------------------------------------
# 纯函数：几何
# ---------------------------------------------------------------------------

DetectionMap = dict[int, tuple[float, float]]


def corners_of(H: np.ndarray, corner_pts_cm: np.ndarray) -> np.ndarray:
    """H 把模板四角投到画面，返回 (4,2) px 坐标。"""
    pts = corner_pts_cm.reshape(1, -1, 2).astype(np.float32)
    return cv2.perspectiveTransform(pts, H)[0]


def H_from_corners(
    c_img: np.ndarray, corner_pts_cm: np.ndarray
) -> np.ndarray | None:
    """画面四角 → H（corner_pts_cm -> c_img）。失败 None。"""
    src = corner_pts_cm.reshape(-1, 1, 2).astype(np.float32)
    dst = np.asarray(c_img, dtype=np.float32).reshape(-1, 1, 2)
    H, _ = cv2.findHomography(src, dst, 0)
    return H


def corner_displacement(
    Ha: np.ndarray | None, Hb: np.ndarray | None, corner_pts_cm: np.ndarray
) -> float:
    """两 H 在模板四角的平均投影位移（px）。任一 None → inf。"""
    if Ha is None or Hb is None:
        return float("inf")
    a = corners_of(Ha, corner_pts_cm)
    b = corners_of(Hb, corner_pts_cm)
    return float(np.mean(np.hypot(a[:, 0] - b[:, 0], a[:, 1] - b[:, 1])))


@dataclass(frozen=True)
class GeomStats:
    """几何统计量（用于几何门）。"""

    area: float
    w: float
    h: float
    aspect: float


def geom_stats(
    H: np.ndarray | None,
    corner_pts_cm: np.ndarray,
    *,
    min_edge_px: float,
    max_edge_px: float,
    max_opp_ratio: float,
    min_area_px: float,
    max_area_px: float,
    min_aspect: float,
    max_aspect: float,
    frame_w: int,
    frame_h: int,
) -> GeomStats | None:
    """几何健全性门。返回 GeomStats 或 None（被拒）。

    判据（来自 /tmp/v46.py）：
    - 四角边长在 [min_edge, max_edge]，对边比 < max_opp_ratio
    - 面积在 [min_area, max_area]，凸四边形（同号叉积）
    - 中心在画面附近（不超出 [0, 2W] x [-H, 2H]）
    - 长宽比在 [min_aspect, max_aspect]
    """
    if H is None or not np.all(np.isfinite(H)):
        return None
    c = corners_of(H, corner_pts_cm)
    if not np.all(np.isfinite(c)):
        return None
    e01 = float(np.linalg.norm(c[1] - c[0]))
    e12 = float(np.linalg.norm(c[2] - c[1]))
    e23 = float(np.linalg.norm(c[3] - c[2]))
    e30 = float(np.linalg.norm(c[0] - c[3]))
    if (
        min(e01, e12, e23, e30) < min_edge_px
        or max(e01, e12, e23, e30) > max_edge_px
    ):
        return None
    if max(e01, e23) / max(1e-6, min(e01, e23)) > max_opp_ratio:
        return None
    if max(e12, e30) / max(1e-6, min(e12, e30)) > max_opp_ratio:
        return None
    x, y = c[:, 0], c[:, 1]
    area = 0.5 * abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1)))
    if area < min_area_px or area > max_area_px:
        return None

    def cross(o: np.ndarray, a: np.ndarray, b: np.ndarray) -> float:
        return float(
            (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])
        )

    cr = [cross(c[i], c[(i + 1) % 4], c[(i + 2) % 4]) for i in range(4)]
    if not (all(v > 0 for v in cr) or all(v < 0 for v in cr)):
        return None  # 非凸
    cen = c.mean(0)
    if cen[0] < -frame_w or cen[0] > 2 * frame_w or cen[1] < -frame_h or cen[1] > 2 * frame_h:
        return None
    w = 0.5 * (e01 + e23)
    h = 0.5 * (e12 + e30)
    if h < 1e-6:
        return None
    aspect = w / h
    if aspect < min_aspect or aspect > max_aspect:
        return None
    return GeomStats(area=area, w=w, h=h, aspect=aspect)


def smoothstep(t: float) -> float:
    """Hermite 平滑：t∈[0,1] → t*t*(3-2t)。"""
    t = float(np.clip(t, 0.0, 1.0))
    return t * t * (3 - 2 * t)


# ---------------------------------------------------------------------------
# 纯函数：检测拟合 + 质度量
# ---------------------------------------------------------------------------


def fit_homography_quality(
    detection: DetectionMap,
    template: np.ndarray,
    corner_pts_cm: np.ndarray,
    *,
    method: int = cv2.USAC_ACCURATE,
    ransac_thresh_px: float = 5.0,
    min_inliers: int = 8,
    min_points_fit: int = 8,
    max_fit_err_px: float = 6.0,
    geom_kwargs: dict | None = None,
) -> tuple[np.ndarray | None, int, float, GeomStats | None]:
    """对单帧检测拟合 H（template cm -> frame px）。

    返回 ``(H, 内点数, 内点中位残差, GeomStats|None)``。

    - 点数不足 / 拟合失败 / 内点不足 / 残差过大 / 几何门不过 → H=None（fail-closed）
    - 检测 key 超出 template 索引范围的点会被静默忽略（fail-safe）

    ``geom_kwargs`` 控制 ``geom_stats`` 的门限；None 用模块默认。
    """
    n_tmpl = len(template)
    idx = sorted(k for k in detection if 0 <= k < n_tmpl)
    if len(idx) < min_points_fit:
        return None, 0, float("inf"), None
    src = np.array([template[i] for i in idx], dtype=np.float32)
    dst = np.array([detection[i] for i in idx], dtype=np.float32)
    H, mask = cv2.findHomography(src, dst, method, ransac_thresh_px)
    if H is None or mask is None:
        return None, 0, float("inf"), None
    inliers = int(mask.ravel().sum())
    if inliers < min_inliers:
        return None, inliers, float("inf"), None
    proj = cv2.perspectiveTransform(src.reshape(1, -1, 2), H)[0]
    errs = np.hypot(proj[:, 0] - dst[:, 0], proj[:, 1] - dst[:, 1])
    inlier_mask = mask.ravel().astype(bool)
    med = float(np.median(errs[inlier_mask])) if inlier_mask.any() else float("inf")
    if med > max_fit_err_px:
        return None, inliers, med, None
    gkw = _default_geom_kwargs() if geom_kwargs is None else dict(geom_kwargs)
    g = geom_stats(H, corner_pts_cm, **gkw)
    if g is None:
        return None, inliers, med, None
    return H, inliers, med, g


def _default_geom_kwargs() -> dict:
    """geom_stats 的默认关键字（与 AnchorFlowParams 默认一致）。"""
    return dict(
        min_edge_px=30.0,
        max_edge_px=5000.0,
        max_opp_ratio=4.0,
        min_area_px=2e4,
        max_area_px=3e6,
        min_aspect=0.25,
        max_aspect=4.0,
        frame_w=960,
        frame_h=540,
    )


# ---------------------------------------------------------------------------
# 纯函数：光流单应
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
    ransac_method: int = cv2.RANSAC,
    ransac_max_iters: int = 2000,
    mask: np.ndarray | None = None,
) -> np.ndarray | None:
    """估两帧间的图像单应 W（prev 坐标 -> curr 坐标）。失败 → None。

    mask（可选）：与 gray_prev 同尺寸的 uint8 单通道，**非零处**才取特征点。
    用途：player/referee mask 屏蔽移动主体，使光流单应只跟静态场地纹理。

    确定性：goodFeaturesToTrack 无随机；findHomography RANSAC 由入口 setRNGSeed 固定。
    """
    feat = cv2.goodFeaturesToTrack(
        gray_prev, n_features, feature_quality, min_feature_dist, mask=mask
    )
    if feat is None or len(feat) < min_flow_matches:
        return None
    p1, st, _ = cv2.calcOpticalFlowPyrLK(gray_prev, gray_curr, feat, None, **lk)
    good = st.ravel().astype(bool)
    a = feat[good].reshape(-1, 2)
    b = p1[good].reshape(-1, 2)
    if len(a) < flow_min_homography_matches:
        return None
    W, _ = cv2.findHomography(
        a, b, ransac_method, flow_ransac_thresh, maxIters=ransac_max_iters
    )
    return W


# ---------------------------------------------------------------------------
# 纯函数：帧间封顶 + 几何插值
# ---------------------------------------------------------------------------


def limit_jump(
    Hp: np.ndarray | None,
    Hn: np.ndarray | None,
    cap: float,
    corner_pts_cm: np.ndarray,
) -> np.ndarray | None:
    """帧间四角平均位移 > cap 时，把 Hn 拉到 cap 距离处。任一 None 透传。"""
    if Hp is None:
        return Hn
    if Hn is None:
        return Hp
    c0 = corners_of(Hp, corner_pts_cm)
    c1 = corners_of(Hn, corner_pts_cm)
    d = c1 - c0
    md = float(np.mean(np.hypot(d[:, 0], d[:, 1])))
    if md <= cap or md < 1e-6:
        return Hn
    Hc = H_from_corners(c0 + d * (cap / md), corner_pts_cm)
    return Hc if Hc is not None else Hn


def blend_corners(
    Ha: np.ndarray | None,
    Hb: np.ndarray | None,
    alpha: float,
    corner_pts_cm: np.ndarray,
) -> np.ndarray | None:
    """四角线性混合（alpha=0 取 Ha，1 取 Hb），返回 H。任一 None 透传另一。"""
    if Ha is None:
        return Hb
    if Hb is None:
        return Ha
    ca = corners_of(Ha, corner_pts_cm)
    cb = corners_of(Hb, corner_pts_cm)
    cm = (1.0 - alpha) * ca + alpha * cb
    return H_from_corners(cm, corner_pts_cm)


# ---------------------------------------------------------------------------
# 编排：自动选锚 + 一致链 + 光流填充 + 封顶 + 平滑
# ---------------------------------------------------------------------------

DetectFn = Callable[[np.ndarray], DetectionMap]


def _score(inliers: int, err: float, err_scale: float) -> float:
    return inliers - err_scale * err


def grow_chain(
    cands: Sequence[tuple[int, np.ndarray, int, float, GeomStats]],
    seed_idx: int,
    ref_area: float,
    ref_aspect: float,
    *,
    max_rate_px: float,
    min_scale: float,
    max_scale: float,
    min_ar: float,
    max_ar: float,
    corner_pts_cm: np.ndarray,
) -> list[tuple[int, np.ndarray, int, float, GeomStats]]:
    """从 seed 向两端长一致链。

    相邻锚需满足：
    - 相对参考面积/长宽比在 [min_scale,max_scale] x [min_ar,max_ar]
    - 相邻锚每帧四角位移速率 <= max_rate_px

    返回按 frame_idx 排序的链成员。
    """
    by_f = {c[0]: c for c in cands}
    fs = [c[0] for c in cands]
    seed = cands[seed_idx]
    chain: dict[int, tuple[int, np.ndarray, int, float, GeomStats]] = {seed[0]: seed}
    cur = seed
    for fi in fs:
        if fi <= cur[0]:
            continue
        cand = by_f[fi]
        ar = cand[4].area / ref_area
        apr = cand[4].aspect / ref_aspect
        if not (min_scale <= ar <= max_scale and min_ar <= apr <= max_ar):
            continue
        rate = corner_displacement(cur[1], cand[1], corner_pts_cm) / max(1, fi - cur[0])
        if rate <= max_rate_px:
            chain[fi] = cand
            cur = cand
    cur = seed
    for fi in reversed(fs):
        if fi >= cur[0]:
            continue
        cand = by_f[fi]
        ar = cand[4].area / ref_area
        apr = cand[4].aspect / ref_aspect
        if not (min_scale <= ar <= max_scale and min_ar <= apr <= max_ar):
            continue
        rate = corner_displacement(cur[1], cand[1], corner_pts_cm) / max(1, cur[0] - fi)
        if rate <= max_rate_px:
            chain[fi] = cand
            cur = cand
    return [chain[k] for k in sorted(chain)]


def flow_fill(
    f0: int,
    H0: np.ndarray,
    f1: int,
    H1: np.ndarray | None,
    grays: Sequence[np.ndarray],
    masks: Sequence[np.ndarray | None] | None,
    *,
    direction: str,
    params: AnchorFlowParams,
) -> dict[int, np.ndarray]:
    """从 f0 的 H0 光流走到 f1（不含端点），接近 f1 时拉向 H1。

    direction="forward"：f0 < f1；"backward"：f0 > f1。
    返回 ``{fi: H}``（i 在 f0..f1 开区间）。

    混合策略（来自 /tmp/v46.py）：
    - 光流递推 H = W @ H_prev（前向）或 inv(W) @ H_prev（后向）
    - 进度 t = dist_done / total；smoothstep 几何插值 c_geom = (1-s)*c0 + s*c1
    - w_geom 在两端最大（信锚），中段最小（信光流跟镜头）
    """
    out: dict[int, np.ndarray] = {}
    if direction == "forward":
        rng = range(f0 + 1, f1)
    else:
        rng = range(f0 - 1, f1, -1)
    if not rng:
        return out
    gkw = _geom_kwargs_from_params(params)
    H = H0.copy()
    total = abs(f1 - f0)
    for i in rng:
        if direction == "forward":
            gp, gc = grays[i - 1], grays[i]
            mk = masks[i - 1] if masks is not None else None
        else:
            gp, gc = grays[i + 1], grays[i]
            mk = masks[i + 1] if masks is not None else None
        W = flow_homography(
            gp, gc,
            lk=params.lk,
            n_features=params.n_features,
            feature_quality=params.feature_quality,
            min_feature_dist=params.min_feature_dist,
            min_flow_matches=params.min_flow_matches,
            flow_ransac_thresh=params.flow_ransac_thresh,
            flow_min_homography_matches=params.flow_min_homography_matches,
            ransac_method=params.flow_ransac_method,
            ransac_max_iters=params.flow_ransac_max_iters,
            mask=mk,
        )
        if W is not None:
            if direction == "forward":
                H = W @ H
            else:
                H = np.linalg.inv(W) @ H
            H = H / H[2, 2]
        # 进度
        dist_done = abs(i - f0)
        t = dist_done / max(1, total)
        if H1 is not None:
            s = smoothstep(t)
            c_flow = corners_of(H, params.corner_pts_cm)
            c0 = corners_of(H0, params.corner_pts_cm)
            c1 = corners_of(H1, params.corner_pts_cm)
            c_geom = (1 - s) * c0 + s * c1
            # w_geom：两端 0.50（信锚），中段 0.15（信光流跟镜头）
            w_geom = params.flow_end_pull_geom_lo + (
                params.flow_end_pull_geom_hi - params.flow_end_pull_geom_lo
            ) * abs(2 * t - 1.0)
            c_mix = (1 - w_geom) * c_flow + w_geom * c_geom
            Hm = H_from_corners(c_mix, params.corner_pts_cm)
            if Hm is not None and geom_stats(Hm, params.corner_pts_cm, **gkw) is not None:
                H = Hm
            elif geom_stats(H, params.corner_pts_cm, **gkw) is None:
                # 光流几何崩了 → 退回几何插值
                H = H_from_corners(c_geom, params.corner_pts_cm)
        if geom_stats(H, params.corner_pts_cm, **gkw) is None:
            break  # 几何崩了，停止往后填（避免污染）
        out[i] = H.copy()
    return out


def _geom_kwargs_from_params(params: AnchorFlowParams) -> dict:
    return dict(
        min_edge_px=params.geom_min_edge_px,
        max_edge_px=params.geom_max_edge_px,
        max_opp_ratio=params.geom_max_opp_ratio,
        min_area_px=params.geom_min_area_px,
        max_area_px=params.geom_max_area_px,
        min_aspect=params.geom_min_aspect,
        max_aspect=params.geom_max_aspect,
        frame_w=params.frame_w,
        frame_h=params.frame_h,
    )


def select_chain(
    cands: Sequence[tuple[int, np.ndarray, int, float, GeomStats]],
    shot_lo: int,
    shot_hi: int,
    *,
    err_scale: float,
    ref_area: float,
    ref_aspect: float,
    min_scale: float,
    max_scale: float,
    min_ar: float,
    max_ar: float,
    max_rate_px: float,
    corner_pts_cm: np.ndarray,
) -> list[tuple[int, np.ndarray, int, float, GeomStats]]:
    """从候选锚里选出最佳一致链。

    1. 按 shot 早/中/晚三段各取 score 最高的 seed（+ 全局 score 最高 seed）
    2. 每个 seed grow_chain，按"链长 * 100 + 总 score - 面积/长宽比偏离罚 + 覆盖跨度奖"
       打分
    3. 取最高分链
    """
    if not cands:
        return []
    span = max(1, shot_hi - shot_lo)
    seeds: list[int] = [
        max(range(len(cands)), key=lambda i: _score(cands[i][2], cands[i][3], err_scale))
    ]
    thirds = [
        (shot_lo, shot_lo + span // 3),
        (shot_lo + span // 3, shot_hi - span // 3),
        (shot_hi - span // 3, shot_hi),
    ]
    for lo, hi in thirds:
        grp = [i for i, c in enumerate(cands) if lo <= c[0] <= hi]
        if grp:
            seeds.append(
                max(grp, key=lambda i: _score(cands[i][2], cands[i][3], err_scale))
            )
    best_chain: list[tuple[int, np.ndarray, int, float, GeomStats]] = []
    best_sc = -1e18
    for si in sorted(set(seeds)):
        ch = grow_chain(
            cands, si, ref_area, ref_aspect,
            max_rate_px=max_rate_px,
            min_scale=min_scale, max_scale=max_scale,
            min_ar=min_ar, max_ar=max_ar,
            corner_pts_cm=corner_pts_cm,
        )
        if not ch:
            continue
        sc = len(ch) * 100 + sum(_score(c[2], c[3], err_scale) for c in ch)
        sc -= 30 * float(np.mean([abs(np.log(c[4].area / ref_area)) for c in ch]))
        sc -= 40 * float(np.mean([abs(np.log(c[4].aspect / ref_aspect)) for c in ch]))
        sc += 0.5 * (ch[-1][0] - ch[0][0])  # 覆盖跨度奖
        if sc > best_sc:
            best_sc = sc
            best_chain = ch
    return best_chain


def process_shot(
    grays: Sequence[np.ndarray],
    detections: Sequence[DetectionMap],
    *,
    shot_lo: int,
    shot_hi: int,
    params: AnchorFlowParams,
    player_masks: Sequence[np.ndarray | None] | None,
) -> tuple[list[np.ndarray | None], list[str], list[tuple[int, int, float]], int | None]:
    """处理单个 shot 段，返回 (Hs, sources, (inliers,err), seed_anchor_idx)。

    全段无可用锚 → status=no_valid_anchor 由调用方根据 seed_anchor_idx=None 判定。
    """
    n = len(grays)
    Hs: list[np.ndarray | None] = [None] * n
    sources: list[str] = ["unavailable"] * n
    meta: list[tuple[int, float]] = [(0, float("inf"))] * n

    gkw = _geom_kwargs_from_params(params)
    # 1) 每帧拟合
    raw: list[tuple[np.ndarray | None, int, float, GeomStats | None]] = []
    for det in detections:
        raw.append(
            fit_homography_quality(
                det, params.template, params.corner_pts_cm,
                method=params.fit_method,
                ransac_thresh_px=params.fit_ransac_thresh_px,
                min_inliers=params.min_inliers,
                min_points_fit=params.min_points_fit,
                max_fit_err_px=params.max_fit_err_px,
                geom_kwargs=gkw,
            )
        )

    # 2) 候选锚（H 非空 + 几何健全 + err 过门）
    cands: list[tuple[int, np.ndarray, int, float, GeomStats]] = []
    for i in range(shot_lo, shot_hi + 1):
        if i < 0 or i >= n:
            continue
        H, inl, e, g = raw[i]
        if H is not None and g is not None:
            cands.append((i, H.copy(), inl, e, g))
    if not cands:
        return Hs, sources, meta, None

    cands.sort(key=lambda c: c[0])
    # 3) 早期参考（面积/长宽比中位数）
    early = [c for c in cands if c[0] <= shot_lo + max(40, (shot_hi - shot_lo) // 3)]
    if len(early) < 3:
        early = cands[: max(3, len(cands) // 3)]
    ref_area = float(np.median([c[4].area for c in early]))
    ref_aspect = float(np.median([c[4].aspect for c in early]))

    # 4) 候选过滤（相对参考）
    cands2 = [
        c for c in cands
        if params.ref_area_min_scale <= c[4].area / ref_area <= params.ref_area_max_scale
        and params.ref_aspect_min_scale <= c[4].aspect / ref_aspect <= params.ref_aspect_max_scale
    ]
    if len(cands2) < 3:
        cands2 = [
            c for c in cands
            if params.ref_area_min_scale <= c[4].area / ref_area <= params.ref_area_max_scale
        ]
    if len(cands2) < 3:
        cands2 = list(cands)
    cands = cands2

    # 5) 选链
    chain = select_chain(
        cands, shot_lo, shot_hi,
        err_scale=params.inlier_err_scale,
        ref_area=ref_area, ref_aspect=ref_aspect,
        min_scale=params.ref_area_min_scale, max_scale=params.ref_area_max_scale,
        min_ar=params.ref_aspect_min_scale, max_ar=params.ref_aspect_max_scale,
        max_rate_px=params.chain_max_rate_px,
        corner_pts_cm=params.corner_pts_cm,
    )
    if not chain:
        return Hs, sources, meta, None

    # 主 seed = 链中 score 最高
    seed_local = max(
        range(len(chain)),
        key=lambda i: _score(chain[i][2], chain[i][3], params.inlier_err_scale),
    )
    seed_idx = chain[seed_local][0]

    # 6) 锚帧落位
    for fi, H, inl, e, g in chain:
        Hs[fi] = H.copy()
        sources[fi] = "anchored"
        meta[fi] = (inl, e)

    # 7) 锚间光流填充 + 几何补洞
    for k in range(len(chain) - 1):
        f0, H0 = chain[k][0], chain[k][1]
        f1, H1 = chain[k + 1][0], chain[k + 1][1]
        if f1 - f0 <= 1:
            continue
        filled = flow_fill(
            f0, H0, f1, H1, grays, player_masks,
            direction="forward", params=params,
        )
        for i, H in filled.items():
            if Hs[i] is None:
                Hs[i] = H
                sources[i] = "flowed"
        # 光流没填满 → 几何 smoothstep 插值补洞
        c0 = corners_of(H0, params.corner_pts_cm)
        c1 = corners_of(H1, params.corner_pts_cm)
        for i in range(f0 + 1, f1):
            if Hs[i] is None:
                t = smoothstep((i - f0) / (f1 - f0))
                Hi = H_from_corners((1 - t) * c0 + t * c1, params.corner_pts_cm)
                if Hi is not None and geom_stats(Hi, params.corner_pts_cm, **gkw) is not None:
                    Hs[i] = Hi
                    sources[i] = "interpolated"

    # 8) 首锚之前：光流后向外推
    f_first, H_first = chain[0][0], chain[0][1]
    if f_first > shot_lo:
        filled = flow_fill(
            f_first, H_first, shot_lo - 1, None, grays, player_masks,
            direction="backward", params=params,
        )
        for i, H in filled.items():
            if shot_lo <= i < f_first and Hs[i] is None:
                Hs[i] = H
                sources[i] = "flowed"
        # 仍空的才短 hold（仅在光流失效时）
        _hold_fill(Hs, sources, shot_lo, f_first - 1, H_first, params.max_hold_frames)

    # 9) 末锚之后：光流前向外推
    f_last, H_last = chain[-1][0], chain[-1][1]

    # 末锚几何异常 → 用链中最稳锚替换
    def stab(c: tuple[int, np.ndarray, int, float, GeomStats]) -> float:
        return abs(np.log(c[4].area / ref_area)) + abs(np.log(c[4].aspect / ref_aspect))

    if (
        chain[-1][4].aspect / ref_aspect < params.ref_aspect_min_scale
        or chain[-1][4].aspect / ref_aspect > params.ref_aspect_max_scale
        or chain[-1][4].area / ref_area < params.ref_area_min_scale
        or chain[-1][4].area / ref_area > params.ref_area_max_scale
    ):
        stable = min(chain, key=stab)
        H_last = stable[1]
        f_last = stable[0]
        Hs[f_last] = H_last.copy()
        sources[f_last] = "anchored"

    if f_last < shot_hi:
        filled = flow_fill(
            f_last, H_last, shot_hi + 1, None, grays, player_masks,
            direction="forward", params=params,
        )
        for i, H in filled.items():
            if f_last < i <= shot_hi and Hs[i] is None:
                Hs[i] = H
                sources[i] = "flowed"
        _hold_fill(Hs, sources, f_last + 1, shot_hi, H_last, params.max_hold_frames)

    return Hs, sources, meta, seed_idx


def _hold_fill(
    Hs: list[np.ndarray | None],
    sources: list[str],
    lo: int,
    hi: int,
    H_ref: np.ndarray,
    max_hold: int,
) -> None:
    """对 [lo, hi] 内仍 None 的帧，最多 hold max_hold 帧（连续超限不再填）。"""
    if lo > hi:
        return
    consecutive = 0
    for i in range(lo, hi + 1):
        if Hs[i] is None:
            if consecutive >= max_hold:
                continue  # 超 max_hold，停填
            Hs[i] = H_ref.copy()
            sources[i] = "held"
            consecutive += 1
        else:
            consecutive = 0


def _cap_and_smooth(
    Hs: list[np.ndarray | None],
    *,
    params: AnchorFlowParams,
) -> list[np.ndarray | None]:
    """帧间封顶 + 连续段中值平滑（不跨 unavailable）。

    两遍封顶（平滑前后各一次），来自 /tmp/v46.py。
    """
    n = len(Hs)
    corners = params.corner_pts_cm
    cap = params.frame_cap_px
    # 第一遍封顶
    for i in range(1, n):
        if Hs[i] is not None and Hs[i - 1] is not None:
            Hs[i] = limit_jump(Hs[i - 1], Hs[i], cap, corners)
    # 中值平滑（连续段内）
    Hs_sm: list[np.ndarray | None] = list(Hs)
    i = 0
    while i < n:
        if Hs[i] is None:
            i += 1
            continue
        j = i
        while j < n and Hs[j] is not None:
            j += 1
        for k in range(i, j):
            lo = max(i, k - params.smooth_win)
            hi = min(j, k + params.smooth_win + 1)
            win = [Hs[t] for t in range(lo, hi)]
            if len(win) >= 3:
                Hs_sm[k] = np.median(np.stack(win), axis=0)
        i = j
    Hs = Hs_sm
    # 第二遍封顶
    for i in range(1, n):
        if Hs[i] is not None and Hs[i - 1] is not None:
            Hs[i] = limit_jump(Hs[i - 1], Hs[i], cap, corners)
    return Hs


@dataclass(frozen=True)
class ShotSegment:
    """shot 段（帧范围 + live/非）。"""

    shot_id: int
    start_frame: int
    end_frame: int
    is_live: bool


def estimate_anchor_flow_homography(
    grays: Sequence[np.ndarray],
    detections: Sequence[DetectionMap],
    *,
    params: AnchorFlowParams,
    player_masks: Sequence[np.ndarray | None] | None = None,
    shots: Sequence[ShotSegment] | None = None,
) -> AnchorFlowResult:
    """逐 shot 锚-流估计（v46 算法）。

    Args:
        grays: 每帧灰度图（同尺寸，建议 960×540）。
        detections: 每帧检测 ``{court_idx: (x_px, y_px)}``，与 grays 等长、同坐标系。
        params: AnchorFlowParams（含 template / corner_pts_cm）。
        player_masks: 可选，每帧与 grays 同尺寸 uint8 mask，**非零处**才取光流特征点
            （屏蔽移动主体 player/referee，使光流单应只跟静态场地）。None 退化为无 mask。
        shots: 可选 shot 分段。提供时按 shot 分别处理，``is_live=False`` 的 shot 整段
            unavailable（不产 H）；未提供时按单一 live shot 处理整段。

    Returns:
        AnchorFlowResult（逐帧 H + provenance + status）。status="ok" 当至少有一个
        live shot 找到锚；全部 live shot 无锚 → ``no_valid_anchor``。
    """
    if len(grays) != len(detections):
        raise ValueError(
            f"grays/detections length mismatch: {len(grays)} vs {len(detections)}"
        )
    if player_masks is not None and len(player_masks) != len(grays):
        raise ValueError(
            f"player_masks length mismatch: {len(player_masks)} vs {len(grays)}"
        )
    n = len(grays)
    snapshot = _params_snapshot(params)

    cv2.setRNGSeed(params.rng_seed)

    if shots is None:
        shots = [ShotSegment(0, 0, n - 1, True)]

    Hs: list[np.ndarray | None] = [None] * n
    sources: list[str] = ["unavailable"] * n
    meta: list[tuple[int, float]] = [(0, float("inf"))] * n
    chain_frames_all: list[int] = []
    any_anchor = False
    seed_main: int | None = None

    for sh in shots:
        s0 = max(0, sh.start_frame)
        s1 = min(n - 1, sh.end_frame)
        if s0 > s1:
            continue
        if not sh.is_live:
            continue  # nonlive 整段不产 H
        Hs_shot, src_shot, meta_shot, seed_idx = process_shot(
            grays, detections,
            shot_lo=s0, shot_hi=s1,
            params=params, player_masks=player_masks,
        )
        for i in range(s0, s1 + 1):
            if 0 <= i < n and Hs[i] is None and Hs_shot[i] is not None:
                Hs[i] = Hs_shot[i]
                sources[i] = src_shot[i]
                meta[i] = meta_shot[i]
        if seed_idx is not None:
            any_anchor = True
            if seed_main is None:
                seed_main = seed_idx
            # 收集本 shot 链成员（anchored 帧）
            for i in range(s0, s1 + 1):
                if 0 <= i < n and src_shot[i] == "anchored":
                    chain_frames_all.append(i)

    # 帧间封顶 + 平滑（全局，但跨 shot 的 None 段不平滑）
    Hs = _cap_and_smooth(Hs, params=params)

    frames = tuple(
        FrameHomography(
            frame_idx=i,
            H=Hs[i],
            h_source=sources[i],
            inliers=meta[i][0],
            reprojection_err_px=meta[i][1],
        )
        for i in range(n)
    )
    return AnchorFlowResult(
        status="ok" if any_anchor else "no_valid_anchor",
        anchor_frame=seed_main,
        chain_frames=tuple(sorted(set(chain_frames_all))),
        frames=frames,
        params_snapshot=snapshot,
    )


def _params_snapshot(params: AnchorFlowParams) -> dict:
    """确定性审计用的参数快照（template/corners 不入快照，体积大且由调用方负责）。"""
    return {
        "fit_method": params.fit_method,
        "fit_ransac_thresh_px": params.fit_ransac_thresh_px,
        "min_inliers": params.min_inliers,
        "max_fit_err_px": params.max_fit_err_px,
        "inlier_err_scale": params.inlier_err_scale,
        "geom_min_edge_px": params.geom_min_edge_px,
        "geom_max_edge_px": params.geom_max_edge_px,
        "geom_max_opp_ratio": params.geom_max_opp_ratio,
        "geom_min_area_px": params.geom_min_area_px,
        "geom_max_area_px": params.geom_max_area_px,
        "geom_min_aspect": params.geom_min_aspect,
        "geom_max_aspect": params.geom_max_aspect,
        "ref_area_min_scale": params.ref_area_min_scale,
        "ref_area_max_scale": params.ref_area_max_scale,
        "ref_aspect_min_scale": params.ref_aspect_min_scale,
        "ref_aspect_max_scale": params.ref_aspect_max_scale,
        "chain_max_rate_px": params.chain_max_rate_px,
        "frame_cap_px": params.frame_cap_px,
        "smooth_win": params.smooth_win,
        "max_hold_frames": params.max_hold_frames,
        "n_features": params.n_features,
        "flow_end_pull_geom_lo": params.flow_end_pull_geom_lo,
        "flow_end_pull_geom_hi": params.flow_end_pull_geom_hi,
        "rng_seed": params.rng_seed,
        "test10_opened": False,
        "advisory_only": True,
        "gold_eligible": False,
    }
