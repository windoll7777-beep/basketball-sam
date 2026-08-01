"""Shot 内单应矩阵 H 的时序平滑：异常帧剔除 + 稳健插值(opt-in)。

纯标准库实现,不依赖 cv2/numpy/模型权重,可直接单测。判据 deliberately 稳健:
对 FIBA 全场模板的一组固定参考点(四角 + 中圈,cm)经每帧 H 投影到像素平面,
用 per-point 中位数作共识,各帧位移取 median;再以 median + k*MAD(1.4826 归一)
识别显著偏离共识的单帧 H——不使用会被单帧外推拉爆的均值判据。被剔除或估计
失败的帧用时间最近的有效 H 填充并标注 h_source=interpolated;整 shot 有效 H
不足 min_valid 时 fail-closed:不硬造共识,返回 fallback,由调用方回退到既有
代表 H 行为。
"""

from __future__ import annotations

# FIBA 全场模板(cm):四角 + 中圈,作为比较各帧 H 作用效果的固定参考点。
REFERENCE_POINTS_CM = (
    (0.0, 0.0),
    (2800.0, 0.0),
    (2800.0, 1500.0),
    (0.0, 1500.0),
    (1400.0, 750.0),
)
MAD_TO_STD = 1.4826
H_SAMPLED = "sampled"
H_INTERPOLATED = "interpolated"
H_REPRESENTATIVE_FALLBACK = "representative_fallback"
H_SOURCES = (H_SAMPLED, H_INTERPOLATED, H_REPRESENTATIVE_FALLBACK)


def _median(values: list[float]) -> float:
    ordered = sorted(values)
    n = len(ordered)
    mid = n // 2
    if n % 2:
        return ordered[mid]
    return (ordered[mid - 1] + ordered[mid]) / 2


def _validate_h(H: object) -> list[list[float]]:
    if (
        not isinstance(H, (list, tuple))
        or len(H) != 3
        or any(not isinstance(row, (list, tuple)) or len(row) != 3 for row in H)
    ):
        raise ValueError("H must be a 3x3 matrix")
    try:
        return [[float(value) for value in row] for row in H]
    except (TypeError, ValueError) as exc:
        raise ValueError("H must be numeric") from exc


def apply_h(H: list[list[float]], point: tuple[float, float]) -> tuple[float, float]:
    """把 court cm 参考点经 H 投影到像素平面(court -> pixel)。"""
    x, y = point
    denominator = H[2][0] * x + H[2][1] * y + H[2][2]
    if denominator == 0:
        raise ValueError("H maps the reference point to infinity")
    return (
        (H[0][0] * x + H[0][1] * y + H[0][2]) / denominator,
        (H[1][0] * x + H[1][1] * y + H[1][2]) / denominator,
    )


def effect_points(
    H: list[list[float]], points: tuple[tuple[float, float], ...] = REFERENCE_POINTS_CM
) -> list[tuple[float, float]]:
    return [apply_h(H, point) for point in points]


def _consensus_points(
    effects: list[list[tuple[float, float]]],
) -> list[tuple[float, float]]:
    width = len(effects[0])
    return [
        (
            _median([frame[k][0] for frame in effects]),
            _median([frame[k][1] for frame in effects]),
        )
        for k in range(width)
    ]


def _displacement(
    effect: list[tuple[float, float]], consensus: list[tuple[float, float]]
) -> float:
    """单帧 H 与共识的稳健位移:各参考点欧氏距离的中位数(像素)。"""
    return _median(
        [
            ((px - cx) ** 2 + (py - cy) ** 2) ** 0.5
            for (px, py), (cx, cy) in zip(effect, consensus, strict=True)
        ]
    )


def smooth_shot_homographies(
    samples: list[dict],
    *,
    mad_factor: float = 6.0,
    min_displacement_px: float = 8.0,
    min_valid: int = 3,
) -> dict:
    """对一个 shot 内采样的 H 序列做异常剔除与插值。

    samples: [{"frame_idx": int, "n_keypoints": int, "H": 3x3 list | None}, ...]
    返回 {
      "status": "smoothed" | "fallback_insufficient_valid",
      "frames": [{"frame_idx", "H", "h_source", ...}, ...](仅 smoothed),
      "consensus_h": 有效 H 的逐元素中位数(仅 smoothed),
      "n_sampled" / "n_valid" / "n_outliers" / "n_interpolated",
      "threshold_px" / "params",
    }
    """
    if mad_factor <= 0:
        raise ValueError("mad_factor must be positive")
    if min_displacement_px <= 0:
        raise ValueError("min_displacement_px must be positive")
    if min_valid < 2:
        raise ValueError("min_valid must be >= 2")
    params = {
        "mad_factor": mad_factor,
        "min_displacement_px": min_displacement_px,
        "min_valid": min_valid,
        "reference_points_cm": [list(point) for point in REFERENCE_POINTS_CM],
        "criterion": "median_abs_displacement_px > median + mad_factor*1.4826*MAD (floor min_displacement_px)",
    }
    ordered = sorted(samples, key=lambda row: row["frame_idx"])
    valid = []
    for row in ordered:
        if row.get("H") is None:
            continue
        valid.append({"frame_idx": row["frame_idx"], "H": _validate_h(row["H"])})
    base = {
        "n_interpolated": 0,
        "n_outliers": 0,
        "n_sampled": len(ordered),
        "n_valid": len(valid),
        "params": params,
    }
    if len(valid) < min_valid:
        # fail-closed:不硬造共识,调用方回退到既有代表 H 行为。
        return {
            **base,
            "consensus_h": None,
            "frames": [],
            "status": "fallback_insufficient_valid",
            "threshold_px": None,
        }

    effects = [effect_points(row["H"]) for row in valid]
    consensus = _consensus_points(effects)
    displacements = [_displacement(effect, consensus) for effect in effects]
    median_disp = _median(displacements)
    mad = _median([abs(value - median_disp) for value in displacements])
    threshold = median_disp + max(
        mad_factor * MAD_TO_STD * mad, min_displacement_px
    )
    inliers = [
        {**row, "displacement_px": displacements[index]}
        for index, row in enumerate(valid)
        if displacements[index] <= threshold
    ]
    outlier_displacements = {
        row["frame_idx"]: displacements[index]
        for index, row in enumerate(valid)
        if displacements[index] > threshold
    }
    n_outliers = len(outlier_displacements)
    consensus_h = [
        [_median([row["H"][i][j] for row in inliers]) for j in range(3)]
        for i in range(3)
    ]

    frames = []
    for row in ordered:
        frame_idx = row["frame_idx"]
        inlier = next(
            (item for item in inliers if item["frame_idx"] == frame_idx), None
        )
        if inlier is not None:
            frames.append(
                {
                    "displacement_px": round(inlier["displacement_px"], 3),
                    "frame_idx": frame_idx,
                    "H": inlier["H"],
                    "h_source": H_SAMPLED,
                }
            )
            continue
        # 时间最近的有效帧填充;距离相同取更早帧,保证确定性。
        nearest = min(
            inliers,
            key=lambda item: (abs(item["frame_idx"] - frame_idx), item["frame_idx"]),
        )
        frames.append(
            {
                "displacement_px": (
                    round(outlier_displacements[frame_idx], 3)
                    if frame_idx in outlier_displacements
                    else None
                ),
                "frame_idx": frame_idx,
                "H": nearest["H"],
                "h_source": H_INTERPOLATED,
                "source_frame_idx": nearest["frame_idx"],
            }
        )
    return {
        **base,
        "consensus_h": consensus_h,
        "frames": frames,
        "n_interpolated": len(frames) - len(inliers),
        "n_outliers": n_outliers,
        "status": "smoothed",
        "threshold_px": round(threshold, 3),
    }
