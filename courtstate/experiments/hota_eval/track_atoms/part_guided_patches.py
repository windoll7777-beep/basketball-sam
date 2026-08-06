"""Part-guided patch anchors: keypoint-anchored crops for identity learning.

位置锚定公式与 extract_deterministic_identity_features.py 完全一致(同一套
手工验证过的锚点):脚面鞋位 = 脚踝沿小腿方向外推 0.22、膝、面部/头带区
(鼻眼耳关键点框)、上臂 = 肩肘条带、小臂 = 肘腕条带。区别:这里裁的是
像素 patch(统一 resize),不是 Lab 统计量。

patch 位置(10 个):shoe_l/shoe_r、knee_l/knee_r、face、headband、
upperarm_l/upperarm_r、forearm_l/forearm_r。水平翻转增广时左右互换
(FLIP_SWAPS),face/headband 不变。
"""

from __future__ import annotations

import cv2
import numpy as np

# COCO keypoint indices(与 extract_deterministic_identity_features.py 一致)
NOSE, L_EYE, R_EYE = 0, 1, 2
L_SHO, R_SHO = 5, 6
L_ELB, R_ELB = 7, 8
L_WRI, R_WRI = 9, 10
L_ANK, R_ANK = 15, 16
L_KNEE, R_KNEE = 13, 14

POSITIONS = [
    "shoe_l",
    "shoe_r",
    "knee_l",
    "knee_r",
    "face",
    "headband",
    "upperarm_l",
    "upperarm_r",
    "forearm_l",
    "forearm_r",
]
FLIP_SWAPS = {
    "shoe_l": "shoe_r",
    "shoe_r": "shoe_l",
    "knee_l": "knee_r",
    "knee_r": "knee_l",
    "upperarm_l": "upperarm_r",
    "upperarm_r": "upperarm_l",
    "forearm_l": "forearm_r",
    "forearm_r": "forearm_l",
}
# 无方向的去重对(双向 dict 各含两次,直接遍历会换两遍等于没换)。
FLIP_PAIRS = [
    ("shoe_l", "shoe_r"),
    ("knee_l", "knee_r"),
    ("upperarm_l", "upperarm_r"),
    ("forearm_l", "forearm_r"),
]
SHOE_EXTRAPOLATION = 0.22
MIN_KP_MARGIN = 5


def _kp_valid(kp: list[float] | None, shape: tuple[int, int]) -> bool:
    if kp is None or kp[0] is None or kp[1] is None:
        return False
    x, y = kp
    h, w = shape
    return MIN_KP_MARGIN <= x < w - MIN_KP_MARGIN and MIN_KP_MARGIN <= y < h - MIN_KP_MARGIN


def _strip_anchor(
    p1: list[float], p2: list[float]
) -> tuple[float, float, int]:
    """条带(上臂/小臂)patch:中心取中点,半径覆盖中段(与 Lab 条带 t∈[0.2,0.8] 同域)。"""

    cx = (p1[0] + p2[0]) / 2.0
    cy = (p1[1] + p2[1]) / 2.0
    length = float(np.hypot(p2[0] - p1[0], p2[1] - p1[1]))
    return cx, cy, max(6, int(0.3 * length))


def anchor_points(
    keypoints: list[list[float]], shape: tuple[int, int]
) -> dict[str, tuple[float, float, int] | None]:
    """每个 patch 位置的 (cx, cy, radius);关键点缺失/出界 → None。

    shape 是 (height, width)。锚定公式逐行对齐
    extract_deterministic_identity_features.extract_observation_features。
    """

    if len(keypoints) != 17:
        raise ValueError("expected 17 keypoints")
    keypoints = [k if k is not None else [None, None] for k in keypoints]
    anchors: dict[str, tuple[float, float, int] | None] = {
        name: None for name in POSITIONS
    }

    for name, knee_i, ank_i in (
        ("shoe_l", L_KNEE, L_ANK),
        ("shoe_r", R_KNEE, R_ANK),
    ):
        if _kp_valid(keypoints[ank_i], shape) and _kp_valid(keypoints[knee_i], shape):
            ax, ay = keypoints[ank_i]
            kx, ky = keypoints[knee_i]
            anchors[name] = (
                ax + (ax - kx) * SHOE_EXTRAPOLATION,
                ay + (ay - ky) * SHOE_EXTRAPOLATION,
                5,
            )
    for name, knee_i in (("knee_l", L_KNEE), ("knee_r", R_KNEE)):
        if _kp_valid(keypoints[knee_i], shape):
            anchors[name] = (keypoints[knee_i][0], keypoints[knee_i][1], 5)

    head_pts = [
        keypoints[i] for i in (NOSE, L_EYE, R_EYE, 3, 4) if _kp_valid(keypoints[i], shape)
    ]
    if len(head_pts) >= 3:
        head_arr = np.array(head_pts)
        cx, cy = head_arr.mean(axis=0)
        rw = max(6.0, float(np.abs(head_arr[:, 0] - cx).max()) * 1.6)
        rh = max(8.0, float(np.abs(head_arr[:, 1] - cy).max()) * 2.0)
        anchors["headband"] = (cx, cy - rh * 0.55, max(3, int(rw * 0.3)))
        anchors["face"] = (cx, cy + rh * 0.25, max(3, int(rw * 0.4)))

    for name, a, b in (
        ("upperarm_l", L_SHO, L_ELB),
        ("upperarm_r", R_SHO, R_ELB),
        ("forearm_l", L_ELB, L_WRI),
        ("forearm_r", R_ELB, R_WRI),
    ):
        if _kp_valid(keypoints[a], shape) and _kp_valid(keypoints[b], shape):
            anchors[name] = _strip_anchor(keypoints[a], keypoints[b])
    return anchors


def crop_patches(
    image: np.ndarray,
    keypoints: list[list[float]],
    size: int,
) -> tuple[np.ndarray, np.ndarray]:
    """按锚点裁 10 个 patch 并 resize 到 size×size。

    返回 (patches uint8 [10, size, size, 3] BGR, mask float32 [10]);
    锚点缺失或 patch 出界 → 该位 mask=0、patch 全 0。
    """

    anchors = anchor_points(keypoints, image.shape[:2])
    h, w = image.shape[:2]
    patches = np.zeros((len(POSITIONS), size, size, 3), dtype=np.uint8)
    mask = np.zeros(len(POSITIONS), dtype=np.float32)
    for idx, name in enumerate(POSITIONS):
        anchor = anchors[name]
        if anchor is None:
            continue
        cx, cy, radius = anchor
        x1, x2 = int(cx - radius), int(cx + radius + 1)
        y1, y2 = int(cy - radius), int(cy + radius + 1)
        if x1 < 0 or y1 < 0 or x2 > w or y2 > h or x2 <= x1 or y2 <= y1:
            continue
        patch = image[y1:y2, x1:x2]
        if patch.size == 0:
            continue
        patches[idx] = cv2.resize(patch, (size, size), interpolation=cv2.INTER_LINEAR)
        mask[idx] = 1.0
    return patches, mask


def flip_patches(patches: np.ndarray, mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """水平翻转增广:每个 patch 图像翻转 + 左右位置互换。"""

    out = patches[:, :, ::-1, :].copy()
    out_mask = mask.copy()
    for left, right in FLIP_PAIRS:
        li, ri = POSITIONS.index(left), POSITIONS.index(right)
        out[[li, ri]] = out[[ri, li]]
        out_mask[[li, ri]] = out_mask[[ri, li]]
    return out, out_mask
