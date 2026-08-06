"""Handcrafted-feature re-id backend for boxmot trackers (experiment).

把 extract_deterministic_identity_features.py 的手工测量塞进 tracker 的
re-id 插槽:检测框 crop → yolov8m-pose 关键点 → 手工特征(6 组 Lab 颜色
+ 4 个体型比例)→ 定长向量。接口与 boxmot BaseModelBackend 一致:
get_features(xyxys, img) → L2 归一化的 [N, D] float32。

缺失值处理:特征值缺失置 0 + 每特征 1 位 validity 标志位。理由:余弦
度量下全零向量对谁都 distance=1(保守不并),validity 位让"覆盖模式
相似"的 crop 多拿一点相似度,比单纯置 0 信息保留更完整。

全缺(姿态失败)的 crop 不能返回零向量:boxmot 对 track embedding 做
`/= norm` 归一,零向量会产生 NaN 崩掉 Hungarian。此类 crop 返回由
crop 像素内容确定性派生的伪随机单位向量——与任何向量余弦期望≈0
(保守不并)、范数为 1(不炸归一)、同 crop 同向量(关联确定可复现)。

这是实验代码:数值正确性由测试保证,性能不优化(test9 只有 300 帧)。
"""

from __future__ import annotations

import hashlib
import sys
from pathlib import Path

import numpy as np

TRACK_ATOMS_DIR = Path(__file__).resolve().parent / "track_atoms"
if str(TRACK_ATOMS_DIR) not in sys.path:
    sys.path.insert(0, str(TRACK_ATOMS_DIR))

from extract_deterministic_identity_features import (  # noqa: E402
    extract_observation_features,
)

COLOR_FIELDS = ["shoe_lab", "face_lab", "knee_lab_l", "knee_lab_r", "skin_lab", "upperarm_lab"]
PROP_FIELDS = ["prop_arm_torso", "prop_shoulder_torso", "prop_hip_shoulder", "prop_leg_torso"]
# 6 颜色 × (Lab 3 + validity) + 4 比例 × (值 + validity)
FEATURE_DIM = len(COLOR_FIELDS) * 4 + len(PROP_FIELDS) * 2
PROP_CAP = 3.0


def vectorize_features(features: dict) -> np.ndarray:
    """手工特征 dict → [FEATURE_DIM] float32(缺失置 0 + validity 位)。"""

    out = np.zeros(FEATURE_DIM, dtype=np.float32)
    offset = 0
    for field in COLOR_FIELDS:
        value = features.get(field)
        if isinstance(value, list) and len(value) == 3:
            out[offset] = float(value[0]) / 100.0  # OpenCV Lab:L ∈ [0,100]
            out[offset + 1] = float(value[1]) / 255.0
            out[offset + 2] = float(value[2]) / 255.0
            out[offset + 3] = 1.0
        offset += 4
    for field in PROP_FIELDS:
        value = features.get(field)
        if isinstance(value, (int, float)):
            out[offset] = min(float(value), PROP_CAP) / PROP_CAP
            out[offset + 1] = 1.0
        offset += 2
    return out


class HandcraftedReIDBackend:
    """boxmot reid_model 插槽:get_features(xyxys, img) → [N, 32] L2 归一。"""

    def __init__(self, pose_weights: str, device: str = "0") -> None:
        from ultralytics import YOLO

        self._model = YOLO(pose_weights)
        self._device = device

    def _keypoints_for_crop(self, crop: np.ndarray) -> list | None:
        results = self._model(crop, verbose=False, device=self._device or None)[0]
        if res_empty(results):
            return None
        boxes = results.boxes.xyxy.cpu().numpy()
        keypoints = results.keypoints.xy.cpu().numpy()
        # crop 内取最大框(裁剪围绕目标,最大即目标)
        areas = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
        return keypoints[int(np.argmax(areas))].tolist()

    def get_features(self, xyxys, img) -> np.ndarray:
        if len(xyxys) == 0:
            return np.zeros((0, FEATURE_DIM), dtype=np.float32)
        height, width = img.shape[:2]
        vectors = []
        crops = []
        for xyxy in xyxys:
            x1, y1, x2, y2 = (int(v) for v in xyxy[:4])
            pad_x = int((x2 - x1) * 0.1)
            pad_y = int((y2 - y1) * 0.1)
            cx1, cy1 = max(0, x1 - pad_x), max(0, y1 - pad_y)
            cx2, cy2 = min(width, x2 + pad_x), min(height, y2 + pad_y)
            crop = img[cy1:cy2, cx1:cx2]
            crops.append(crop)
            if crop.size == 0:
                vectors.append(None)
                continue
            keypoints = self._keypoints_for_crop(crop)
            if keypoints is None:
                vectors.append(None)
                continue
            features = extract_observation_features(crop, keypoints)
            vectors.append(vectorize_features(features))
        out = np.zeros((len(vectors), FEATURE_DIM), dtype=np.float32)
        for index, vector in enumerate(vectors):
            # 姿态失败/全缺 → 确定性伪随机单位向量(防 boxmot /=norm NaN)
            if vector is None or not vector.any():
                if crops[index].size == 0:
                    out[index] = fallback_unit_vector(
                        np.asarray([index], dtype=np.uint8)
                    )
                else:
                    out[index] = fallback_unit_vector(crops[index])
            else:
                out[index] = vector
        norms = np.linalg.norm(out, axis=-1, keepdims=True)
        return np.divide(out, norms, out=np.zeros_like(out), where=norms > 0)


def res_empty(results) -> bool:
    return (
        results.boxes is None
        or results.keypoints is None
        or len(results.boxes.xyxy) == 0
    )


def fallback_unit_vector(crop: np.ndarray) -> np.ndarray:
    """姿态失败 crop 的确定性伪随机单位向量(像素内容哈希播种)。"""

    seed = int.from_bytes(
        hashlib.sha256(crop.tobytes()).digest()[:8], "little", signed=False
    )
    rng = np.random.default_rng(seed)
    vector = rng.standard_normal(FEATURE_DIM).astype(np.float32)
    return vector / np.linalg.norm(vector)
