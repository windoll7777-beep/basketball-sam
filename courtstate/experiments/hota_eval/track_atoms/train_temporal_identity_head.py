"""Train the small temporal aggregation head on frozen KPR part embeddings.

v2(motion fusion):冻结 KPR backbone 逐帧 9x512 part embedding(见
build_temporal_identity_embedding_cache.py)+ 从 seed samples box 坐标直接算出的
运动/轨迹特征(无需新 GPU 提取),只训练一个小型时序聚合头
(baseline-anchored residual):base 路径精确复刻 generic KPR 时序池化基线
(quality 加权帧池化 → part 归一化 → visibility 积加权 part cosine);
delta 路径 = (visibility part 融合 ‖ 运动通道投影)→ 线性投影 → 1 层
transformer encoder → learned-query attention pooling → 512 维修正,经
tanh(gate) 门控加到 part 上;pair 级运动特征(连接外推误差/运动统计差)
经小 MLP + tanh(pair_gate) 门控修正相似度。两个 gate 都初始化为 0
(epoch 0 的模型与 generic 基线逐点一致)。
pair 判定 = 基线相似度 + 门控修正,distance = clamp(1 - sim, 0, 2),
logit = sim * exp(scale),BCE。

数据纪律:训练只用 train split;checkpoint 选择与阈值冻结只用 tune split;
本脚本不读取、不推断 test split(已按合同封存,严禁推理)。
选择规则(开训前冻结,写进 training-record.json):
  checkpoint = tune AUC 最高且 tune 错并=0 的 epoch;并列取错拆少;再并列取早
  epoch;epoch 0(未训练 baseline 锚)同为候选,保证选择结果不劣于基线。
阈值冻结规则 = temporal_identity_metrics.freeze_threshold(zero_merge_max_recall,
无可行零点时 youden_fallback 并注明)。
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from pathlib import Path

import numpy as np
import torch
from torch import nn

from temporal_identity_metrics import (
    LABEL_SAME,
    confusion_at,
    freeze_threshold,
    metric_report,
    rank_auc,
)

WINDOW = 16
PARTS = 9
PART_DIM = 512
MOTION_CHANNELS = 12
MOTION_PROJ_DIM = 32
PAIR_FEATURES = 11
DEFAULTS = {
    "dim": 128,
    "dropout": 0.1,
    "epochs": 300,
    "ff_dim": 256,
    "frame_dropout": 0.1,
    "heads": 4,
    "lr": 1e-3,
    "min_frames": 4,
    "seed": 20260802,
    "weight_decay": 1e-4,
}


class TrainError(Exception):
    """绑定不符、输入缺失或选择规则无可行解,失败关闭。"""


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_json(path: Path, payload: object) -> None:
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.write_text(
        "".join(json.dumps(row, sort_keys=True) + "\n" for row in rows),
        encoding="utf-8",
    )


def _load_json(path: Path, description: str) -> dict:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise TrainError(f"{description} is unreadable: {exc}") from exc
    if not isinstance(payload, dict):
        raise TrainError(f"{description} root must be a JSON object")
    return payload


def _load_rows(path: Path, description: str) -> list[dict]:
    try:
        text = path.read_text(encoding="utf-8")
    except OSError as exc:
        raise TrainError(f"{description} is unreadable: {exc}") from exc
    rows = []
    for line in text.splitlines():
        if line.strip():
            row = json.loads(line)
            if not isinstance(row, dict):
                raise TrainError(f"{description} rows must be JSON objects")
            rows.append(row)
    return rows


class TemporalIdentityHead(nn.Module):
    """baseline 锚定残差头:generic KPR 时序池化 + 门控 transformer 修正。

    base 路径精确复刻 generic KPR temporal-pool 基线(quality 加权帧池化 →
    part 归一化 → visibility 积加权 part cosine);delta 路径为 1 层
    transformer + attention pooling 的 512 维修正向量,经 tanh(gate) 门控
    加到每个 part 上,gate 初始化为 0 —— 初始模型与基线逐点一致,
    训练只能从基线出发做受控修正,防止 44 对小数据上过拟合崩盘。
    pair MLP 输入维可用 pair_features 扩(默认 11 = 8 运动 + 3 号码;
    --pair-features 手工特征支路追加在后),pair_gate 同为零初始化,
    扩维不破坏 epoch 0 ≡ generic 基线的锚定性质。
    """

    def __init__(
        self,
        dim: int = DEFAULTS["dim"],
        heads: int = DEFAULTS["heads"],
        ff_dim: int = DEFAULTS["ff_dim"],
        dropout: float = DEFAULTS["dropout"],
        pair_features: int = PAIR_FEATURES,
    ) -> None:
        super().__init__()
        if pair_features < PAIR_FEATURES:
            raise ValueError(
                f"pair_features must be >= {PAIR_FEATURES}: {pair_features}"
            )
        self.pair_features = pair_features
        self.motion_proj = nn.Linear(MOTION_CHANNELS, MOTION_PROJ_DIM)
        self.proj = nn.Linear(PART_DIM + MOTION_PROJ_DIM, dim)
        self.proj_norm = nn.LayerNorm(dim)
        layer = nn.TransformerEncoderLayer(
            d_model=dim,
            nhead=heads,
            dim_feedforward=ff_dim,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=1)
        self.query = nn.Parameter(torch.zeros(dim))
        self.out_norm = nn.LayerNorm(dim)
        self.delta_proj = nn.Linear(dim, PART_DIM)
        self.gate = nn.Parameter(torch.zeros(1))
        self.pair_mlp = nn.Sequential(
            nn.Linear(pair_features, MOTION_PROJ_DIM),
            nn.GELU(),
            nn.Linear(MOTION_PROJ_DIM, 1),
        )
        self.pair_gate = nn.Parameter(torch.zeros(1))
        self.logit_scale = nn.Parameter(torch.log(torch.tensor(10.0)))
        nn.init.trunc_normal_(self.query, std=0.02)

    @staticmethod
    def base_pool(
        features: torch.Tensor,
        visibility: torch.Tensor,
        quality: torch.Tensor,
        mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """quality 加权帧池化(= generic KPR 基线),part 归一化。

        features [B,T,P,D] / visibility [B,T,P] / quality,mask [B,T]
        → (parts [B,P,D] L2 归一化, vis [B,P])。
        """

        weights = quality * mask
        weight_sum = weights.sum(dim=1, keepdim=True)
        # 全零 quality 侧回退等权(基线对该侧记 None;缓存中极少见,保持总函数)。
        uniform = mask / mask.sum(dim=1, keepdim=True).clamp_min(1.0)
        weights = torch.where(weight_sum > 0.0, weights, uniform)
        weights = weights / weights.sum(dim=1, keepdim=True).clamp_min(1e-9)
        parts = (features * weights.unsqueeze(-1).unsqueeze(-1)).sum(dim=1)
        vis = (visibility * weights.unsqueeze(-1)).sum(dim=1)
        return nn.functional.normalize(parts, dim=-1), vis

    def fuse_parts(
        self, features: torch.Tensor, visibility: torch.Tensor
    ) -> torch.Tensor:
        """[B,T,P,D] x [B,T,P] → [B,T,D];全不可见 part 回退等权均值。"""

        weighted = (features * visibility.unsqueeze(-1)).sum(dim=2)
        weight_sum = visibility.sum(dim=2, keepdim=True)
        pooled = weighted / weight_sum.clamp_min(1e-6)
        fallback = features.mean(dim=2)
        return torch.where(weight_sum > 0.0, pooled, fallback)

    def embed(
        self,
        features: torch.Tensor,
        visibility: torch.Tensor,
        quality: torch.Tensor,
        mask: torch.Tensor,
        motion: torch.Tensor,
        delta_features: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """→ (parts [B,P,D] 归一化, vis [B,P]);gate=0 时等于 generic 基线。

        base 路径永远吃冻结 generic 特征(features);delta 路径吃
        delta_features(微调 backbone 特征,缺省回退 features = 纯 KPR delta)。
        """

        parts, vis = self.base_pool(features, visibility, quality, mask)
        source = features if delta_features is None else delta_features
        kpr_frames = self.fuse_parts(source, visibility)
        motion_frames = nn.functional.gelu(self.motion_proj(motion))
        frames = torch.cat([kpr_frames, motion_frames], dim=-1)
        hidden = nn.functional.gelu(self.proj_norm(self.proj(frames)))
        padding = mask <= 0.0
        hidden = self.encoder(hidden, src_key_padding_mask=padding)
        scores = (hidden * self.query).sum(dim=-1) / math.sqrt(hidden.shape[-1])
        scores = scores.masked_fill(padding, float("-inf"))
        attn = torch.softmax(scores, dim=-1)
        pooled = (hidden * attn.unsqueeze(-1)).sum(dim=1)
        delta = self.delta_proj(self.out_norm(pooled))
        corrected = parts + torch.tanh(self.gate) * delta.unsqueeze(1)
        return nn.functional.normalize(corrected, dim=-1), vis

    @staticmethod
    def pair_similarity(
        left_parts: torch.Tensor,
        left_vis: torch.Tensor,
        right_parts: torch.Tensor,
        right_vis: torch.Tensor,
    ) -> torch.Tensor:
        """visibility 积加权 part cosine(= generic KPR side_similarity)。"""

        weights = left_vis * right_vis
        part_scores = (left_parts * right_parts).sum(dim=-1)
        weight_sum = weights.sum(dim=-1)
        weighted = (part_scores * weights).sum(dim=-1) / weight_sum.clamp_min(1e-9)
        fallback = part_scores.mean(dim=-1)
        return torch.where(weight_sum > 0.0, weighted, fallback)

    def final_similarity(
        self,
        left: tuple[torch.Tensor, torch.Tensor],
        right: tuple[torch.Tensor, torch.Tensor],
        pair_feats: torch.Tensor,
    ) -> torch.Tensor:
        """基线相似度 + tanh(pair_gate) 门控的 pair 运动特征修正。"""

        similarity = self.pair_similarity(left[0], left[1], right[0], right[1])
        adjust = torch.tanh(self.pair_mlp(pair_feats)).squeeze(-1)
        return similarity + torch.tanh(self.pair_gate) * adjust

    def pair_logit(
        self,
        left: tuple[torch.Tensor, torch.Tensor],
        right: tuple[torch.Tensor, torch.Tensor],
        pair_feats: torch.Tensor,
    ) -> torch.Tensor:
        return self.final_similarity(left, right, pair_feats) * self.logit_scale.exp()

    def pair_distance(
        self,
        left: tuple[torch.Tensor, torch.Tensor],
        right: tuple[torch.Tensor, torch.Tensor],
        pair_feats: torch.Tensor,
    ) -> torch.Tensor:
        distance = 1.0 - self.final_similarity(left, right, pair_feats)
        return torch.clamp(distance, 0.0, 2.0)


def _load_bound_cache(cache_dir: Path, adapter_manifest_sha256: str) -> tuple[dict, str]:
    """核对单个 cache 的 npz checksum 与它对 adapter manifest 的绑定。"""

    cache_manifest_path = cache_dir / "cache-manifest.json"
    npz_path = cache_dir / "sequence_features.npz"
    if not cache_manifest_path.is_file() or not npz_path.is_file():
        raise TrainError(f"cache is incomplete: {cache_dir}")
    cache_manifest = _load_json(cache_manifest_path, "cache manifest")
    if cache_manifest.get("cache_mode") != "temporal_identity_embedding_cache":
        raise TrainError("input is not a temporal identity embedding cache")
    if (cache_manifest.get("outputs") or {}).get(
        "sequence_features.npz"
    ) != sha256_file(npz_path):
        raise TrainError("cache npz checksum mismatch")
    bound_adapter = (cache_manifest.get("inputs") or {}).get("adapter_manifest") or {}
    if bound_adapter.get("sha256") != adapter_manifest_sha256:
        raise TrainError("cache manifest does not bind this adapter manifest")
    arrays = np.load(npz_path)
    for name in ("features", "visibility", "mask", "quality", "sequence_ids"):
        if name not in arrays:
            raise TrainError(f"cache npz lacks array: {name}")
    return arrays, sha256_file(cache_manifest_path)


def load_number_map(
    package_dir: Path,
    number_assignments_path: Path,
    adapter_manifest: dict,
) -> dict[str, int | None]:
    """sequence → 采信号码;package 绑定 adapter 声明的 seed,assignments 记录 sha。

    assignments 格式:{sample_id: {"number": int|null, ...}};sequence 号码 =
    有效票全体一致才采信(sequence_number 规则)。
    """

    package_manifest_path = package_dir / "manifest.json"
    if not package_manifest_path.is_file():
        raise TrainError(f"package manifest is missing: {package_manifest_path}")
    bound = (adapter_manifest.get("inputs") or {}).get("package") or {}
    if bound.get("manifest_sha256") != sha256_file(package_manifest_path):
        raise TrainError("package does not match the adapter-bound seed manifest")
    package_manifest = _load_json(package_manifest_path, "package manifest")
    outputs = package_manifest.get("outputs") or {}
    sequences_path = package_dir / "sequences.jsonl"
    samples_path = package_dir / "samples.jsonl"
    for name, path in (("sequences.jsonl", sequences_path), ("samples.jsonl", samples_path)):
        if outputs.get(name) != sha256_file(path):
            raise TrainError(f"package output checksum mismatch: {name}")
    if not number_assignments_path.is_file():
        raise TrainError(f"number assignments are missing: {number_assignments_path}")
    assignments = _load_json(number_assignments_path, "number assignments")
    sample_numbers = {}
    for row in _load_rows(samples_path, "package samples"):
        source_id = row.get("source_sample_id")
        entry = assignments.get(source_id)
        number = entry.get("number") if isinstance(entry, dict) else None
        if not isinstance(number, int) or number < 0:
            number = None
        sample_numbers[row.get("dataset_sample_id")] = number
    numbers: dict[str, int | None] = {}
    for row in _load_rows(sequences_path, "package sequences"):
        sequence_id = row.get("sequence_id")
        numbers[sequence_id] = sequence_number(
            [sample_numbers.get(sample_id) for sample_id in row.get("sample_ids") or []]
        )
    return numbers


def load_bound_inputs(
    cache_dir: Path,
    dataset_dir: Path,
    delta_cache_dir: Path | None = None,
    package_dir: Path | None = None,
    number_assignments_path: Path | None = None,
) -> dict:
    """核对 cache(+可选 delta cache/号码)与 adapter 输出的 checksum 绑定链。"""

    adapter_manifest_path = dataset_dir / "manifest.json"
    labels_path = dataset_dir / "private_labels.jsonl"
    sequences_path = dataset_dir / "dataset_sequences.jsonl"
    if (
        not adapter_manifest_path.is_file()
        or not labels_path.is_file()
        or not sequences_path.is_file()
    ):
        raise TrainError(f"adapter dataset is incomplete: {dataset_dir}")
    adapter_manifest = _load_json(adapter_manifest_path, "adapter manifest")
    if adapter_manifest.get("mode") != "training":
        raise TrainError("adapter dataset is not training mode")
    if (adapter_manifest.get("outputs") or {}).get(
        "private_labels.jsonl"
    ) != sha256_file(labels_path):
        raise TrainError("adapter private_labels checksum mismatch")
    if (adapter_manifest.get("outputs") or {}).get(
        "dataset_sequences.jsonl"
    ) != sha256_file(sequences_path):
        raise TrainError("adapter dataset_sequences checksum mismatch")
    adapter_sha256 = sha256_file(adapter_manifest_path)
    arrays, cache_manifest_sha256 = _load_bound_cache(cache_dir, adapter_sha256)
    delta_arrays = None
    delta_cache_manifest_sha256 = None
    if delta_cache_dir is not None:
        delta_arrays, delta_cache_manifest_sha256 = _load_bound_cache(
            delta_cache_dir, adapter_sha256
        )
        if delta_arrays["sequence_ids"].tolist() != arrays["sequence_ids"].tolist():
            raise TrainError("delta cache sequence_ids do not match base cache")
        if not np.array_equal(delta_arrays["mask"], arrays["mask"]):
            raise TrainError("delta cache mask does not match base cache")
    motion = build_motion_context(
        _load_rows(sequences_path, "adapter sequences"), arrays
    )
    numbers: dict[str, int | None] = {}
    if package_dir is not None or number_assignments_path is not None:
        if package_dir is None or number_assignments_path is None:
            raise TrainError("package and number-assignments must be given together")
        numbers = load_number_map(
            package_dir, number_assignments_path, adapter_manifest
        )
    for sequence_id, entry in motion.items():
        entry["number"] = numbers.get(sequence_id)
    return {
        "adapter_manifest_sha256": adapter_sha256,
        "arrays": arrays,
        "cache_manifest_sha256": cache_manifest_sha256,
        "delta_arrays": delta_arrays,
        "delta_cache_manifest_sha256": delta_cache_manifest_sha256,
        "labels": _load_rows(labels_path, "adapter private labels"),
        "motion": motion,
        "number_assignments_sha256": (
            sha256_file(number_assignments_path)
            if number_assignments_path is not None
            else None
        ),
    }


def load_handcrafted_pair_features(
    path: Path,
) -> tuple[list[str], dict[str, list[float | None]]]:
    """读取手工 pair 特征 sidecar(build_handcrafted_pair_features.py 产物)。"""

    payload = _load_json(path, "handcrafted pair features")
    if payload.get("feature_mode") != "handcrafted_pair_distances":
        raise TrainError("input is not a handcrafted pair distances file")
    names = payload.get("features")
    pairs = payload.get("pairs")
    if (
        not isinstance(names, list)
        or not names
        or any(not isinstance(name, str) for name in names)
        or not isinstance(pairs, dict)
        or not pairs
    ):
        raise TrainError("handcrafted pair features file is malformed")
    raw: dict[str, list[float | None]] = {}
    for pair_id, values in pairs.items():
        if not isinstance(values, dict) or set(values) != set(names):
            raise TrainError(f"handcrafted features malformed for pair: {pair_id}")
        row: list[float | None] = []
        for name in names:
            value = values[name]
            if value is not None and not isinstance(value, (int, float)):
                raise TrainError(f"handcrafted feature not number/null: {pair_id}")
            row.append(None if value is None else float(value))
        raw[pair_id] = row
    return names, raw


def impute_handcrafted_features(
    names: list[str],
    raw: dict[str, list[float | None]],
    train_pairs: list[dict],
    required_pairs: list[dict],
) -> tuple[dict[str, list[float]], list[float]]:
    """缺值用 train split 各维中位数填补(tune 不参与统计,防泄漏);缺 pair 失败关闭。"""

    missing = [pair["pair_id"] for pair in required_pairs if pair["pair_id"] not in raw]
    if missing:
        raise TrainError(f"handcrafted features lack pairs: {missing[:3]}")
    medians = []
    for dim, name in enumerate(names):
        values = [
            raw[pair["pair_id"]][dim]
            for pair in train_pairs
            if raw[pair["pair_id"]][dim] is not None
        ]
        if not values:
            raise TrainError(f"handcrafted feature entirely missing on train: {name}")
        medians.append(float(np.median(values)))
    extras = {}
    for pair in required_pairs:
        row = raw[pair["pair_id"]]
        extras[pair["pair_id"]] = [
            medians[dim] if value is None else float(value)
            for dim, value in enumerate(row)
        ]
    return extras, medians


def _side_state(observations: list[dict]) -> dict:
    """单侧几何状态:中心/尺寸(中位 box 对角线归一)、帧号、速度。"""

    boxes = np.asarray([obs["bbox"] for obs in observations], dtype=np.float64)
    frames = np.asarray(
        [float(obs["frame_idx"]) for obs in observations], dtype=np.float64
    )
    if boxes.ndim != 2 or boxes.shape[1] != 4 or (boxes[:, 2:] <= boxes[:, :2]).any():
        raise TrainError("observation has invalid bbox")
    if np.diff(frames).min(initial=1.0) <= 0.0:
        raise TrainError("observation frames are not strictly increasing")
    width = boxes[:, 2] - boxes[:, 0]
    height = boxes[:, 3] - boxes[:, 1]
    scale = float(np.median(np.hypot(width, height)))
    if not np.isfinite(scale) or scale <= 0.0:
        raise TrainError("observation bbox scale is degenerate")
    center = np.stack(
        [(boxes[:, 0] + boxes[:, 2]) / 2.0, (boxes[:, 1] + boxes[:, 3]) / 2.0], axis=1
    )
    dt = np.diff(frames)
    velocity = np.diff(center, axis=0) / dt[:, None] if len(frames) > 1 else None
    return {
        "area": width * height,
        "center": center,
        "frames": frames,
        "height": height,
        "scale": scale,
        "velocity": velocity,
        "width": width,
    }


def sequence_motion_channels(observations: list[dict]) -> np.ndarray:
    """逐帧运动通道 [WINDOW, 12];掩码帧为 0,速度/加速度按实际帧间隔 dt 加权。

    通道:0-1 相对中心(首帧为原点)/scale,2-3 宽/高 /scale,4-5 速度 vx/vy
    (首帧 0),6 速率,7-8 加速度(次帧起,前补 0),9 log 面积变化率,
    10-11 运动方向单位向量(静止为 0)。
    """

    out = np.zeros((WINDOW, MOTION_CHANNELS), dtype=np.float32)
    if not 1 <= len(observations) <= WINDOW:
        raise TrainError("observation count outside window contract")
    state = _side_state(observations)
    n = len(observations)
    pos = state["center"] / state["scale"] - state["center"][0] / state["scale"]
    out[:n, 0:2] = pos
    out[:n, 2] = state["width"] / state["scale"]
    out[:n, 3] = state["height"] / state["scale"]
    if state["velocity"] is not None:
        velocity = state["velocity"] / state["scale"]
        out[1:n, 4:6] = velocity
        out[1:n, 6] = np.hypot(velocity[:, 0], velocity[:, 1])
        if n > 2:
            dt = np.diff(state["frames"])[1:]
            out[2:n, 7:9] = np.diff(velocity, axis=0) / dt[:, None]
        log_area = np.log(np.maximum(state["area"], 1e-6))
        out[1:n, 9] = np.diff(log_area) / np.diff(state["frames"])
        speed = out[1:n, 6]
        moving = speed > 1e-9
        out[1:n, 10:12][moving] = velocity[moving] / speed[moving, None]
    return out


def _mean_velocity(state: dict, tail: int | None = None) -> np.ndarray:
    velocity = state["velocity"]
    if velocity is None or velocity.size == 0:
        return np.zeros(2)
    if tail is not None:
        velocity = velocity[-tail:]
    return velocity.mean(axis=0)


def _mean_turning_angle(state: dict) -> float:
    velocity = state["velocity"]
    if velocity is None or len(velocity) < 2:
        return 0.0
    angles = []
    for prev, curr in zip(velocity[:-1], velocity[1:]):
        denom = np.hypot(*prev) * np.hypot(*curr)
        if denom <= 1e-9:
            continue
        cosine = float(np.clip(np.dot(prev, curr) / denom, -1.0, 1.0))
        angles.append(math.acos(cosine))
    return float(np.mean(angles)) if angles else 0.0


def pair_motion_features(
    left_observations: list[dict],
    right_observations: list[dict],
    number_flags: tuple[float, float, float] = (0.0, 0.0, 0.0),
) -> np.ndarray:
    """pair 级运动特征 [11]:连接外推误差 + 运动统计差异 + 号码三档。

    0 端点距离(左末帧中心→右首帧中心,pair 几何均值尺度归一);
    1 带符号帧间隔 sign(gap)*log1p(|gap|)(同帧难负 gap≤0);
    2 连接外推误差(左末段 ≤3 步均速外推 gap 帧预测右首帧位置的偏差,
      gap≤0 时退化为端点距离);
    3 平均速率差绝对值(各自尺度归一);4 平均速度方向余弦;
    5 平均转向角(曲率)差绝对值;6 log 面积比(中位);
    7 两侧平均速率的均值(上下文);
    8-10 号码三档 one-hot:[两侧均有可信号码, 同号(强 same 证据),
      异号(强 different 证据)];无号码/无数据 → (0,0,0) 回退外观。
    """

    left = _side_state(left_observations)
    right = _side_state(right_observations)
    pair_scale = math.sqrt(left["scale"] * right["scale"])
    gap = float(right["frames"][0] - left["frames"][-1])
    start_distance = float(
        np.hypot(*(left["center"][-1] - right["center"][0])) / pair_scale
    )
    if gap > 0.0:
        extrapolated = left["center"][-1] + _mean_velocity(left, tail=3) * gap
        extrapolation_error = float(
            np.hypot(*(extrapolated - right["center"][0])) / pair_scale
        )
    else:
        extrapolation_error = start_distance
    speed_left = float(np.hypot(*_mean_velocity(left)) / left["scale"])
    speed_right = float(np.hypot(*_mean_velocity(right)) / right["scale"])
    vl = _mean_velocity(left)
    vr = _mean_velocity(right)
    denom = np.hypot(*vl) * np.hypot(*vr)
    direction_cosine = float(np.dot(vl, vr) / denom) if denom > 1e-9 else 0.0
    curvature_diff = abs(_mean_turning_angle(left) - _mean_turning_angle(right))
    area_ratio = math.log(
        max(float(np.median(left["area"])), 1e-6)
        / max(float(np.median(right["area"])), 1e-6)
    )
    if len(number_flags) != 3:
        raise TrainError("number_flags must be a 3-tuple")
    return np.asarray(
        [
            start_distance,
            math.copysign(math.log1p(abs(gap)), gap),
            extrapolation_error,
            abs(speed_left - speed_right),
            direction_cosine,
            curvature_diff,
            area_ratio,
            (speed_left + speed_right) / 2.0,
            float(number_flags[0]),
            float(number_flags[1]),
            float(number_flags[2]),
        ],
        dtype=np.float32,
    )


def sequence_number(sample_numbers: list[int | None]) -> int | None:
    """序列号码:有效票(非 None)全体一致才采信,冲突/全缺 → None。"""

    valid = [number for number in sample_numbers if isinstance(number, int) and number >= 0]
    if not valid:
        return None
    if len(set(valid)) != 1:
        return None
    return valid[0]


def pair_number_flags(
    left_number: int | None, right_number: int | None
) -> tuple[float, float, float]:
    """三档:两侧均有号 → 同号 (1,1,0) / 异号 (1,0,1);否则 (0,0,0) 回退外观。"""

    if left_number is None or right_number is None:
        return (0.0, 0.0, 0.0)
    if left_number == right_number:
        return (1.0, 1.0, 0.0)
    return (1.0, 0.0, 1.0)


def build_motion_context(sequences: list[dict], arrays: dict) -> dict:
    """按 npz sequence_ids 顺序对齐运动通道;帧数与 mask 不一致即失败关闭。"""

    by_id = {}
    for sequence in sequences:
        sequence_id = sequence.get("sequence_id")
        observations = sequence.get("observations")
        if not isinstance(sequence_id, str) or not isinstance(observations, list):
            raise TrainError("adapter sequence row is malformed")
        by_id[sequence_id] = {
            "channels": sequence_motion_channels(observations),
            "observations": observations,
        }
    context = {}
    for idx, sequence_id in enumerate(arrays["sequence_ids"].tolist()):
        entry = by_id.get(str(sequence_id))
        if entry is None:
            raise TrainError(f"cache sequence missing from adapter view: {sequence_id}")
        real = int(arrays["mask"][idx].sum())
        if real != len(entry["observations"]):
            raise TrainError(f"motion/mask frame count mismatch: {sequence_id}")
        context[str(sequence_id)] = entry
    return context


def sequence_index(arrays: dict) -> dict[str, int]:
    return {
        str(sequence_id): idx
        for idx, sequence_id in enumerate(arrays["sequence_ids"].tolist())
    }


def augment_mask(
    mask: torch.Tensor,
    generator: torch.Generator,
    frame_dropout: float,
    min_frames: int,
) -> torch.Tensor:
    """帧级增强:随机连续裁剪(≥8 帧)+ 帧 dropout(保底 min_frames)。"""

    augmented = torch.zeros_like(mask)
    for idx in range(mask.shape[0]):
        real = int(mask[idx].sum().item())
        if real < 1:
            raise TrainError("sequence has no real frames")
        if real > 8:
            length = int(torch.randint(8, real + 1, (1,), generator=generator).item())
            start = int(
                torch.randint(0, real - length + 1, (1,), generator=generator).item()
            )
        else:
            length, start = real, 0
        keep = torch.zeros(real, dtype=torch.bool)
        keep[start : start + length] = True
        if frame_dropout > 0.0:
            drop = torch.rand(real, generator=generator) < frame_dropout
            keep &= ~drop
            kept_count = int(keep.sum().item())
            if kept_count < min_frames:
                candidates = (~keep).nonzero(as_tuple=True)[0]
                need = min(min_frames - kept_count, candidates.numel())
                perm = torch.randperm(candidates.numel(), generator=generator)[:need]
                keep[candidates[perm]] = True
        augmented[idx, :real] = keep.to(mask.dtype)
    return augmented


def _batch(arrays: dict, indexes: list[int]) -> tuple[torch.Tensor, ...]:
    return (
        torch.from_numpy(arrays["features"][indexes]),
        torch.from_numpy(arrays["visibility"][indexes]),
        torch.from_numpy(arrays["quality"][indexes]),
        torch.from_numpy(arrays["mask"][indexes]),
    )


def _motion_batch(motion: dict, sequence_ids: list[str]) -> torch.Tensor:
    return torch.from_numpy(
        np.stack([motion[sequence_id]["channels"] for sequence_id in sequence_ids])
    )


def _pair_feature_tensor(
    motion: dict, pairs: list[dict], extras: dict[str, list[float]] | None = None
) -> torch.Tensor:
    rows = []
    for pair in pairs:
        left_entry = motion[pair["left_sequence_id"]]
        right_entry = motion[pair["right_sequence_id"]]
        flags = pair_number_flags(
            left_entry.get("number"), right_entry.get("number")
        )
        base = pair_motion_features(
            left_entry["observations"], right_entry["observations"], flags
        )
        if extras is not None:
            extra = extras.get(pair["pair_id"])
            if extra is None:
                raise TrainError(f"pair lacks handcrafted features: {pair['pair_id']}")
            base = np.concatenate([base, np.asarray(extra, dtype=np.float32)])
        rows.append(base)
    return torch.from_numpy(np.stack(rows))


def compute_pair_distances(
    model: TemporalIdentityHead,
    arrays: dict,
    pairs: list[dict],
    seq_index: dict[str, int],
    motion: dict,
    delta_arrays: dict | None = None,
    extras: dict[str, list[float]] | None = None,
) -> list[dict]:
    model.eval()
    results = []
    id_list = [str(sequence_id) for sequence_id in arrays["sequence_ids"].tolist()]
    with torch.inference_mode():
        for pair in pairs:
            left = seq_index.get(pair["left_sequence_id"])
            right = seq_index.get(pair["right_sequence_id"])
            if left is None or right is None:
                raise TrainError(f"pair references unknown sequence: {pair['pair_id']}")
            features, visibility, quality, mask = _batch(arrays, [left, right])
            delta_features = (
                torch.from_numpy(delta_arrays["features"][[left, right]])
                if delta_arrays is not None
                else None
            )
            motion_batch = _motion_batch(
                motion, [id_list[left], id_list[right]]
            )
            pair_feats = _pair_feature_tensor(motion, [pair], extras)
            left_embed = model.embed(
                features[0:1],
                visibility[0:1],
                quality[0:1],
                mask[0:1],
                motion_batch[0:1],
                None if delta_features is None else delta_features[0:1],
            )
            right_embed = model.embed(
                features[1:2],
                visibility[1:2],
                quality[1:2],
                mask[1:2],
                motion_batch[1:2],
                None if delta_features is None else delta_features[1:2],
            )
            distance = float(
                model.pair_distance(left_embed, right_embed, pair_feats).item()
            )
            results.append(
                {
                    "distance": round(distance, 6),
                    "label": pair["label"],
                    "number_flags": list(
                        pair_feats[0, 8:11].int().tolist()
                    ),
                    "pair_id": pair["pair_id"],
                }
            )
    return results


def _best_epoch(curve: list[dict]) -> dict | None:
    eligible = [row for row in curve if row["tune_merge_errors"] == 0]
    if not eligible:
        return None
    return max(
        eligible,
        key=lambda row: (row["tune_auc"], -row["tune_split_errors"], -row["epoch"]),
    )


def select_checkpoint(curve: list[dict]) -> dict:
    """tune AUC 最高且错并=0;并列取错拆少;再并列取早 epoch。无可行解失败关闭。"""

    best = _best_epoch(curve)
    if best is None:
        raise TrainError(
            "no epoch satisfies the frozen selection rule (tune merge_errors == 0)"
        )
    return best


def train(args: argparse.Namespace) -> dict:
    output: Path = args.output
    if output.exists():
        raise FileExistsError(f"output already exists: {output}")
    inputs = load_bound_inputs(
        args.cache,
        args.dataset,
        delta_cache_dir=args.delta_cache,
        package_dir=args.package,
        number_assignments_path=args.number_assignments,
    )
    arrays = inputs["arrays"]
    delta_arrays = inputs["delta_arrays"]
    seq_index = sequence_index(arrays)
    labels = inputs["labels"]
    train_pairs = sorted(
        (row for row in labels if row.get("split") == "train"),
        key=lambda row: row["pair_id"],
    )
    tune_pairs = sorted(
        (row for row in labels if row.get("split") == "tune"),
        key=lambda row: row["pair_id"],
    )
    if not train_pairs or not tune_pairs:
        raise TrainError("adapter labels lack train/tune pairs")
    for pair in train_pairs + tune_pairs:
        for key in ("left_sequence_id", "right_sequence_id", "label"):
            if pair.get(key) is None:
                raise TrainError(f"adapter label row lacks {key}: {pair.get('pair_id')}")

    torch.manual_seed(args.seed)
    torch.set_num_threads(args.cpu_threads)
    generator = torch.Generator().manual_seed(args.seed + 1)

    # 手工确定性 pair 特征(build_handcrafted_pair_features.py sidecar):
    # 拼进 pair MLP 输入维;缺值只用 train split 中位数填补。
    extras = None
    handcrafted_names: list[str] = []
    handcrafted_medians: list[float] = []
    pair_features_sha256 = None
    pair_feature_dim = PAIR_FEATURES
    if args.pair_features is not None:
        if not args.pair_features.is_file():
            raise TrainError(f"pair features file is missing: {args.pair_features}")
        handcrafted_names, handcrafted_raw = load_handcrafted_pair_features(
            args.pair_features
        )
        extras, handcrafted_medians = impute_handcrafted_features(
            handcrafted_names, handcrafted_raw, train_pairs, train_pairs + tune_pairs
        )
        pair_features_sha256 = sha256_file(args.pair_features)
        pair_feature_dim = PAIR_FEATURES + len(handcrafted_names)

    model = TemporalIdentityHead(
        dim=args.dim,
        heads=args.heads,
        ff_dim=args.ff_dim,
        dropout=args.dropout,
        pair_features=pair_feature_dim,
    )
    param_count = sum(p.numel() for p in model.parameters())
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.lr, weight_decay=args.weight_decay
    )
    loss_fn = nn.BCEWithLogitsLoss()

    train_indexes = []
    targets = []
    for pair in train_pairs:
        left = seq_index.get(pair["left_sequence_id"])
        right = seq_index.get(pair["right_sequence_id"])
        if left is None or right is None:
            raise TrainError(f"pair references unknown sequence: {pair['pair_id']}")
        train_indexes.append((left, right))
        targets.append(1.0 if pair["label"] == LABEL_SAME else 0.0)
    target_tensor = torch.tensor(targets)
    motion = inputs["motion"]
    id_list = [str(sequence_id) for sequence_id in arrays["sequence_ids"].tolist()]
    train_pair_feats = _pair_feature_tensor(motion, train_pairs, extras)

    def tune_row(epoch: int, train_loss: float | None) -> dict:
        tune_scored = compute_pair_distances(
            model, arrays, tune_pairs, seq_index, motion, delta_arrays, extras
        )
        frozen = freeze_threshold(tune_scored)
        return {
            "epoch": epoch,
            "train_loss": round(train_loss, 6) if train_loss is not None else None,
            "tune_auc": round(rank_auc(tune_scored), 6),
            "tune_merge_errors": frozen["merge_errors"],
            "tune_same_recall": frozen["same_recall"],
            "tune_split_errors": frozen["split_errors"],
            "tune_threshold": frozen["distance_threshold"],
        }

    # epoch 0 = 未训练的 baseline 锚(gate=0,等价 generic KPR 时序池化),
    # 同样是候选 checkpoint:选择规则保证最终不比基线差。
    curve: list[dict] = [tune_row(0, None)]
    print(f"epoch 0 {curve[0]}", flush=True)
    best_state: dict | None = None
    if _best_epoch(curve) is not None:
        best_state = {k: v.clone() for k, v in model.state_dict().items()}
    for epoch in range(1, args.epochs + 1):
        model.train()
        order = torch.randperm(len(train_indexes), generator=generator).tolist()
        left_idx = [train_indexes[i][0] for i in order]
        right_idx = [train_indexes[i][1] for i in order]
        features_l, visibility_l, quality_l, mask_l = _batch(arrays, left_idx)
        features_r, visibility_r, quality_r, mask_r = _batch(arrays, right_idx)
        mask_l = augment_mask(mask_l, generator, args.frame_dropout, args.min_frames)
        mask_r = augment_mask(mask_r, generator, args.frame_dropout, args.min_frames)
        motion_l = _motion_batch(motion, [id_list[i] for i in left_idx])
        motion_r = _motion_batch(motion, [id_list[i] for i in right_idx])
        delta_l = (
            torch.from_numpy(delta_arrays["features"][left_idx])
            if delta_arrays is not None
            else None
        )
        delta_r = (
            torch.from_numpy(delta_arrays["features"][right_idx])
            if delta_arrays is not None
            else None
        )
        embedding_l = model.embed(
            features_l, visibility_l, quality_l, mask_l, motion_l, delta_l
        )
        embedding_r = model.embed(
            features_r, visibility_r, quality_r, mask_r, motion_r, delta_r
        )
        logits = model.pair_logit(embedding_l, embedding_r, train_pair_feats[order])
        loss = loss_fn(logits, target_tensor[order])
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        curve.append(tune_row(epoch, float(loss.item())))
        best = _best_epoch(curve)
        if best is not None and best["epoch"] == epoch:
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
        if epoch % 25 == 0:
            print(f"epoch {epoch} {curve[-1]}", flush=True)

    chosen = select_checkpoint(curve)
    if best_state is None:
        raise TrainError("selection rule produced no checkpoint")
    model.load_state_dict(best_state)

    # 冻结阈值:用选中权重在 tune 上重算距离并冻结,保证记录与权重严格一致。
    tune_scored = compute_pair_distances(
        model, arrays, tune_pairs, seq_index, motion, delta_arrays, extras
    )
    frozen = freeze_threshold(tune_scored)
    threshold = frozen["distance_threshold"]
    tune_report = metric_report(tune_scored, threshold)
    tune_confusion = confusion_at(tune_scored, threshold)

    # 同口径对比:v2 vs v1 vs generic 基线(阈值规则同为 zero_merge_max_recall,
    # 各自在 tune 上独立冻结)。
    generic_pairs = []
    for pair in tune_pairs:
        generic = pair.get("generic_kpr_distance")
        if not isinstance(generic, (int, float)):
            raise TrainError(f"tune pair lacks generic_kpr_distance: {pair['pair_id']}")
        generic_pairs.append(
            {
                "distance": float(generic),
                "label": pair["label"],
                "pair_id": pair["pair_id"],
            }
        )
    generic_frozen = freeze_threshold(generic_pairs)
    generic_report = metric_report(
        generic_pairs, generic_frozen["distance_threshold"]
    )
    comparison_models = {
        "generic_kpr_baseline": {
            "auc": generic_report["auc"],
            "confusion": generic_report["confusion"],
            "threshold": generic_frozen["distance_threshold"],
            "threshold_rule": generic_frozen["rule"],
        },
        args.self_label: {
            "auc": tune_report["auc"],
            "confusion": tune_confusion,
            "threshold": threshold,
            "threshold_rule": frozen["rule"],
        },
    }
    tune_games = sorted(
        {str(pair["game_id"]) for pair in tune_pairs if pair.get("game_id")}
    )
    test_games = sorted(
        {
            str(row["game_id"])
            for row in labels
            if row.get("split") == "test" and row.get("game_id")
        }
    )
    comparison: dict = {
        "note": (
            f"同一 tune 集({'+'.join(tune_games) or 'unknown'},"
            f"{len(tune_pairs)} 对)、同一阈值冻结规则;各自独立冻结阈值"
        ),
        "schema_version": 1,
    }
    if args.v1_tune_report is not None:
        if not args.v1_tune_report.is_file():
            raise TrainError(f"v1 tune report is missing: {args.v1_tune_report}")
        v1_report = _load_json(args.v1_tune_report, "v1 tune report")
        comparison_models[args.comparison_label] = {
            "auc": v1_report.get("auc"),
            "confusion": v1_report.get("confusion"),
            "report_sha256": sha256_file(args.v1_tune_report),
            "threshold": v1_report.get("threshold"),
            "threshold_rule": "zero_merge_max_recall",
        }
    comparison["models"] = dict(sorted(comparison_models.items()))

    output.mkdir(parents=True)
    weights_path = output / "head-weights.pt"
    torch.save(model.state_dict(), weights_path)
    threshold_payload = {
        "distance_threshold": threshold,
        "frozen_on": "tune",
        "rule": frozen["rule"],
        "schema_version": 1,
        "tune_confusion": tune_confusion,
    }
    write_json(output / "threshold.json", threshold_payload)
    write_jsonl(
        output / "tune-distances.jsonl",
        [
            {"distance": row["distance"], "pair_id": row["pair_id"], "split": "tune"}
            for row in tune_scored
        ],
    )
    write_json(output / "tune-report.json", tune_report)
    write_json(output / "tune-comparison.json", comparison)
    record = {
        "bindings": {
            "adapter_manifest_sha256": inputs["adapter_manifest_sha256"],
            "cache_manifest_sha256": inputs["cache_manifest_sha256"],
            "delta_cache_manifest_sha256": inputs["delta_cache_manifest_sha256"],
            "number_assignments_sha256": inputs["number_assignments_sha256"],
            "pair_features_sha256": pair_features_sha256,
        },
        "checkpoint_selection_rule": (
            "tune AUC 最高且 tune 错并=0;并列取错拆少;再并列取早 epoch;"
            "epoch 0(未训练 baseline 锚)同为候选"
        ),
        "chosen_epoch": chosen["epoch"],
        "config": {
            "device": "cpu",
            "dim": args.dim,
            "dropout": args.dropout,
            "epochs": args.epochs,
            "ff_dim": args.ff_dim,
            "frame_dropout": args.frame_dropout,
            "heads": args.heads,
            "lr": args.lr,
            "min_frames": args.min_frames,
            "pair_features": pair_feature_dim,
            "seed": args.seed,
            "weight_decay": args.weight_decay,
        },
        "curve": curve,
        "data_discipline": (
            "训练只用 train;checkpoint/阈值只用 tune;"
            f"test({'+'.join(test_games) or 'unknown'})已封存,"
            "本脚本未读取未推断"
        ),
        "model": {
            "architecture": (
                "baseline-anchored residual head with motion+finetune fusion: "
                "base = generic KPR temporal pool on FROZEN features "
                "(quality-weighted frame pool → part L2 normalize → "
                "visibility-product-weighted part cosine); delta = (visibility "
                "fusion of delta_features (finetuned backbone when --delta-cache "
                "is given, else frozen) ‖ motion-channel proj 12→32) → "
                "Linear(544→d)+LayerNorm+GELU → 1-layer TransformerEncoder"
                "(norm_first) → learned-query attention pooling → "
                "Linear(d→512), gated by tanh(gate) init 0; pair-level features "
                "(11d: 8 motion + 3 number-tier one-hot) → MLP → "
                "tanh(pair_gate) init 0 similarity adjustment; "
                "epoch 0 ≡ generic KPR baseline; "
                "distance = clamp(1 - sim, 0, 2), logit = sim*exp(scale), BCE"
            ),
            "motion_channels": [
                "rel_center_x/scale", "rel_center_y/scale", "width/scale",
                "height/scale", "v_x", "v_y", "speed", "a_x", "a_y",
                "dlog_area", "dir_x", "dir_y",
            ],
            "pair_features": [
                "endpoint_distance", "signed_log_frame_gap",
                "connection_extrapolation_error", "mean_speed_diff",
                "direction_cosine", "curvature_diff", "log_area_ratio",
                "mean_speed_context", "number_present", "number_same",
                "number_different",
            ]
            + handcrafted_names,
            "pair_features_handcrafted_medians_train": handcrafted_medians,
            "param_count": param_count,
        },
        "next_evaluation_recommendation": (
            "若本次 run 的正式考核未过:按合同 test 已看即封存,下次必须新 "
            "unseen 素材进场(train/tune/test 重新切分);选择/阈值规则不变。"
            "历次 run 显示 44-75 对 train 下后段 epoch 必过拟合、增益只来自"
            "前段 epoch,瓶颈在训练对数而非容量——能合并多场把 train 扩到 "
            "100+ 对之前,不建议再加结构;新素材就绪后直接用本结构"
            "(锚定残差 + 运动融合)重训并一次性考核。"
        ),
        "schema_version": 1,
        "threshold_freeze_rule": frozen["rule"],
        "tune_summary": {
            "auc": tune_report["auc"],
            "confusion": tune_confusion,
            "threshold": threshold,
        },
    }
    write_json(output / "training-record.json", record)
    manifest_inputs = {
        "adapter_manifest": {
            "path": str(args.dataset / "manifest.json"),
            "sha256": inputs["adapter_manifest_sha256"],
        },
        "cache_manifest": {
            "path": str(args.cache / "cache-manifest.json"),
            "sha256": inputs["cache_manifest_sha256"],
        },
    }
    if inputs["delta_cache_manifest_sha256"] is not None:
        manifest_inputs["delta_cache_manifest"] = {
            "path": str(args.delta_cache / "cache-manifest.json"),
            "sha256": inputs["delta_cache_manifest_sha256"],
        }
    if inputs["number_assignments_sha256"] is not None:
        manifest_inputs["number_assignments"] = {
            "path": str(args.number_assignments),
            "sha256": inputs["number_assignments_sha256"],
        }
    if pair_features_sha256 is not None:
        manifest_inputs["pair_features"] = {
            "path": str(args.pair_features),
            "sha256": pair_features_sha256,
        }
    manifest = {
        "competition": "CBA",
        "gold_eligible": False,
        "inputs": manifest_inputs,
        "model_mode": "temporal_identity_motion_head_v1",
        "outputs": {
            name: sha256_file(output / name)
            for name in (
                "head-weights.pt",
                "threshold.json",
                "training-record.json",
                "tune-comparison.json",
                "tune-distances.jsonl",
                "tune-report.json",
            )
        },
        "production_change_allowed": False,
        "runtime": {
            "device": "cpu",
            "numpy": np.__version__,
            "torch": torch.__version__,
        },
        "schema_version": 1,
        "summary": {
            "chosen_epoch": chosen["epoch"],
            "param_count": param_count,
            "tune_auc": tune_report["auc"],
            "tune_merge_errors": tune_confusion["merge_errors"],
            "tune_split_errors": tune_confusion["split_errors"],
        },
        "training_allowed": True,
    }
    write_json(output / "manifest.json", manifest)
    return manifest


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", required=True, type=Path)
    parser.add_argument("--dataset", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--epochs", type=int, default=DEFAULTS["epochs"])
    parser.add_argument("--lr", type=float, default=DEFAULTS["lr"])
    parser.add_argument("--weight-decay", type=float, default=DEFAULTS["weight_decay"])
    parser.add_argument("--seed", type=int, default=DEFAULTS["seed"])
    parser.add_argument("--dim", type=int, default=DEFAULTS["dim"])
    parser.add_argument("--heads", type=int, default=DEFAULTS["heads"])
    parser.add_argument("--ff-dim", type=int, default=DEFAULTS["ff_dim"])
    parser.add_argument("--dropout", type=float, default=DEFAULTS["dropout"])
    parser.add_argument("--frame-dropout", type=float, default=DEFAULTS["frame_dropout"])
    parser.add_argument("--min-frames", type=int, default=DEFAULTS["min_frames"])
    parser.add_argument("--cpu-threads", type=int, default=4)
    parser.add_argument("--v1-tune-report", type=Path, default=None)
    parser.add_argument("--comparison-label", default="v1_kpr_only_head")
    parser.add_argument("--self-label", default="v2_motion_head")
    parser.add_argument("--delta-cache", type=Path, default=None)
    parser.add_argument("--package", type=Path, default=None)
    parser.add_argument("--number-assignments", type=Path, default=None)
    parser.add_argument(
        "--pair-features",
        type=Path,
        default=None,
        help="手工确定性 pair 特征 sidecar(build_handcrafted_pair_features.py "
        "产物);给出时拼进 pair MLP 输入维,缺值用 train split 中位数填补",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        manifest = train(args)
    except (
        TrainError,
        FileExistsError,
        FileNotFoundError,
        ValueError,
        json.JSONDecodeError,
    ) as exc:
        print(str(exc), file=sys.stderr)
        return 2
    print(json.dumps(manifest["summary"], sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
