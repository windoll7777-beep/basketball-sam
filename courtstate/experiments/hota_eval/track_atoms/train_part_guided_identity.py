"""Train the part-guided identity encoder with supervised contrastive loss.

首个可训练版本(part-guided identity learning):10 个关键点锚定 patch
(part_guided_patches.py)过共享小 CNN + 位置 embedding → 每位置 64d
embedding → mask 加权均值成帧 embedding;SupCon(同组件为正,异组件为负,
同场同队组件天然是最重要的负例)。段 embedding(评估时)= 段内帧
embedding 均值再归一化。

小数据纪律:~70 组件量级,模型 <2M 参数;增广 = 36→32 随机平移 crop +
水平翻转(左右位置互换)+ 颜色抖动。监控量:每 epoch 的 train loss 与
固定探针批的同/异组件余弦差(pos_gap),用来判断模型到底学没学到东西。

数据绑定:输入为 build_part_guided_patch_cache.py 的 train 模式缓存
(npz + index.jsonl + cache-manifest.json),逐 sha256 校验,fail-closed。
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

from part_guided_patches import POSITIONS, flip_patches

NUM_POSITIONS = len(POSITIONS)
DEFAULTS = {
    "batch_components": 14,
    "embed_dim": 64,
    "epochs": 150,
    "lr": 3e-4,
    "samples_per_component": 6,
    "seed": 20260805,
    "size": 32,
    "temperature": 0.1,
    "weight_decay": 1e-4,
    "width": 32,
}


class TrainError(Exception):
    """输入缺失、绑定不符或格式非法,失败关闭。"""


# 蒸馏教师:手工确定性特征的 6 个颜色组(与 eval-v2-geo6 的 LR 特征序对应)。
TEACHER_GROUPS = ["shoe", "face", "knee_l", "knee_r", "skin", "upperarm"]
TEACHER_FIELDS = {
    "shoe": "shoe_lab",
    "face": "face_lab",
    "knee_l": "knee_lab_l",
    "knee_r": "knee_lab_r",
    "skin": "skin_lab",
    "upperarm": "upperarm_lab",
}
TEACHER_MIN_GROUPS = 4  # 与 frame_abnormality 的 n>=4 口径一致


def load_distill_teacher(path: Path) -> dict:
    """读取冻结的手工 LR 参数(eval-v2-geo6 形态:coef/mu/sd/features)。"""

    payload = json.loads(path.read_text(encoding="utf-8"))
    model = payload.get("model") or {}
    config = payload.get("config") or {}
    features = config.get("features")
    coef, mu, sd = model.get("coef"), model.get("mu"), model.get("sd")
    if (
        not isinstance(features, list)
        or not all(isinstance(v, list) for v in (coef, mu, sd))
        or not (len(features) == len(coef) == len(mu) == len(sd))
    ):
        raise TrainError(f"distill teacher is malformed: {path}")
    # 教师特征序(如 d_shoe/d_face/d_knee_r/d_knee_l/d_skin/d_upperarm)
    # 映射到内部组序;只支持颜色组,d_prop/d_appr 拒收。
    mapping = []
    for feature in features:
        if not isinstance(feature, str) or not feature.startswith("d_"):
            raise TrainError(f"unexpected teacher feature: {feature}")
        name = feature[2:]
        if name not in TEACHER_GROUPS:
            raise TrainError(f"unsupported teacher feature: {feature}")
        mapping.append(TEACHER_GROUPS.index(name))
    return {
        "coef": np.asarray(coef, dtype=np.float64),
        "mapping": mapping,
        "mu": np.asarray(mu, dtype=np.float64),
        "sd": np.asarray(sd, dtype=np.float64),
        "sha256": sha256_file(path),
    }


def load_distill_features(paths: list[Path], sample_ids: set[str]) -> dict[str, np.ndarray]:
    """逐观测手工特征向量 [6 组 × 3 Lab],缺组为 NaN;覆盖不足失败关闭。"""

    per_sample: dict[str, np.ndarray] = {}
    for path in paths:
        if not path.is_file():
            raise TrainError(f"distill features file is missing: {path}")
        games = set()
        for row in _load_rows(path, f"distill features {path}"):
            sample_id = row.get("sample_id")
            if not isinstance(sample_id, str) or "::" not in sample_id:
                raise TrainError(f"distill features row has invalid sample_id: {path}")
            if sample_id in per_sample:
                raise TrainError(f"duplicate distill features sample: {sample_id}")
            games.add(sample_id.split("::", 1)[0])
            vector = np.full(len(TEACHER_GROUPS) * 3, np.nan, dtype=np.float64)
            for group_idx, group in enumerate(TEACHER_GROUPS):
                value = row.get(TEACHER_FIELDS[group])
                if isinstance(value, list) and len(value) == 3:
                    vector[group_idx * 3 : group_idx * 3 + 3] = value
            per_sample[sample_id] = vector
        if len(games) != 1:
            raise TrainError(f"distill features file mixes games: {sorted(games)}")
    missing = sample_ids - set(per_sample)
    if missing:
        raise TrainError(f"distill features lack samples: {sorted(missing)[:3]}")
    return per_sample


def teacher_score_matrix(vectors: np.ndarray, teacher: dict) -> tuple[np.ndarray, np.ndarray]:
    """pair 教师分数矩阵:标准化 geo6 距离的冻结 LR 加权和。

    vectors [N, 18](NaN=缺组)→ (scores [N,N], valid [N,N] bool);
    有效组 < TEACHER_MIN_GROUPS 的 pair 置 invalid。
    """

    n = len(vectors)
    scores = np.zeros((n, n), dtype=np.float64)
    valid = np.zeros((n, n), dtype=bool)
    coef = teacher["coef"]
    mu, sd = teacher["mu"], teacher["sd"]
    mapping = teacher["mapping"]
    for i in range(n):
        for j in range(i + 1, n):
            total = 0.0
            valid_groups = 0
            for pos, group_idx in enumerate(mapping):
                a = vectors[i, group_idx * 3 : group_idx * 3 + 3]
                b = vectors[j, group_idx * 3 : group_idx * 3 + 3]
                if np.isnan(a).any() or np.isnan(b).any():
                    continue
                distance = float(np.linalg.norm(a - b))
                total += coef[pos] * (distance - mu[pos]) / sd[pos]
                valid_groups += 1
            if valid_groups >= TEACHER_MIN_GROUPS:
                scores[i, j] = scores[j, i] = total
                valid[i, j] = valid[j, i] = True
    return scores, valid


def distill_loss(
    embeddings: torch.Tensor,
    teacher_scores: torch.Tensor,
    teacher_valid: torch.Tensor,
) -> torch.Tensor:
    """模型 pair 距离与教师分数的 zscore 对齐 MSE(只计有效 pair,i<j)。"""

    n = embeddings.shape[0]
    iu = torch.triu_indices(n, n, offset=1, device=embeddings.device)
    distances = 1.0 - (embeddings @ embeddings.T)[iu[0], iu[1]]
    scores = teacher_scores[iu[0], iu[1]]
    mask = teacher_valid[iu[0], iu[1]]
    if int(mask.sum()) < 8:
        return embeddings.sum() * 0.0
    distances = distances[mask]
    scores = scores[mask]
    distances = (distances - distances.mean()) / (distances.std() + 1e-6)
    scores = (scores - scores.mean()) / (scores.std() + 1e-6)
    return ((distances - scores) ** 2).mean()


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


def _load_rows(path: Path, description: str) -> list[dict]:
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            rows.append(json.loads(line))
    return rows


class PartGuidedEncoder(nn.Module):
    """共享小 CNN + 位置 embedding → 每位置 embedding → mask 均值成帧 embedding。"""

    def __init__(self, width: int = 32, embed_dim: int = 64) -> None:
        super().__init__()

        def block(cin: int, cout: int, stride: int) -> nn.Sequential:
            return nn.Sequential(
                nn.Conv2d(cin, cout, 3, stride=stride, padding=1, bias=False),
                nn.BatchNorm2d(cout),
                nn.GELU(),
            )

        self.backbone = nn.Sequential(
            block(3, width, 2),          # 32 → 16
            block(width, width * 2, 2),  # 16 → 8
            block(width * 2, width * 4, 2),  # 8 → 4
            block(width * 4, width * 4, 1),  # 4 → 4
        )
        self.position_embedding = nn.Parameter(torch.zeros(NUM_POSITIONS, width * 4))
        self.head = nn.Linear(width * 4, embed_dim)
        nn.init.trunc_normal_(self.position_embedding, std=0.02)

    def forward(
        self, patches: torch.Tensor, mask: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """patches [B,P,3,S,S] float(0-1), mask [B,P] → (位置 [B,P,E], 帧 [B,E])。"""

        batch, positions = patches.shape[0], patches.shape[1]
        if positions != NUM_POSITIONS:
            raise TrainError(f"expected {NUM_POSITIONS} positions, got {positions}")
        flat = patches.reshape(batch * positions, *patches.shape[2:])
        features = self.backbone(flat).mean(dim=(2, 3))  # GAP → [B*P, 4w]
        features = features.reshape(batch, positions, -1) + self.position_embedding
        per_position = nn.functional.normalize(self.head(features), dim=-1)
        weights = mask.unsqueeze(-1)
        weight_sum = weights.sum(dim=1).clamp_min(1.0)
        frame = (per_position * weights).sum(dim=1) / weight_sum
        # 全 mask=0 的帧不该出现(cache builder 保证 ≥4 位);仍给确定回退。
        frame = torch.where(
            mask.sum(dim=1, keepdim=True) > 0,
            frame,
            per_position.mean(dim=1),
        )
        return per_position, nn.functional.normalize(frame, dim=-1)


def supcon_loss(
    embeddings: torch.Tensor, labels: torch.Tensor, temperature: float
) -> torch.Tensor:
    """Supervised contrastive(Khossla et al.);同标签为正,其余为负。"""

    n = embeddings.shape[0]
    sim = embeddings @ embeddings.T / temperature
    # 数值稳定:去对角 + 行最大值平移
    sim = sim - sim.max(dim=1, keepdim=True).values.detach()
    self_mask = torch.eye(n, dtype=torch.bool, device=embeddings.device)
    sim = sim.masked_fill(self_mask, float("-inf"))
    pos_mask = (labels.unsqueeze(0) == labels.unsqueeze(1)) & ~self_mask
    log_prob = sim - torch.logsumexp(sim, dim=1, keepdim=True)
    # 自身位 log_prob = -inf;-inf * 0 = nan,先掩掉再加权。
    log_prob = log_prob.masked_fill(self_mask, 0.0)
    pos_count = pos_mask.sum(dim=1)
    anchors = pos_count > 0
    if not anchors.any():
        # 批内无正例(每组件仅 1 帧):零损失,不产生 nan 梯度。
        return embeddings.sum() * 0.0
    loss = -(log_prob * pos_mask).sum(dim=1) / pos_count.clamp_min(1)
    return loss[anchors].mean()


def load_bound_cache(cache_dir: Path) -> dict:
    manifest_path = cache_dir / "cache-manifest.json"
    npz_path = cache_dir / "patches.npz"
    index_path = cache_dir / "index.jsonl"
    for path in (manifest_path, npz_path, index_path):
        if not path.is_file():
            raise TrainError(f"cache is incomplete: {path}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("cache_mode") != "part_guided_patch_cache":
        raise TrainError("input is not a part-guided patch cache")
    if manifest.get("mode") != "train":
        raise TrainError("training requires a train-mode patch cache")
    outputs = manifest.get("outputs") or {}
    if outputs.get("patches.npz") != sha256_file(npz_path):
        raise TrainError("patches npz checksum mismatch")
    if outputs.get("index.jsonl") != sha256_file(index_path):
        raise TrainError("index checksum mismatch")
    index = _load_rows(index_path, "cache index")
    arrays = np.load(npz_path)
    if len(arrays["patches"]) != len(index):
        raise TrainError("npz/index length mismatch")
    for row in index:
        if not row.get("identity_component_id"):
            raise TrainError("train cache index lacks component id")
    return {
        "arrays": arrays,
        "index": index,
        "manifest_sha256": sha256_file(manifest_path),
        "patch_size": int((manifest.get("summary") or {}).get("size", 36)),
    }


def augment(
    patches: np.ndarray, mask: np.ndarray, size: int, rng: np.random.Generator
) -> tuple[np.ndarray, np.ndarray]:
    """36→size 随机平移 crop + 50% 水平翻转(左右互换)+ 颜色抖动。"""

    out = patches
    out_mask = mask
    slack = patches.shape[1] - size
    if slack > 0:
        dy = int(rng.integers(0, slack + 1))
        dx = int(rng.integers(0, slack + 1))
        out = out[:, dy : dy + size, dx : dx + size, :]
    if rng.random() < 0.5:
        out, out_mask = flip_patches(out, out_mask)
    out = out.astype(np.float32) / 255.0
    alpha = rng.uniform(0.8, 1.2)  # 对比度
    beta = rng.uniform(-0.08, 0.08)  # 亮度
    out = np.clip(out * alpha + beta, 0.0, 1.0)
    return out, out_mask


def probe_gap(
    model: nn.Module,
    embeddings: torch.Tensor,
    labels: list[str],
) -> dict:
    """同/异组件余弦差:模型学没学到东西的探针(越大越好)。"""

    sims = embeddings @ embeddings.T
    pos, neg = [], []
    n = len(labels)
    for i in range(n):
        for j in range(i + 1, n):
            (pos if labels[i] == labels[j] else neg).append(float(sims[i, j]))
    return {
        "neg_cos": round(float(np.mean(neg)), 4) if neg else None,
        "pos_cos": round(float(np.mean(pos)), 4) if pos else None,
        "pos_gap": round(float(np.mean(pos) - np.mean(neg)), 4) if pos and neg else None,
    }


def embed_all(
    model: nn.Module,
    patches: np.ndarray,
    mask: np.ndarray,
    size: int,
    device: torch.device,
    batch_size: int = 128,
) -> torch.Tensor:
    model.eval()
    outputs = []
    with torch.no_grad():
        for start in range(0, len(patches), batch_size):
            block = patches[start : start + batch_size]
            block_mask = mask[start : start + batch_size]
            if block.shape[2] != size:  # [B, P, H, W, C]:中心 crop 到 size
                slack = (block.shape[2] - size) // 2
                block = block[:, :, slack : slack + size, slack : slack + size, :]
            tensor = torch.from_numpy(block.astype(np.float32) / 255.0).permute(
                0, 1, 4, 2, 3
            )
            _, frame = model(
                tensor.to(device),
                torch.from_numpy(block_mask).float().to(device),
            )
            outputs.append(frame.cpu())
    model.train()
    return torch.cat(outputs)


def train(args: argparse.Namespace) -> dict:
    output: Path = args.output
    if output.exists():
        raise FileExistsError(f"output already exists: {output}")
    cache = load_bound_cache(args.cache)
    arrays, index = cache["arrays"], cache["index"]
    patches_np, mask_np = arrays["patches"], arrays["mask"]
    labels = [row["identity_component_id"] for row in index]

    # 蒸馏支路(可选):手工 geo6 冻结 LR 分数做 pair 级辅助监督。
    distill_vectors = None
    teacher = None
    distill_feature_shas: list[dict] = []
    if args.distill_weight > 0.0:
        if not args.distill_features or args.distill_teacher is None:
            raise TrainError(
                "distillation requires --distill-features and --distill-teacher"
            )
        teacher = load_distill_teacher(args.distill_teacher)
        per_sample = load_distill_features(
            args.distill_features, {row["sample_id"] for row in index}
        )
        distill_vectors = np.stack(
            [per_sample[row["sample_id"]] for row in index]
        )
        distill_feature_shas = [
            {"path": str(path), "sha256": sha256_file(path)}
            for path in sorted(args.distill_features)
        ]

    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    device = torch.device(args.device)
    model = PartGuidedEncoder(width=args.width, embed_dim=args.embed_dim).to(device)
    param_count = sum(p.numel() for p in model.parameters())
    if param_count >= 2_000_000:
        raise TrainError(f"model too large for the data budget: {param_count}")
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.lr, weight_decay=args.weight_decay
    )

    # PK 采样:P 组件 × K 帧;组件不足 K 帧时有放回。
    by_component: dict[str, list[int]] = {}
    for idx, label in enumerate(labels):
        by_component.setdefault(label, []).append(idx)
    component_ids = sorted(by_component)
    # 同场同队组件是最重要负例:--hard-negative-frac > 0 时,批内首个组件
    # 均匀抽,后续槽位按该概率从同 (game, team) 组件池优先抽。
    component_group = {}
    for row in index:
        component_group.setdefault(
            row["identity_component_id"], (row["game_id"], row.get("source_team"))
        )
    group_pool: dict[tuple, list[int]] = {}
    for pos, component_id in enumerate(component_ids):
        group_pool.setdefault(component_group[component_id], []).append(pos)

    # 固定探针批(每组件前 2 帧),训练前记录初始 gap。
    probe_idx = [idx for label in component_ids for idx in by_component[label][:2]]
    probe_labels = [labels[idx] for idx in probe_idx]
    probe_patches = patches_np[probe_idx]
    probe_mask = mask_np[probe_idx]

    curve = []
    initial = embed_all(model, probe_patches, probe_mask, args.size, device)
    curve.append({"epoch": 0, "train_loss": None,
                  **probe_gap(model, initial, probe_labels)})
    print(f"epoch 0 {curve[0]}", flush=True)

    steps_per_epoch = max(1, len(index) // (args.batch_components * args.samples_per_component))
    total_steps = args.epochs * steps_per_epoch
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(1, total_steps)
    )
    for epoch in range(1, args.epochs + 1):
        epoch_loss = 0.0
        epoch_distill = 0.0
        epoch_steps = 0
        for _ in range(steps_per_epoch):
            n_components = min(args.batch_components, len(component_ids))
            if args.hard_negative_frac > 0.0:
                # 批内首组件均匀抽,后续槽位按 hard_negative_frac 概率从
                # 同 (game, team) 组件池抽(同队同场 = 最重要难负)。
                first = int(rng.integers(0, len(component_ids)))
                chosen = [first]
                same_group = [
                    pos
                    for pos in group_pool[component_group[component_ids[first]]]
                    if pos != first
                ]
                while len(chosen) < n_components:
                    if same_group and rng.random() < args.hard_negative_frac:
                        pick = int(rng.choice(same_group))
                    else:
                        pick = int(rng.integers(0, len(component_ids)))
                    if pick not in chosen:
                        chosen.append(pick)
            else:
                chosen = rng.choice(
                    len(component_ids), size=n_components, replace=False
                ).tolist()
            batch_idx = []
            for component_pos in chosen:
                pool = by_component[component_ids[int(component_pos)]]
                if len(pool) >= args.samples_per_component:
                    batch_idx.extend(
                        rng.choice(pool, size=args.samples_per_component, replace=False).tolist()
                    )
                else:
                    batch_idx.extend(
                        rng.choice(pool, size=args.samples_per_component, replace=True).tolist()
                    )
            augmented = [
                augment(patches_np[i], mask_np[i], args.size, rng) for i in batch_idx
            ]
            batch_patches = np.stack([item[0] for item in augmented])
            batch_mask = np.stack([item[1] for item in augmented])
            tensor = torch.from_numpy(batch_patches).permute(0, 1, 4, 2, 3).to(device)
            mask_tensor = torch.from_numpy(batch_mask).float().to(device)
            _, frame = model(tensor, mask_tensor)
            label_tensor = torch.tensor(
                [component_ids.index(labels[i]) for i in batch_idx], device=device
            )
            loss = supcon_loss(frame, label_tensor, args.temperature)
            distill_value = None
            if distill_vectors is not None:
                scores, valid = teacher_score_matrix(
                    distill_vectors[batch_idx], teacher
                )
                dloss = distill_loss(
                    frame,
                    torch.from_numpy(scores).float().to(device),
                    torch.from_numpy(valid).to(device),
                )
                distill_value = float(dloss.item())
                loss = loss + args.distill_weight * dloss
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            scheduler.step()
            epoch_loss += float(loss.item())
            if distill_value is not None:
                epoch_distill += distill_value
            epoch_steps += 1
        probe = embed_all(model, probe_patches, probe_mask, args.size, device)
        row = {
            "epoch": epoch,
            "train_loss": round(epoch_loss / max(1, epoch_steps), 6),
            **probe_gap(model, probe, probe_labels),
        }
        if distill_vectors is not None:
            row["distill_loss"] = round(epoch_distill / max(1, epoch_steps), 6)
        curve.append(row)
        if epoch % 10 == 0:
            print(f"epoch {epoch} {row}", flush=True)

    output.mkdir(parents=True)
    weights_path = output / "part-encoder-weights.pt"
    torch.save(model.state_dict(), weights_path)
    record = {
        "config": {
            "batch_components": args.batch_components,
            "cache_patch_size": cache["patch_size"],
            "device": args.device,
            "distill_features": distill_feature_shas,
            "distill_teacher": (
                {
                    "path": str(args.distill_teacher),
                    "sha256": teacher["sha256"],
                }
                if teacher is not None
                else None
            ),
            "distill_weight": args.distill_weight,
            "hard_negative_frac": args.hard_negative_frac,
            "embed_dim": args.embed_dim,
            "epochs": args.epochs,
            "lr": args.lr,
            "samples_per_component": args.samples_per_component,
            "seed": args.seed,
            "size": args.size,
            "temperature": args.temperature,
            "weight_decay": args.weight_decay,
            "width": args.width,
        },
        "curve": curve,
        "data_binding": {
            "cache_manifest_sha256": cache["manifest_sha256"],
            "components": len(component_ids),
            "games": sorted({row["game_id"] for row in index}),
            "samples": len(index),
        },
        "model": {
            "architecture": "shared 4-conv CNN(GAP) + learned position embedding "
            "→ per-position Linear→64d L2-norm → masked mean → frame 64d L2-norm; "
            "segment embedding(eval)= 段内帧 embedding 均值再归一化",
            "augmentation": "36→32 random translate crop + hflip(L/R swap) "
            "+ color jitter(α∈[0.8,1.2], β∈[-0.08,0.08])",
            "param_count": param_count,
            "positions": POSITIONS,
        },
        "schema_version": 1,
    }
    write_json(output / "training-record.json", record)
    manifest = {
        "inputs": {
            "cache_manifest": {
                "path": str(args.cache / "cache-manifest.json"),
                "sha256": cache["manifest_sha256"],
            }
        },
        "model_mode": "part_guided_identity_encoder_v1",
        "outputs": {
            "part-encoder-weights.pt": sha256_file(weights_path),
            "training-record.json": sha256_file(output / "training-record.json"),
        },
        "runtime": {"device": args.device, "torch": torch.__version__},
        "schema_version": 1,
        "summary": {
            "components": len(component_ids),
            "final_pos_gap": curve[-1]["pos_gap"],
            "initial_pos_gap": curve[0]["pos_gap"],
            "param_count": param_count,
            "samples": len(index),
        },
    }
    write_json(output / "manifest.json", manifest)
    return manifest


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--epochs", type=int, default=DEFAULTS["epochs"])
    parser.add_argument("--lr", type=float, default=DEFAULTS["lr"])
    parser.add_argument("--weight-decay", type=float, default=DEFAULTS["weight_decay"])
    parser.add_argument("--seed", type=int, default=DEFAULTS["seed"])
    parser.add_argument("--size", type=int, default=DEFAULTS["size"])
    parser.add_argument("--width", type=int, default=DEFAULTS["width"])
    parser.add_argument("--embed-dim", type=int, default=DEFAULTS["embed_dim"])
    parser.add_argument("--temperature", type=float, default=DEFAULTS["temperature"])
    parser.add_argument("--batch-components", type=int, default=DEFAULTS["batch_components"])
    parser.add_argument(
        "--hard-negative-frac",
        type=float,
        default=0.0,
        help="批内后续槽位从同 (game,team) 组件池抽样的概率(0=均匀,v1 行为)",
    )
    parser.add_argument(
        "--distill-features",
        type=Path,
        action="append",
        default=None,
        help="逐观测手工特征 jsonl(可重复,每场一个);配 --distill-weight 使用",
    )
    parser.add_argument(
        "--distill-teacher",
        type=Path,
        default=None,
        help="冻结手工 LR 参数 JSON(eval-v2-geo6 形态:coef/mu/sd/features)",
    )
    parser.add_argument(
        "--distill-weight",
        type=float,
        default=0.0,
        help="蒸馏项权重(0=关闭,纯 SupCon);教师 = 冻结 LR 的 pair 分数",
    )
    parser.add_argument(
        "--samples-per-component", type=int, default=DEFAULTS["samples_per_component"]
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        manifest = train(args)
    except (TrainError, FileExistsError, FileNotFoundError, ValueError) as exc:
        print(str(exc), file=sys.stderr)
        return 2
    print(json.dumps(manifest["summary"], sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
