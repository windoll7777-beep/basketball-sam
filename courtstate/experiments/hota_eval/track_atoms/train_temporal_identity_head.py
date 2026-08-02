"""Train the small temporal aggregation head on frozen KPR part embeddings.

冻结 KPR backbone 的逐帧 9x512 part embedding(见
build_temporal_identity_embedding_cache.py)之上,只训练一个小型时序聚合头
(baseline-anchored residual):base 路径精确复刻 generic KPR 时序池化基线
(quality 加权帧池化 → part 归一化 → visibility 积加权 part cosine);
delta 路径 = visibility part 融合 → 线性投影 → 1 层 transformer encoder →
learned-query attention pooling → 512 维修正,经 tanh(gate) 门控加到
part 上,gate 初始化为 0(epoch 0 的模型与 generic 基线逐点一致)。
pair 判定用聚合 part embedding 的加权余弦距离,logit = sim * exp(scale),BCE。

数据纪律:训练只用 train split;checkpoint 选择与阈值冻结只用 tune split;
本脚本不读取、不推断 test split(测试推理由 infer 脚本单独执行一次)。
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
    """

    def __init__(
        self,
        dim: int = DEFAULTS["dim"],
        heads: int = DEFAULTS["heads"],
        ff_dim: int = DEFAULTS["ff_dim"],
        dropout: float = DEFAULTS["dropout"],
    ) -> None:
        super().__init__()
        self.proj = nn.Linear(PART_DIM, dim)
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
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """→ (parts [B,P,D] 归一化, vis [B,P]);gate=0 时等于 generic 基线。"""

        parts, vis = self.base_pool(features, visibility, quality, mask)
        frames = self.fuse_parts(features, visibility)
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

    def pair_logit(
        self,
        left: tuple[torch.Tensor, torch.Tensor],
        right: tuple[torch.Tensor, torch.Tensor],
    ) -> torch.Tensor:
        similarity = self.pair_similarity(left[0], left[1], right[0], right[1])
        return similarity * self.logit_scale.exp()

    def pair_distance(
        self,
        left: tuple[torch.Tensor, torch.Tensor],
        right: tuple[torch.Tensor, torch.Tensor],
    ) -> torch.Tensor:
        return 1.0 - self.pair_similarity(left[0], left[1], right[0], right[1])


def load_bound_inputs(cache_dir: Path, dataset_dir: Path) -> dict:
    """核对 cache manifest 与 adapter 输出的 checksum 绑定链。"""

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
    adapter_manifest_path = dataset_dir / "manifest.json"
    labels_path = dataset_dir / "private_labels.jsonl"
    if not adapter_manifest_path.is_file() or not labels_path.is_file():
        raise TrainError(f"adapter dataset is incomplete: {dataset_dir}")
    adapter_manifest = _load_json(adapter_manifest_path, "adapter manifest")
    if adapter_manifest.get("mode") != "training":
        raise TrainError("adapter dataset is not training mode")
    if (adapter_manifest.get("outputs") or {}).get(
        "private_labels.jsonl"
    ) != sha256_file(labels_path):
        raise TrainError("adapter private_labels checksum mismatch")
    bound_adapter = (cache_manifest.get("inputs") or {}).get("adapter_manifest") or {}
    if bound_adapter.get("sha256") != sha256_file(adapter_manifest_path):
        raise TrainError("cache manifest does not bind this adapter manifest")
    arrays = np.load(npz_path)
    for name in ("features", "visibility", "mask", "quality", "sequence_ids"):
        if name not in arrays:
            raise TrainError(f"cache npz lacks array: {name}")
    return {
        "adapter_manifest_sha256": sha256_file(adapter_manifest_path),
        "arrays": arrays,
        "cache_manifest_sha256": sha256_file(cache_manifest_path),
        "labels": _load_rows(labels_path, "adapter private labels"),
    }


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


def compute_pair_distances(
    model: TemporalIdentityHead,
    arrays: dict,
    pairs: list[dict],
    seq_index: dict[str, int],
) -> list[dict]:
    model.eval()
    results = []
    with torch.inference_mode():
        for pair in pairs:
            left = seq_index.get(pair["left_sequence_id"])
            right = seq_index.get(pair["right_sequence_id"])
            if left is None or right is None:
                raise TrainError(f"pair references unknown sequence: {pair['pair_id']}")
            features, visibility, quality, mask = _batch(arrays, [left, right])
            left_embed = model.embed(
                features[0:1], visibility[0:1], quality[0:1], mask[0:1]
            )
            right_embed = model.embed(
                features[1:2], visibility[1:2], quality[1:2], mask[1:2]
            )
            distance = float(model.pair_distance(left_embed, right_embed).item())
            results.append(
                {
                    "distance": round(distance, 6),
                    "label": pair["label"],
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
    inputs = load_bound_inputs(args.cache, args.dataset)
    arrays = inputs["arrays"]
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
    model = TemporalIdentityHead(
        dim=args.dim, heads=args.heads, ff_dim=args.ff_dim, dropout=args.dropout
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

    def tune_row(epoch: int, train_loss: float | None) -> dict:
        tune_scored = compute_pair_distances(model, arrays, tune_pairs, seq_index)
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
        embedding_l = model.embed(features_l, visibility_l, quality_l, mask_l)
        embedding_r = model.embed(features_r, visibility_r, quality_r, mask_r)
        logits = model.pair_logit(embedding_l, embedding_r)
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
    tune_scored = compute_pair_distances(model, arrays, tune_pairs, seq_index)
    frozen = freeze_threshold(tune_scored)
    threshold = frozen["distance_threshold"]
    tune_report = metric_report(tune_scored, threshold)
    tune_confusion = confusion_at(tune_scored, threshold)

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
    record = {
        "bindings": {
            "adapter_manifest_sha256": inputs["adapter_manifest_sha256"],
            "cache_manifest_sha256": inputs["cache_manifest_sha256"],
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
            "seed": args.seed,
            "weight_decay": args.weight_decay,
        },
        "curve": curve,
        "data_discipline": "训练只用 train;checkpoint/阈值只用 tune;test 未读取未推断",
        "model": {
            "architecture": (
                "baseline-anchored residual head: base = generic KPR temporal pool "
                "(quality-weighted frame pool → part L2 normalize → "
                "visibility-product-weighted part cosine); delta = visibility "
                "part fusion → Linear(512→d)+LayerNorm+GELU → 1-layer "
                "TransformerEncoder(norm_first) → learned-query attention "
                "pooling → Linear(d→512), gated by tanh(gate) with gate init 0 "
                "(epoch 0 ≡ generic KPR baseline); "
                "pair logit = similarity * exp(logit_scale), BCE"
            ),
            "param_count": param_count,
        },
        "schema_version": 1,
        "threshold_freeze_rule": frozen["rule"],
        "tune_summary": {
            "auc": tune_report["auc"],
            "confusion": tune_confusion,
            "threshold": threshold,
        },
    }
    write_json(output / "training-record.json", record)
    manifest = {
        "competition": "CBA",
        "gold_eligible": False,
        "inputs": {
            "adapter_manifest": {
                "path": str(args.dataset / "manifest.json"),
                "sha256": inputs["adapter_manifest_sha256"],
            },
            "cache_manifest": {
                "path": str(args.cache / "cache-manifest.json"),
                "sha256": inputs["cache_manifest_sha256"],
            },
        },
        "model_mode": "temporal_identity_head_v2",
        "outputs": {
            name: sha256_file(output / name)
            for name in (
                "head-weights.pt",
                "threshold.json",
                "training-record.json",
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
