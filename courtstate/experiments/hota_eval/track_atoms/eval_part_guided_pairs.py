"""Evaluate the part-guided identity encoder on the temporal-pairs debug arena.

debug 口径(非正式考核):对 temporal-pairs-v1 的指定场(test7/test9,
均未进训练)逐样本裁 patch → 帧 embedding → 段内均值再归一化成段
embedding,pair 距离 = 1 - 段间余弦。held pairs(用户裁决剔错)从指标
剔除但保留在明细里。报 AUC 与 zero_merge_min_split 阈值下的错并/错拆,
与手工 LR / generic KPR 基线并排。

数据绑定:训练 manifest(权重 sha + cache sha) + 每场的
samples/pose/frames/ledger 逐文件 sha 记录,fail-closed。
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
from torch import nn

from fit_deterministic_identity_lr import errors_at, tune_threshold
from part_guided_patches import crop_patches
from temporal_identity_metrics import rank_auc
from train_part_guided_identity import (
    PartGuidedEncoder,
    TrainError,
    sha256_file,
    write_json,
)


def _load_rows(path: Path, description: str) -> list[dict]:
    if not path.is_file():
        raise TrainError(f"{description} is missing: {path}")
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            row = json.loads(line)
            if not isinstance(row, dict):
                raise TrainError(f"{description} rows must be JSON objects")
            rows.append(row)
    return rows


def load_model(training_dir: Path, device: torch.device) -> tuple[nn.Module, dict]:
    manifest_path = training_dir / "manifest.json"
    weights_path = training_dir / "part-encoder-weights.pt"
    record_path = training_dir / "training-record.json"
    for path in (manifest_path, weights_path, record_path):
        if not path.is_file():
            raise TrainError(f"training artifact is missing: {path}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    outputs = manifest.get("outputs") or {}
    if outputs.get("part-encoder-weights.pt") != sha256_file(weights_path):
        raise TrainError("encoder weights checksum mismatch")
    if outputs.get("training-record.json") != sha256_file(record_path):
        raise TrainError("training record checksum mismatch")
    record = json.loads(record_path.read_text(encoding="utf-8"))
    config = record.get("config") or {}
    model = PartGuidedEncoder(
        width=int(config.get("width", 32)), embed_dim=int(config.get("embed_dim", 64))
    )
    state = torch.load(weights_path, map_location="cpu", weights_only=True)
    model.load_state_dict(state)
    model.to(device).eval()
    return model, config


def segment_embeddings(
    model: nn.Module,
    samples: list[dict],
    pose_by_sample: dict[str, list],
    frames_dir: Path,
    size: int,
    device: torch.device,
    cache_size: int = 36,
    batch_size: int = 64,
) -> dict[str, np.ndarray]:
    """逐样本帧 embedding(与训练同口径:cache_size 裁剪后中心 crop 到 size)。"""

    embeddings: dict[str, np.ndarray] = {}
    batch_patches, batch_masks, batch_ids = [], [], []
    slack = max(0, (cache_size - size) // 2)
    with torch.no_grad():
        for sample in samples:
            sample_id = sample["sample_id"]
            keypoints = pose_by_sample.get(sample_id)
            if keypoints is None:
                raise TrainError(f"no pose for eval sample: {sample_id}")
            frame_path = frames_dir / f"f{int(sample['frame_idx']):06d}.jpg"
            image = cv2.imread(str(frame_path))
            if image is None:
                raise TrainError(f"eval frame unreadable: {frame_path}")
            patches, mask = crop_patches(image, keypoints, cache_size)
            if slack > 0:
                patches = patches[:, slack : slack + size, slack : slack + size, :]
            batch_patches.append(patches.astype(np.float32) / 255.0)
            batch_masks.append(mask)
            batch_ids.append(sample_id)
            if len(batch_ids) == batch_size:
                _flush(model, batch_patches, batch_masks, batch_ids, device, embeddings)
                batch_patches, batch_masks, batch_ids = [], [], []
        if batch_ids:
            _flush(model, batch_patches, batch_masks, batch_ids, device, embeddings)
    return embeddings


def _flush(model, patches, masks, ids, device, out) -> None:
    tensor = torch.from_numpy(np.stack(patches)).permute(0, 1, 4, 2, 3).to(device)
    mask_tensor = torch.from_numpy(np.stack(masks)).float().to(device)
    _, frame = model(tensor, mask_tensor)
    for sample_id, embedding in zip(ids, frame.cpu().numpy()):
        out[sample_id] = embedding


def evaluate(args: argparse.Namespace) -> dict:
    output: Path = args.output
    if output.exists():
        raise FileExistsError(f"output already exists: {output}")
    device = torch.device(args.device)
    model, config = load_model(args.training_dir, device)
    size = int(config.get("size", 32))

    held = set()
    if args.held is not None:
        payload = json.loads(args.held.read_text(encoding="utf-8"))
        held = {entry["pair"] for entry in payload.get("pairs", [])}

    spec = json.loads(args.spec.read_text(encoding="utf-8"))
    pair_rows = []
    inputs_record = [
        {"kind": "held", "path": str(args.held), "sha256": sha256_file(args.held)}
        if args.held is not None
        else None,
        {"kind": "spec", "path": str(args.spec), "sha256": sha256_file(args.spec)},
        {
            "kind": "training_manifest",
            "path": str(args.training_dir / "manifest.json"),
            "sha256": sha256_file(args.training_dir / "manifest.json"),
        },
    ]
    inputs_record = [row for row in inputs_record if row is not None]
    for game in spec["games"]:
        game_id = game["game_id"]
        root = Path(game["temporal_dir"])
        frames_dir = Path(game["frames_dir"])
        ledger = _load_rows(root / "ledger-with-samples.jsonl", f"ledger {game_id}")
        samples = {row["sample_id"]: row for row in _load_rows(root / "samples.jsonl", f"samples {game_id}")}
        pose_by_sample = {
            row["sample_id"]: (row.get("pose") or {}).get("keypoints")
            for row in _load_rows(root / "pose.jsonl", f"pose {game_id}")
        }
        embeddings = segment_embeddings(
            model,
            list(samples.values()),
            pose_by_sample,
            frames_dir,
            size,
            device,
            cache_size=int(config.get("cache_patch_size", 36)),
        )
        for name, path in (
            ("ledger", root / "ledger-with-samples.jsonl"),
            ("samples", root / "samples.jsonl"),
            ("pose", root / "pose.jsonl"),
        ):
            inputs_record.append(
                {"game_id": game_id, "kind": name, "path": str(path),
                 "sha256": sha256_file(path)}
            )
        for row in ledger:
            pair_id = f"{game_id}::{row['review_id']}"
            sides = {}
            for side in ("left", "right"):
                sample_ids = row[side].get("sample_ids", [])
                vectors = [embeddings[s] for s in sample_ids if s in embeddings]
                if not vectors:
                    raise TrainError(f"pair side has no embeddings: {pair_id} {side}")
                pooled = np.mean(np.stack(vectors), axis=0)
                norm = float(np.linalg.norm(pooled))
                sides[side] = pooled / norm if norm > 0 else pooled
            distance = 1.0 - float(sides["left"] @ sides["right"])
            pair_rows.append(
                {
                    "distance": round(distance, 6),
                    "game": game_id,
                    "held": pair_id in held,
                    "label": row["label"],
                    "pair_id": pair_id,
                }
            )

    scored = [row for row in pair_rows if not row["held"]]
    if not scored:
        raise TrainError("no scored pairs after held exclusion")
    auc = rank_auc(scored)
    y = np.asarray([1 if row["label"] == "different_identity" else 0 for row in scored])
    scores = np.asarray([row["distance"] for row in scored])
    tuned = tune_threshold(scores, y, rule="zero_merge_min_split")
    wm, ws = errors_at(scores, y, tuned["threshold"])
    per_game = {}
    for game_id in sorted({row["game"] for row in scored}):
        sub = [row for row in scored if row["game"] == game_id]
        per_game[game_id] = {"auc": round(rank_auc(sub), 6), "pairs": len(sub)}

    report = {
        "arena": "temporal-pairs-v1 debug(test7+test9,未进训练;held 剔除)",
        "baseline_reference": {
            "generic_kpr_note": "generic KPR temporal-pool 同考场 AUC≈0.86(历史记录)",
            "handcrafted_geo6_lr_note": "手工 geo6 LR 同考场 AUC 0.975、0 并(阈值在其 tune 上冻结,口径不同)",
        },
        "inputs": inputs_record,
        "metrics": {
            "auc": round(auc, 6),
            "held_excluded": len(pair_rows) - len(scored),
            "pairs": len(scored),
            "per_game": per_game,
            "threshold_rule": "zero_merge_min_split(在 debug 集自调,debug 口径)",
            "wrong_merge": wm,
            "wrong_split": ws,
        },
        "pairs": pair_rows,
        "schema_version": 1,
    }
    output.mkdir(parents=True)
    write_json(output / "debug-evaluation.json", report)
    return report


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--training-dir", required=True, type=Path)
    parser.add_argument(
        "--spec",
        required=True,
        type=Path,
        help='{"games": [{"game_id": "test7", "temporal_dir": ..., "frames_dir": ...}]}',
    )
    parser.add_argument("--held", type=Path, default=None)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        report = evaluate(args)
    except (TrainError, FileExistsError, FileNotFoundError, ValueError) as exc:
        print(str(exc), file=sys.stderr)
        return 2
    print(json.dumps(report["metrics"], sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
