"""Fine-tune the KPR backbone on basketball Gold components (CUDA-only).

篮球域对比学习微调:同 identity_component 的样本互为正,不同组件为负
(同帧同队难负组件对在采样中优先),SupCon/InfoNCE(temperature 0.07)。
防灾难性遗忘:Swin 前 N-1 级与 patch_embed 全部冻结
(build_finetune_contrastive_ledger.swin_freeze_rule),只训最后一级 +
msf/heads;lr 1e-5 级,epoch 少。

纪律:训练组件只来自调用方给定的 train 场次 ledger;tune 场次 package 仅用于
每 epoch 的 checkpoint 选择(temporal-pool AUC);epoch 0(冻结初始化)是
候选且必须通过锚定校验(|epoch0_tune_auc - 既有 generic 基线| ≤ 容差,
不一致说明链路未复现基线,失败关闭)。本脚本 CUDA-only,失败关闭不回退 CPU。
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

HOTA_EVAL_DIR = Path(__file__).resolve().parent.parent
if str(HOTA_EVAL_DIR) not in sys.path:
    sys.path.insert(0, str(HOTA_EVAL_DIR))
TRACK_ATOMS_DIR = Path(__file__).resolve().parent
if str(TRACK_ATOMS_DIR) not in sys.path:
    sys.path.insert(0, str(TRACK_ATOMS_DIR))

from detect_track_atom_boundaries import sha256_file  # noqa: E402
from extract_boundary_endpoint_kpr import (  # noqa: E402
    crop_and_prompts,
    frozen_quality_score,
    nvidia_smi_gate,
    pose_indexes,
    read_jsonl,
    validate_samples,
)
from build_finetune_contrastive_ledger import swin_freeze_rule  # noqa: E402
from temporal_identity_metrics import rank_auc  # noqa: E402

FROZEN_CHECKPOINT_SHA256 = (
    "9bea1e6dd887fb7af8c2f154912cce846c8c809c4c2357df4b89282889b31a20"
)
ANCHOR_TOLERANCE = 0.01
TEMPERATURE = 0.07


class FinetuneError(Exception):
    """绑定不符、输入缺失、CUDA 不可用或锚定校验失败,失败关闭。"""


def _load_json(path: Path, description: str) -> dict:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise FinetuneError(f"{description} is unreadable: {exc}") from exc
    if not isinstance(payload, dict):
        raise FinetuneError(f"{description} root must be a JSON object")
    return payload


def _load_bound_game(package_dir: Path, pose_path: Path) -> dict:
    """核对 train/tune 场次 package manifest 与 pose 的 checksum 绑定。"""

    manifest_path = package_dir / "manifest.json"
    if not manifest_path.is_file():
        raise FinetuneError(f"package manifest is missing: {manifest_path}")
    manifest = _load_json(manifest_path, "package manifest")
    outputs = manifest.get("outputs") or {}
    bound = {}
    for name in ("samples.jsonl", "sequences.jsonl", "private_pairs.jsonl"):
        file = package_dir / name
        if outputs.get(name) != sha256_file(file):
            raise FinetuneError(f"package output checksum mismatch: {name}")
        bound[name] = file
    if not pose_path.is_file():
        raise FinetuneError(f"pose file is missing: {pose_path}")
    return {
        "dir": package_dir,
        "manifest_sha256": sha256_file(manifest_path),
        "pairs": read_jsonl(bound["private_pairs.jsonl"]),
        "pose_path": pose_path,
        "pose_sha256": sha256_file(pose_path),
        "poses": read_jsonl(pose_path),
        "samples": validate_samples(read_jsonl(bound["samples.jsonl"])),
        "sequences": read_jsonl(bound["sequences.jsonl"]),
    }


def _preprocess_all(extractor, game: dict, batch_size: int) -> dict:
    """逐样本 crop+prompt+预处理成 CPU tensor;质量分同提取脚本的冻结公式。"""

    pose_by_key, poses_by_frame = pose_indexes(game["poses"])
    prepared = {}
    samples = game["samples"]
    for start in range(0, len(samples), batch_size):
        for sample in samples[start : start + batch_size]:
            request, metadata = crop_and_prompts(
                game["dir"], sample, pose_by_key, poses_by_frame
            )
            from torchreid.data import ImageDataset

            item = ImageDataset.getitem(
                request,
                extractor.cfg,
                extractor.keypoints_to_prompt_masks,
                extractor.prompt_preprocess,
                extractor.keypoints_to_target_masks,
                extractor.target_preprocess,
                extractor.preprocess,
                load_masks=True,
            )
            prepared[sample["sample_id"]] = {
                "image": item["image"],
                "metadata": metadata,
                "prompt_masks": item.get("prompt_masks"),
                "sample": sample,
            }
        print(
            f"preprocessed {min(start + batch_size, len(samples))}/{len(samples)}",
            flush=True,
        )
    return prepared


def _forward_parts(model, batch: list[dict], device: str):
    import torch

    images = torch.stack([item["image"] for item in batch]).to(device)
    args = {"images": images}
    if batch[0]["prompt_masks"] is not None:
        args["prompt_masks"] = torch.stack(
            [item["prompt_masks"] for item in batch]
        ).to(device)
    output = model(**args)
    from torchreid.utils.tools import extract_test_embeddings

    embeddings, visibility, _, _ = extract_test_embeddings(
        output, model._kpr_test_embeddings
    )
    return embeddings, visibility


def _aggregate(embeddings, visibility):
    import torch

    weighted = (embeddings * visibility.unsqueeze(-1)).sum(dim=1)
    weight_sum = visibility.sum(dim=1, keepdim=True)
    pooled = weighted / weight_sum.clamp_min(1e-6)
    fallback = embeddings.mean(dim=1)
    merged = torch.where(weight_sum > 0.0, pooled, fallback)
    return torch.nn.functional.normalize(merged, dim=-1)


def _supcon_loss(embeddings, labels):
    import torch

    sim = embeddings @ embeddings.t() / TEMPERATURE
    sim = sim - sim.max(dim=1, keepdim=True).values.detach()
    exp_sim = sim.exp()
    self_mask = torch.eye(len(labels), dtype=torch.bool, device=embeddings.device)
    exp_sim = exp_sim.masked_fill(self_mask, 0.0)
    label_match = labels.unsqueeze(0) == labels.unsqueeze(1)
    positive = label_match & ~self_mask
    denominator = exp_sim.sum(dim=1).clamp_min(1e-9)
    losses = []
    for anchor in range(len(labels)):
        pos = positive[anchor]
        if not pos.any():
            continue
        numerator = (exp_sim[anchor] * pos.float()).sum().clamp_min(1e-9)
        losses.append(-torch.log(numerator / denominator[anchor]))
    if not losses:
        raise FinetuneError("batch has no positive pair; sampler is broken")
    return torch.stack(losses).mean()


def _build_batches(component_samples: dict, hard_edges: list, generator, identities_per_batch: int, samples_per_identity: int):
    """难负边优先的 PK 采样:每批一半身份来自难负边两端。"""

    rng = generator
    components = sorted(component_samples)
    edge_pool = list(hard_edges)
    rng.shuffle(edge_pool)
    edge_idx = 0
    free_components = list(components)
    rng.shuffle(free_components)
    free_idx = 0
    batches = []
    total = max(1, (len(components) * 2) // identities_per_batch)
    for _ in range(total):
        chosen = []
        while len(chosen) < identities_per_batch and edge_idx < len(edge_pool):
            left, right = edge_pool[edge_idx]
            edge_idx += 1
            if left in component_samples and right in component_samples:
                chosen.extend([left, right])
        while len(chosen) < identities_per_batch:
            if free_idx >= len(free_components):
                free_idx = 0
                rng.shuffle(free_components)
            candidate = free_components[free_idx]
            free_idx += 1
            if candidate not in chosen:
                chosen.append(candidate)
        batch = []
        labels = []
        for label, component_id in enumerate(chosen[:identities_per_batch]):
            pool = component_samples[component_id]
            picks = [rng.choice(pool) for _ in range(samples_per_identity)]
            batch.extend(picks)
            labels.extend([label] * len(picks))
        batches.append((batch, labels))
    return batches


def _temporal_pool_auc(part_embeddings: dict, game: dict) -> float:
    """tune 场次:序列 quality 加权池化 + part 归一化 + visibility 积加权余弦。"""

    sample_componentless = {}
    for sequence in game["sequences"]:
        sample_componentless[sequence["sequence_id"]] = sequence["sample_ids"]
    pairs = []
    for pair in game["pairs"]:
        left_ids = sample_componentless.get(pair["left_sequence_id"])
        right_ids = sample_componentless.get(pair["right_sequence_id"])
        if left_ids is None or right_ids is None:
            raise FinetuneError(f"tune pair references unknown sequence: {pair['pair_id']}")
        similarity = _side_similarity(left_ids, right_ids, part_embeddings)
        if similarity is None:
            raise FinetuneError(f"tune pair side has no usable embedding: {pair['pair_id']}")
        pairs.append(
            {
                "distance": 1.0 - similarity,
                "label": pair["label"],
                "pair_id": pair["pair_id"],
            }
        )
    return rank_auc(pairs)


def _side_similarity(left_ids, right_ids, part_embeddings):
    def aggregate(sample_ids):
        rows = []
        for sample_id in sample_ids:
            entry = part_embeddings.get(sample_id)
            if entry is None:
                raise FinetuneError(f"tune sample lacks embedding: {sample_id}")
            rows.append(entry)
        weights = np.asarray([row["quality"] for row in rows], dtype=np.float64)
        if not np.any(weights > 0):
            return None
        weights /= weights.sum()
        embedding = np.sum(
            np.stack([row["embedding"] for row in rows]) * weights[:, None, None], axis=0
        )
        visibility = np.sum(
            np.stack([row["visibility"] for row in rows]) * weights[:, None], axis=0
        )
        norms = np.linalg.norm(embedding, axis=1, keepdims=True)
        embedding = np.divide(embedding, norms, out=np.zeros_like(embedding), where=norms > 0)
        return embedding, visibility

    left = aggregate(left_ids)
    right = aggregate(right_ids)
    if left is None or right is None:
        return None
    weights = left[1] * right[1]
    if not np.any(weights > 0):
        return None
    part_scores = np.sum(left[0] * right[0], axis=1)
    return float(np.sum(part_scores * weights) / np.sum(weights))


def run(args: argparse.Namespace) -> dict:
    output: Path = args.output
    if output.exists():
        raise FileExistsError(f"output already exists: {output}")
    ledger_manifest = _load_json(
        args.ledger / "ledger-manifest.json", "ledger manifest"
    )
    ledger_rows = read_jsonl(args.ledger / "contrastive-ledger.jsonl")
    checkpoint_path = Path(args.checkpoint)
    if not checkpoint_path.is_file() or sha256_file(checkpoint_path) != FROZEN_CHECKPOINT_SHA256:
        raise FinetuneError("frozen KPR checkpoint checksum mismatch")

    train_games = {
        str(path): _load_bound_game(path, pose)
        for path, pose in zip(args.train_package, args.train_pose, strict=True)
    }
    tune_game = _load_bound_game(args.tune_package, args.tune_pose)

    component_samples: dict[str, list[str]] = defaultdict(list)
    sample_game = {}
    for row in ledger_rows:
        component_samples[row["component_id"]].append(row["sample_id"])
        sample_game[row["sample_id"]] = row["game_id"]
    game_of_package = {
        str(path): next(iter({s["game_id"] for s in game["samples"]}))
        for path, game in train_games.items()
    }
    ledger_games = {row["game_id"] for row in ledger_rows}
    if ledger_games != set(game_of_package.values()):
        raise FinetuneError("ledger games do not match train packages")
    hard_edges = set()
    for game in train_games.values():
        for pair in game["pairs"]:
            if pair["label"] == "different_identity" and pair.get("hard_negative") is True:
                hard_edges.add(
                    tuple(sorted([pair["left_component_id"], pair["right_component_id"]]))
                )
    sample_lookup = {}
    for game in train_games.values():
        for sample in game["samples"]:
            sample_lookup[sample["sample_id"]] = (game, sample)
    for component_id, sample_ids in component_samples.items():
        for sample_id in sample_ids:
            if sample_id not in sample_lookup:
                raise FinetuneError(f"ledger sample missing from package: {sample_id}")

    nvidia_smi = nvidia_smi_gate()
    os.environ.setdefault("WANDB_MODE", "disabled")
    cv2.setNumThreads(2)
    import torch

    if not torch.cuda.is_available():
        raise FinetuneError("CUDA is unavailable; CPU fallback is forbidden")
    torch.manual_seed(args.seed)
    torch.backends.cudnn.benchmark = False

    os.chdir(args.kpr_root)
    sys.path.insert(0, str(args.kpr_root))
    import matplotlib
    import matplotlib.cm

    matplotlib.cm.get_cmap = matplotlib.colormaps.get_cmap
    from torchreid.scripts.builder import build_config
    from torchreid.tools.feature_extractor import KPRFeatureExtractor

    config = build_config(config_path=args.config)
    config.use_gpu = True
    extractor = KPRFeatureExtractor(config, verbose=False)
    model = extractor.model
    if isinstance(model, torch.nn.DataParallel):
        model = model.module
    model._kpr_test_embeddings = config.model.kpr.test_embeddings
    model.train()

    stages = len(model.backbone_appearance_feature_extractor.model.layers)
    trainable = 0
    frozen = 0
    for name, parameter in model.named_parameters():
        if swin_freeze_rule(name, stages):
            parameter.requires_grad = False
            frozen += parameter.numel()
        else:
            trainable += parameter.numel()
    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=args.lr,
        weight_decay=args.weight_decay,
    )

    print("preprocessing train samples", flush=True)
    prepared = {}
    for game in train_games.values():
        prepared.update(_preprocess_all(extractor, game, args.preprocess_batch))
    print("preprocessing tune samples", flush=True)
    tune_prepared = _preprocess_all(extractor, tune_game, args.preprocess_batch)

    def tune_embeddings() -> dict:
        model.eval()
        result = {}
        with torch.inference_mode():
            ids = sorted(tune_prepared)
            for start in range(0, len(ids), args.batch_size):
                chunk = [tune_prepared[key] for key in ids[start : start + args.batch_size]]
                embeddings, visibility = _forward_parts(model, chunk, "cuda")
                for item, emb, vis in zip(chunk, embeddings, visibility, strict=True):
                    emb_np = emb.detach().float().cpu().numpy()
                    vis_np = vis.detach().float().cpu().numpy()
                    metadata = item["metadata"]
                    mean_vis = float(vis_np.mean()) if vis_np.size else 0.0
                    result[item["sample"]["sample_id"]] = {
                        "embedding": emb_np,
                        "quality": frozen_quality_score(
                            float(item["sample"]["detection_score"]),
                            float(metadata["pose_quality"]),
                            mean_vis,
                            float(metadata["sharpness"]),
                        ),
                        "visibility": vis_np,
                    }
        model.train()
        return result

    curve = []
    epoch0_auc = _temporal_pool_auc(tune_embeddings(), tune_game)
    curve.append({"epoch": 0, "train_loss": None, "tune_auc": round(epoch0_auc, 6)})
    print(f"epoch 0 tune_auc={epoch0_auc:.6f}", flush=True)
    if abs(epoch0_auc - args.anchor_auc) > ANCHOR_TOLERANCE:
        raise FinetuneError(
            f"anchor check failed: epoch0 tune AUC {epoch0_auc:.6f} vs expected"
            f" {args.anchor_auc} (chain did not reproduce the frozen baseline)"
        )
    best_auc = epoch0_auc
    best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
    best_epoch = 0

    import random

    for epoch in range(1, args.epochs + 1):
        rng = random.Random(args.seed + epoch)
        batches = _build_batches(
            component_samples,
            sorted(hard_edges),
            rng,
            args.identities_per_batch,
            args.samples_per_identity,
        )
        losses = []
        model.train()
        for batch_ids, labels in batches:
            chunk = [prepared[key] for key in batch_ids]
            embeddings, visibility = _forward_parts(model, chunk, "cuda")
            pooled = _aggregate(embeddings, visibility)
            label_tensor = torch.tensor(labels, device="cuda")
            loss = _supcon_loss(pooled, label_tensor)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            losses.append(float(loss.item()))
        tune_auc = _temporal_pool_auc(tune_embeddings(), tune_game)
        mean_loss = sum(losses) / len(losses)
        curve.append(
            {
                "epoch": epoch,
                "train_loss": round(mean_loss, 6),
                "tune_auc": round(tune_auc, 6),
            }
        )
        print(f"epoch {epoch} loss={mean_loss:.4f} tune_auc={tune_auc:.6f}", flush=True)
        if tune_auc > best_auc:
            best_auc = tune_auc
            best_epoch = epoch
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}

    model.load_state_dict(best_state)
    output.mkdir(parents=True)
    weights_path = output / "finetuned-weights.pt"
    torch.save(model.state_dict(), weights_path)
    record = {
        "anchor_check": {
            "epoch0_tune_auc": curve[0]["tune_auc"],
            "expected": args.anchor_auc,
            "tolerance": ANCHOR_TOLERANCE,
        },
        "bindings": {
            "frozen_checkpoint": {
                "path": str(checkpoint_path),
                "sha256": FROZEN_CHECKPOINT_SHA256,
            },
            "ledger_manifest_sha256": sha256_file(
                args.ledger / "ledger-manifest.json"
            ),
            "train_packages": {
                path: game["manifest_sha256"] for path, game in train_games.items()
            },
            "tune_package_manifest_sha256": tune_game["manifest_sha256"],
        },
        "best_epoch": best_epoch,
        "config": {
            "epochs": args.epochs,
            "identities_per_batch": args.identities_per_batch,
            "lr": args.lr,
            "samples_per_identity": args.samples_per_identity,
            "seed": args.seed,
            "temperature": TEMPERATURE,
            "weight_decay": args.weight_decay,
        },
        "curve": curve,
        "data_discipline": "训练组件只来自 train 场次 ledger;tune 仅用于 checkpoint 选择",
        "freeze_policy": {
            "rule": "swin_freeze_rule: 冻结 patch_embed 与前 N-1 个 Swin stage",
            "stages": stages,
            "trainable_params": trainable,
            "frozen_params": frozen,
        },
        "schema_version": 1,
        "selection_rule": "tune temporal-pool AUC 最高;epoch 0(冻结初始化)为候选",
    }
    (output / "finetune-record.json").write_text(
        json.dumps(record, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    manifest = {
        "competition": "CBA",
        "finetune_mode": "kpr_basketball_contrastive",
        "gold_eligible": False,
        "inputs": record["bindings"],
        "outputs": {
            "finetune-record.json": sha256_file(output / "finetune-record.json"),
            "finetuned-weights.pt": sha256_file(weights_path),
        },
        "production_change_allowed": False,
        "runtime": {
            "gpu": torch.cuda.get_device_name(0),
            "nvidia_smi": nvidia_smi,
            "torch": torch.__version__,
        },
        "schema_version": 1,
        "summary": {
            "best_epoch": best_epoch,
            "best_tune_auc": round(best_auc, 6),
            "trainable_params": trainable,
        },
        "training_allowed": True,
    }
    (output / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return manifest


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ledger", required=True, type=Path)
    parser.add_argument("--train-package", required=True, type=Path, action="append")
    parser.add_argument("--train-pose", required=True, type=Path, action="append")
    parser.add_argument("--tune-package", required=True, type=Path)
    parser.add_argument("--tune-pose", required=True, type=Path)
    parser.add_argument("--kpr-root", required=True, type=Path)
    parser.add_argument(
        "--config", default="configs/kpr/imagenet/kpr_occ_posetrack_test.yaml"
    )
    parser.add_argument(
        "--checkpoint",
        default="/home/d0ng/kpr/pretrained_models/kpr_occ_pt_IN_82.34_92.33_42323828.pth.tar",
        type=Path,
    )
    parser.add_argument("--anchor-auc", type=float, required=True)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--epochs", type=int, default=6)
    parser.add_argument("--lr", type=float, default=1e-5)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--seed", type=int, default=20260802)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--preprocess-batch", type=int, default=16)
    parser.add_argument("--identities-per-batch", type=int, default=6)
    parser.add_argument("--samples-per-identity", type=int, default=4)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        manifest = run(args)
    except (
        FinetuneError,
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
