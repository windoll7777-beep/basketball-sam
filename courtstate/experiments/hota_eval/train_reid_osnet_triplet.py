"""Train a resumable OSNet A0 baseline with batch-hard triplet loss.

The trainer consumes the identity-disjoint training manifest, selects the best
checkpoint on validation pairs only, and never evaluates test pairs.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import site
import sys
import time
from collections.abc import Iterator, Sequence
from collections import defaultdict
from pathlib import Path
from types import ModuleType

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torch import nn
from torch.utils.data import DataLoader, Dataset, Sampler
from torchvision import transforms

from eval_reid_training_baselines import canonical_pair_id, select_validation_threshold


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest-dir", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--torchreid-root", required=True, type=Path)
    parser.add_argument("--extra-site-packages", type=Path)
    parser.add_argument("--pretrained-weight", required=True, type=Path)
    parser.add_argument("--model", default="osnet_x1_0")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--identities-per-batch", type=int, default=4)
    parser.add_argument("--instances-per-identity", type=int, default=4)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--eval-batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--weight-decay", type=float, default=5e-4)
    parser.add_argument("--margin", type=float, default=0.3)
    parser.add_argument("--id-loss-weight", type=float, default=0.0)
    parser.add_argument("--temporal-loss-weight", type=float, default=0.0)
    parser.add_argument("--temporal-max-gap", type=int, default=30)
    parser.add_argument("--min-temporal-identity-coverage", type=float, default=0.8)
    parser.add_argument("--seed", type=int, default=198)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--min-free-gpu-mib", type=int, default=3500)
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--no-amp", action="store_true")
    parser.add_argument("--max-train-batches", type=int)
    return parser.parse_args()


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def set_deterministic(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.use_deterministic_algorithms(True, warn_only=True)


class ReIDDataset(Dataset):
    def __init__(
        self,
        rows: list[dict],
        identity_index: dict[str, int],
        transform: transforms.Compose,
        include_temporal_metadata: bool = False,
    ) -> None:
        self.rows = rows
        self.identity_index = identity_index
        self.transform = transform
        self.include_temporal_metadata = include_temporal_metadata

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int) -> tuple:
        row = self.rows[index]
        with Image.open(row["image_path"]) as image:
            tensor = self.transform(image.convert("RGB"))
        identity = self.identity_index.get(str(row["identity_id"]), -1)
        result = tensor, identity, str(row["tracklet_key"])
        if self.include_temporal_metadata:
            return result + (int(row["frame_idx"]),)
        return result


class PKBatchSampler(Sampler[list[int]]):
    def __init__(
        self,
        labels: list[int],
        identities_per_batch: int,
        instances_per_identity: int,
        seed: int,
        temporal_rows: list[dict] | None = None,
        temporal_max_gap: int = 30,
    ) -> None:
        if identities_per_batch < 2 or instances_per_identity < 2:
            raise ValueError("PK sampling requires at least two identities and two instances")
        self.identities_per_batch = identities_per_batch
        self.instances_per_identity = instances_per_identity
        self.seed = seed
        self.epoch = 0
        self.by_identity: dict[int, list[int]] = defaultdict(list)
        for index, label in enumerate(labels):
            self.by_identity[int(label)].append(index)
        self.identities = sorted(self.by_identity)
        if len(self.identities) < identities_per_batch:
            raise ValueError("not enough train identities for requested P")
        self.temporal_pairs: dict[int, list[tuple[int, int]]] = defaultdict(list)
        if temporal_rows is not None:
            if len(temporal_rows) != len(labels):
                raise ValueError("temporal rows and labels must have the same length")
            if temporal_max_gap < 1:
                raise ValueError("temporal max gap must be positive")
            by_identity_tracklet: dict[tuple[int, str], list[tuple[int, int]]] = defaultdict(list)
            for index, (label, row) in enumerate(zip(labels, temporal_rows)):
                by_identity_tracklet[(int(label), str(row["tracklet_key"]))].append(
                    (int(row["frame_idx"]), index)
                )
            for (identity, _), entries in sorted(by_identity_tracklet.items()):
                if len(self.by_identity[identity]) < self.instances_per_identity:
                    continue
                ordered = sorted(entries)
                for (left_frame, left_index), (right_frame, right_index) in zip(ordered, ordered[1:]):
                    gap = right_frame - left_frame
                    if 0 < gap <= temporal_max_gap:
                        self.temporal_pairs[identity].append((left_index, right_index))
            self.temporal_identities = sorted(self.temporal_pairs)
            if not self.temporal_identities:
                raise ValueError("temporal sampling requested but no eligible adjacent-frame pairs exist")
        else:
            self.temporal_identities = []
        self.num_batches = math.ceil(len(labels) / (identities_per_batch * instances_per_identity))

    def set_epoch(self, epoch: int) -> None:
        self.epoch = epoch

    def __len__(self) -> int:
        return self.num_batches

    def __iter__(self) -> Iterator[list[int]]:
        rng = random.Random(self.seed + self.epoch)
        for _ in range(self.num_batches):
            if self.temporal_identities:
                selected = rng.sample(self.identities, self.identities_per_batch)
                if not any(identity in self.temporal_pairs for identity in selected):
                    selected[rng.randrange(len(selected))] = rng.choice(self.temporal_identities)
            else:
                selected = rng.sample(self.identities, self.identities_per_batch)
            batch = []
            for identity in selected:
                indices = self.by_identity[identity]
                temporal_pairs = self.temporal_pairs.get(identity)
                if temporal_pairs:
                    pair = rng.choice(temporal_pairs)
                    chosen = list(pair)
                    remaining = [index for index in indices if index not in pair]
                    needed = self.instances_per_identity - len(chosen)
                    chosen.extend(rng.sample(remaining, min(needed, len(remaining))))
                    if len(chosen) < self.instances_per_identity:
                        chosen.extend(rng.choices(indices, k=self.instances_per_identity - len(chosen)))
                    batch.extend(chosen)
                elif len(indices) >= self.instances_per_identity:
                    batch.extend(rng.sample(indices, self.instances_per_identity))
                else:
                    batch.extend(rng.choices(indices, k=self.instances_per_identity))
            yield batch


def batch_hard_triplet(features: torch.Tensor, labels: torch.Tensor, margin: float) -> tuple[torch.Tensor, float]:
    features = F.normalize(features, dim=1)
    distances = torch.cdist(features, features, p=2)
    same = labels[:, None].eq(labels[None, :])
    same.fill_diagonal_(False)
    different = ~labels[:, None].eq(labels[None, :])
    hardest_positive = distances.masked_fill(~same, float("-inf")).max(dim=1).values
    hardest_negative = distances.masked_fill(~different, float("inf")).min(dim=1).values
    if not torch.isfinite(hardest_positive).all() or not torch.isfinite(hardest_negative).all():
        raise ValueError("batch-hard triplet requires positive and negative examples for every sample")
    loss = F.relu(hardest_positive - hardest_negative + margin).mean()
    accuracy = float((hardest_negative > hardest_positive).float().mean().item())
    return loss, accuracy


def temporal_consistency_loss(
    features: torch.Tensor,
    tracklet_keys: Sequence[str],
    frame_indices: torch.Tensor,
    max_gap: int,
) -> tuple[torch.Tensor, int]:
    """Penalize cosine distance for genuine nearby frames in one tracklet."""
    if max_gap < 1:
        raise ValueError("temporal max gap must be positive")
    if len(tracklet_keys) != len(features) or len(frame_indices) != len(features):
        raise ValueError("temporal metadata must align with feature rows")
    frame_indices = frame_indices.to(features.device)
    same_tracklet = torch.tensor(
        [[left == right for right in tracklet_keys] for left in tracklet_keys],
        dtype=torch.bool,
        device=features.device,
    )
    gaps = frame_indices[None, :] - frame_indices[:, None]
    eligible = same_tracklet & gaps.gt(0) & gaps.le(max_gap)
    pair_count = int(eligible.sum().item())
    if pair_count == 0:
        raise ValueError("temporal loss requested but batch has no eligible same-tracklet positive-gap pairs")
    normalized = F.normalize(features, dim=1)
    cosine = normalized @ normalized.T
    return (1.0 - cosine[eligible]).mean(), pair_count


def load_pretrained(model: nn.Module, path: Path) -> dict:
    payload = torch.load(path, map_location="cpu", weights_only=True)
    if isinstance(payload, dict) and "state_dict" in payload:
        payload = payload["state_dict"]
    model_state = model.state_dict()
    matched = {}
    discarded = []
    for key, value in payload.items():
        clean_key = key.removeprefix("module.")
        if clean_key in model_state and model_state[clean_key].shape == value.shape:
            matched[clean_key] = value
        else:
            discarded.append(clean_key)
    if not matched:
        raise ValueError(f"no pretrained layers matched: {path}")
    model.load_state_dict(matched, strict=False)
    return {"matched_layers": len(matched), "discarded_layers": sorted(discarded)}


def import_torchreid_models(root: Path, extra_site_packages: Path | None = None) -> ModuleType:
    if not (root / "torchreid" / "models").is_dir():
        raise FileNotFoundError(f"torchreid package not found under {root}")
    if extra_site_packages is not None:
        if not extra_site_packages.is_dir():
            raise FileNotFoundError(f"extra site-packages not found: {extra_site_packages}")
        site.addsitedir(str(extra_site_packages))
    # torchreid still imports the removed matplotlib.cm.get_cmap API during
    # package initialisation. Keep this scoped compatibility bridge identical
    # to the existing KPR extractor so model loading survives newer matplotlib.
    import matplotlib
    import matplotlib.cm

    if not hasattr(matplotlib.cm, "get_cmap"):
        matplotlib.cm.get_cmap = matplotlib.colormaps.get_cmap
    sys.path.insert(0, str(root))
    from torchreid import models  # pylint: disable=import-outside-toplevel

    return models


def train_transform() -> transforms.Compose:
    return transforms.Compose(
        [
            transforms.Resize((256, 128)),
            transforms.Pad(10),
            transforms.RandomCrop((256, 128)),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        ]
    )


def evaluation_transform() -> transforms.Compose:
    return transforms.Compose(
        [
            transforms.Resize((256, 128)),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        ]
    )


def model_features(model: nn.Module, images: torch.Tensor) -> torch.Tensor:
    output = model(images)
    return output[-1] if isinstance(output, tuple) else output


def training_outputs(model: nn.Module, images: torch.Tensor) -> tuple[torch.Tensor | None, torch.Tensor]:
    output = model(images)
    if isinstance(output, tuple):
        return output[0], output[-1]
    return None, output


@torch.no_grad()
def score_pairs(
    model: nn.Module,
    loader: DataLoader,
    pairs: list[dict],
    device: torch.device,
    amp_enabled: bool,
) -> list[dict]:
    model.eval()
    sums: dict[str, torch.Tensor] = {}
    counts: dict[str, int] = defaultdict(int)
    for images, _, tracklet_keys in loader:
        images = images.to(device, non_blocking=True)
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=amp_enabled):
            embeddings = F.normalize(model_features(model, images), dim=1)
        for key, embedding in zip(tracklet_keys, embeddings.float().cpu()):
            sums[key] = sums.get(key, torch.zeros_like(embedding)) + embedding
            counts[key] += 1
    prototypes = {key: F.normalize(value / counts[key], dim=0) for key, value in sums.items()}
    scored = []
    for pair in pairs:
        left = prototypes.get(str(pair["left_tracklet_key"]))
        right = prototypes.get(str(pair["right_tracklet_key"]))
        if left is None or right is None:
            continue
        scored.append(
            {
                "pair_id": canonical_pair_id(pair["left_tracklet_key"], pair["right_tracklet_key"]),
                "label": pair["label"],
                "split": pair.get("split"),
                "score": float(torch.dot(left, right).item()),
            }
        )
    return scored


def evaluate_validation(
    model: nn.Module,
    loader: DataLoader,
    pairs: list[dict],
    device: torch.device,
    amp_enabled: bool,
) -> dict:
    scored = score_pairs(model, loader, pairs, device, amp_enabled)
    selected = select_validation_threshold(scored)
    return {"covered_pairs": len(scored), "selection": selected}


def save_checkpoint(path: Path, payload: dict) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, temporary)
    temporary.replace(path)


def jsonable_args(args: argparse.Namespace) -> dict:
    return {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()}


def main() -> int:
    args = parse_args()
    if args.workers < 0 or args.workers > 4:
        raise ValueError("--workers must be between 0 and 4")
    if (
        args.epochs < 1
        or args.lr <= 0
        or args.margin < 0
        or args.id_loss_weight < 0
        or args.temporal_loss_weight < 0
        or args.temporal_max_gap < 1
        or not 0 < args.min_temporal_identity_coverage <= 1
    ):
        raise ValueError("epochs/lr/margin/loss weights/temporal-max-gap are invalid")
    set_deterministic(args.seed)
    device = torch.device(args.device)
    gpu_memory = None
    if device.type == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA requested but unavailable; check PyTorch/driver compatibility")
        free_bytes, total_bytes = torch.cuda.mem_get_info(device)
        if free_bytes < args.min_free_gpu_mib * 1024 * 1024:
            raise RuntimeError(
                f"insufficient free GPU memory: {free_bytes / 1024**2:.0f} MiB < {args.min_free_gpu_mib} MiB"
            )
        gpu_memory = {"free_mib": free_bytes / 1024**2, "total_mib": total_bytes / 1024**2}
    elif device.type != "cpu":
        raise ValueError(f"unsupported device: {device}")

    required = ("manifest.json", "samples.jsonl", "evaluation_pairs.jsonl")
    missing = [name for name in required if not (args.manifest_dir / name).is_file()]
    if missing:
        raise FileNotFoundError(f"missing manifest files: {missing}")
    if not args.pretrained_weight.is_file():
        raise FileNotFoundError(args.pretrained_weight)
    if args.output.exists() and any(args.output.iterdir()) and args.resume is None:
        raise FileExistsError(f"refusing to overwrite non-empty output: {args.output}")
    args.output.mkdir(parents=True, exist_ok=True)

    manifest = json.loads((args.manifest_dir / "manifest.json").read_text())
    samples = read_jsonl(args.manifest_dir / "samples.jsonl")
    train_rows = [row for row in samples if row["split"] == "train"]
    train_identities = sorted({str(row["identity_id"]) for row in train_rows})
    identity_index = {identity: index for index, identity in enumerate(train_identities)}
    labels = [identity_index[str(row["identity_id"])] for row in train_rows]

    all_pairs = read_jsonl(args.manifest_dir / "evaluation_pairs.jsonl")
    validation_pairs = [
        row
        for row in all_pairs
        if row.get("source_role") == "evaluation"
        and row.get("status") == "eligible"
        and row.get("split") == "validation"
        and row.get("label") in ("same", "different")
    ]
    if {row["label"] for row in validation_pairs} != {"same", "different"}:
        raise ValueError("validation requires both same and different evaluation pairs")
    validation_tracklets = {
        str(key)
        for row in validation_pairs
        for key in (row["left_tracklet_key"], row["right_tracklet_key"])
    }
    validation_rows = [
        row for row in samples if row["split"] == "validation" and str(row["tracklet_key"]) in validation_tracklets
    ]

    temporal_enabled = args.temporal_loss_weight > 0
    train_dataset = ReIDDataset(
        train_rows,
        identity_index,
        train_transform(),
        include_temporal_metadata=temporal_enabled,
    )
    batch_sampler = PKBatchSampler(
        labels,
        args.identities_per_batch,
        args.instances_per_identity,
        args.seed,
        temporal_rows=train_rows if temporal_enabled else None,
        temporal_max_gap=args.temporal_max_gap,
    )
    temporal_identity_coverage = len(batch_sampler.temporal_identities) / len(batch_sampler.identities)
    if temporal_enabled and temporal_identity_coverage < args.min_temporal_identity_coverage:
        raise ValueError(
            "temporal identity coverage is too low: "
            f"{temporal_identity_coverage:.3f} < {args.min_temporal_identity_coverage:.3f}"
        )
    train_loader = DataLoader(
        train_dataset,
        batch_sampler=batch_sampler,
        num_workers=args.workers,
        pin_memory=device.type == "cuda",
        persistent_workers=args.workers > 0,
    )
    validation_dataset = ReIDDataset(validation_rows, identity_index, evaluation_transform())
    validation_loader = DataLoader(
        validation_dataset,
        batch_size=args.eval_batch_size,
        shuffle=False,
        num_workers=args.workers,
        pin_memory=device.type == "cuda",
        persistent_workers=args.workers > 0,
    )

    models = import_torchreid_models(args.torchreid_root, args.extra_site_packages)
    model = models.build_model(
        args.model,
        num_classes=len(train_identities),
        loss="triplet",
        pretrained=False,
        use_gpu=device.type == "cuda",
    )
    pretrained = load_pretrained(model, args.pretrained_weight)
    model.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    amp_enabled = device.type == "cuda" and not args.no_amp
    scaler = torch.amp.GradScaler(device.type, enabled=amp_enabled)
    start_epoch, best_key = 0, (-1.0, -1.0, float("-inf"))
    if args.resume is not None:
        checkpoint = torch.load(args.resume, map_location=device, weights_only=False)
        model.load_state_dict(checkpoint["model"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        scheduler.load_state_dict(checkpoint["scheduler"])
        scaler.load_state_dict(checkpoint["scaler"])
        start_epoch = int(checkpoint["epoch"]) + 1
        best_key = tuple(checkpoint["best_key"])

    provenance = {
        "args": jsonable_args(args),
        "manifest_git_commit": manifest["git_commit"],
        "manifest_sha256": sha256(args.manifest_dir / "manifest.json"),
        "pretrained_weight_sha256": sha256(args.pretrained_weight),
        "pretrained_load": pretrained,
        "torch_version": torch.__version__,
        "torch_cuda": torch.version.cuda,
        "device": str(device),
        "device_name": torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu",
        "train_samples": len(train_rows),
        "train_identities": len(train_identities),
        "validation_samples": len(validation_rows),
        "validation_pairs": len(validation_pairs),
        "test_pairs_evaluated": 0,
        "temporal_sampling": {
            "enabled": temporal_enabled,
            "max_gap": args.temporal_max_gap,
            "eligible_identities": len(batch_sampler.temporal_identities),
            "identity_coverage": temporal_identity_coverage,
            "minimum_identity_coverage": args.min_temporal_identity_coverage,
            "eligible_adjacent_pairs": sum(len(pairs) for pairs in batch_sampler.temporal_pairs.values()),
        },
        "gpu_memory_at_start": gpu_memory,
    }
    (args.output / "run.json").write_text(json.dumps(provenance, indent=2, sort_keys=True) + "\n")

    metrics_path = args.output / "metrics.jsonl"
    for epoch in range(start_epoch, args.epochs):
        started = time.monotonic()
        batch_sampler.set_epoch(epoch)
        model.train()
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        total_loss = 0.0
        total_triplet_loss = 0.0
        total_id_loss = 0.0
        total_temporal_batch_loss = 0.0
        total_temporal_loss = 0.0
        total_temporal_pairs = 0
        total_accuracy = 0.0
        batches = 0
        for batch in train_loader:
            if temporal_enabled:
                images, batch_labels, tracklet_keys, frame_indices = batch
            else:
                images, batch_labels, _ = batch
            images = images.to(device, non_blocking=True)
            batch_labels = batch_labels.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=amp_enabled):
                logits, features = training_outputs(model, images)
                triplet_loss, accuracy = batch_hard_triplet(features, batch_labels, args.margin)
                if args.id_loss_weight > 0:
                    if logits is None:
                        raise RuntimeError("ID loss requested but model did not return classification logits")
                    id_loss = F.cross_entropy(logits, batch_labels)
                else:
                    id_loss = torch.zeros((), device=device)
                if temporal_enabled:
                    temporal_loss, temporal_pairs = temporal_consistency_loss(
                        features,
                        tracklet_keys,
                        frame_indices,
                        args.temporal_max_gap,
                    )
                else:
                    temporal_loss = torch.zeros((), device=device)
                    temporal_pairs = 0
                loss = (
                    triplet_loss
                    + args.id_loss_weight * id_loss
                    + args.temporal_loss_weight * temporal_loss
                )
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            total_loss += float(loss.item())
            total_triplet_loss += float(triplet_loss.item())
            total_id_loss += float(id_loss.item())
            total_temporal_batch_loss += float(temporal_loss.item())
            total_temporal_loss += float(temporal_loss.item()) * temporal_pairs
            total_temporal_pairs += temporal_pairs
            total_accuracy += accuracy
            batches += 1
            if args.max_train_batches is not None and batches >= args.max_train_batches:
                break
        scheduler.step()
        validation = evaluate_validation(model, validation_loader, validation_pairs, device, amp_enabled)
        if validation["covered_pairs"] != len(validation_pairs):
            raise RuntimeError(
                f"validation coverage mismatch: {validation['covered_pairs']} != {len(validation_pairs)}"
            )
        selected = validation["selection"]
        if selected["status"] != "ok":
            raise RuntimeError(f"validation threshold selection failed: {selected}")
        current_key = (float(selected["f1"]), float(selected["precision"]), -float(selected["false_positive"]))
        is_best = current_key > best_key
        if is_best:
            best_key = current_key
        checkpoint = {
            "epoch": epoch,
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(),
            "scaler": scaler.state_dict(),
            "best_key": best_key,
            "provenance": provenance,
        }
        save_checkpoint(args.output / "checkpoint-last.pt", checkpoint)
        if is_best:
            save_checkpoint(args.output / "checkpoint-best.pt", checkpoint)
        result = {
            "epoch": epoch,
            "train_loss": total_loss / batches,
            "train_triplet_loss": total_triplet_loss / batches,
            "train_id_loss": total_id_loss / batches,
            "train_temporal_loss": total_temporal_batch_loss / batches,
            "train_temporal_pair_weighted_loss": (
                total_temporal_loss / total_temporal_pairs if total_temporal_pairs else 0.0
            ),
            "train_temporal_pairs": total_temporal_pairs,
            "train_batch_hard_accuracy": total_accuracy / batches,
            "train_batches": batches,
            "lr": optimizer.param_groups[0]["lr"],
            "validation": validation,
            "is_best": is_best,
            "duration_seconds": time.monotonic() - started,
            "peak_gpu_mib": torch.cuda.max_memory_allocated(device) / 1024**2 if device.type == "cuda" else 0.0,
        }
        with metrics_path.open("a") as target:
            target.write(json.dumps(result, sort_keys=True) + "\n")
        print(json.dumps(result, sort_keys=True), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
