"""Extract normalized masked-crop embeddings from a frozen OSNet checkpoint."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", required=True, type=Path)
    parser.add_argument("--quality", required=True, type=Path)
    parser.add_argument("--tracklets", required=True, type=Path)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--torchreid-root", required=True, type=Path)
    parser.add_argument("--extra-site-packages", type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--git-commit", required=True)
    parser.add_argument("--model", default="osnet_x1_0")
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--no-amp", action="store_true")
    parser.add_argument(
        "--min-inside-observations",
        type=int,
        default=1,
        help="Opt-in R8.1 eligibility threshold; R8 default remains one inside observation.",
    )
    return parser.parse_args()


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def tracklet_key(row: dict) -> str:
    identity = row.get("tracklet_id", row.get("source_tracklet_id", row.get("obj_id")))
    return f"{int(row.get('shot_id', 0))}:{int(identity)}"


def validate_quality_contract(dataset_rows: list[dict], quality_rows: list[dict]) -> None:
    dataset_by_id = {}
    for row in dataset_rows:
        sample_id = str(row["sample_id"])
        if sample_id in dataset_by_id:
            raise ValueError(f"duplicate dataset sample_id: {sample_id}")
        dataset_by_id[sample_id] = row
    contract_fields = (
        "frame_idx",
        "shot_id",
        "source_tracklet_id",
        "positive_group_key",
        "masked_crop_path",
    )
    for row in quality_rows:
        sample_id = str(row["sample_id"])
        source = dataset_by_id.get(sample_id)
        if source is None:
            raise ValueError(f"quality sample is absent from dataset: {sample_id}")
        if any(row.get(field) != source.get(field) for field in contract_fields):
            raise ValueError(f"quality sample contract mismatch: {sample_id}")


def prepare_rows(dataset: Path, quality_rows: list[dict]) -> list[dict]:
    prepared = []
    seen: set[str] = set()
    for row in quality_rows:
        sample_id = str(row["sample_id"])
        if sample_id in seen:
            raise ValueError(f"duplicate quality sample_id: {sample_id}")
        seen.add(sample_id)
        if not row.get("appearance_update_allowed"):
            continue
        if row.get("court_region") != "inside":
            raise ValueError(f"appearance sample is not court_region=inside: {sample_id}")
        image_path = dataset / row["masked_crop_path"]
        if not image_path.is_file():
            raise FileNotFoundError(f"missing masked crop: {image_path}")
        prepared.append(row | {"image_path": str(image_path), "tracklet_key": tracklet_key(row)})
    return sorted(prepared, key=lambda row: (row["frame_idx"], row["shot_id"], row["source_tracklet_id"]))


def appearance_eligible_keys(tracklets: list[dict], min_inside_observations: int = 1) -> set[str]:
    if min_inside_observations < 1:
        raise ValueError("min_inside_observations must be positive")
    inside_frames: dict[str, set[int]] = {}
    for row in tracklets:
        if row.get("cls", "player") != "player" or row.get("court_region") != "inside":
            continue
        inside_frames.setdefault(tracklet_key(row), set()).add(int(row["frame_idx"]))
    return {key for key, frames in inside_frames.items() if len(frames) >= min_inside_observations}


def coverage_stats(
    tracklets: list[dict], prepared: list[dict], min_inside_observations: int = 1
) -> dict:
    eligible_keys = appearance_eligible_keys(tracklets, min_inside_observations)
    covered_keys = {str(row["tracklet_key"]) for row in prepared}
    unexpected = covered_keys - eligible_keys
    if unexpected:
        raise ValueError(f"quality samples map outside eligible tracklets: {sorted(unexpected)}")
    covered = len(covered_keys)
    eligible = len(eligible_keys)
    return {
        "eligible_tracklets": eligible,
        "covered_tracklets": covered,
        "coverage": covered / eligible if eligible else 0.0,
        "missing_tracklet_keys": sorted(eligible_keys - covered_keys),
        "min_inside_observations": min_inside_observations,
    }


def main() -> int:
    args = parse_args()
    if args.workers < 0 or args.workers > 4:
        raise ValueError("--workers must be between 0 and 4")
    if args.min_inside_observations < 1:
        raise ValueError("--min-inside-observations must be positive")
    if args.output_dir.exists() and any(args.output_dir.iterdir()):
        raise FileExistsError(f"refusing to overwrite non-empty output: {args.output_dir}")
    for path in (
        args.quality,
        args.tracklets,
        args.checkpoint,
        args.dataset / "manifest.json",
        args.dataset / "samples.jsonl",
    ):
        if not path.is_file():
            raise FileNotFoundError(f"missing input: {path}")

    import torch
    import torch.nn.functional as torch_functional
    from PIL import Image
    from torch.utils.data import DataLoader, Dataset

    from train_reid_osnet_triplet import (
        evaluation_transform,
        import_torchreid_models,
        model_features,
        sha256,
    )

    quality_rows = read_jsonl(args.quality)
    validate_quality_contract(read_jsonl(args.dataset / "samples.jsonl"), quality_rows)
    tracklet_rows = read_jsonl(args.tracklets)
    prepared = prepare_rows(args.dataset, quality_rows)
    eligible_keys = appearance_eligible_keys(tracklet_rows, args.min_inside_observations)
    prepared = [row for row in prepared if str(row["tracklet_key"]) in eligible_keys]
    coverage = coverage_stats(tracklet_rows, prepared, args.min_inside_observations)
    if not prepared:
        raise RuntimeError("no quality-gated masked crops are eligible for extraction")

    transform = evaluation_transform()

    class MaskedCropDataset(Dataset):
        def __len__(self) -> int:
            return len(prepared)

        def __getitem__(self, index: int) -> tuple:
            row = prepared[index]
            with Image.open(row["image_path"]) as image:
                tensor = transform(image.convert("RGB"))
            return tensor, index

    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    models = import_torchreid_models(args.torchreid_root, args.extra_site_packages)
    model = models.build_model(
        args.model,
        num_classes=int(checkpoint["provenance"]["train_identities"]),
        loss="triplet",
        pretrained=False,
        use_gpu=device.type == "cuda",
    )
    model.load_state_dict(checkpoint["model"])
    model.to(device).eval()
    loader = DataLoader(
        MaskedCropDataset(),
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.workers,
        pin_memory=device.type == "cuda",
        persistent_workers=args.workers > 0,
    )

    extracted: dict[int, list[float]] = {}
    with torch.no_grad():
        for images, indices in loader:
            images = images.to(device, non_blocking=True)
            with torch.autocast(
                device_type=device.type,
                dtype=torch.float16,
                enabled=device.type == "cuda" and not args.no_amp,
            ):
                embeddings = torch_functional.normalize(model_features(model, images), dim=1)
            for index, embedding in zip(indices.tolist(), embeddings.float().cpu()):
                extracted[int(index)] = [round(float(value), 6) for value in embedding]
    if len(extracted) != len(prepared):
        raise RuntimeError(f"embedding coverage mismatch: {len(extracted)} != {len(prepared)}")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    embeddings_path = args.output_dir / "embeddings.jsonl"
    with embeddings_path.open("x") as target:
        for index, row in enumerate(prepared):
            output = {
                "sample_id": row["sample_id"],
                "frame_idx": int(row["frame_idx"]),
                "shot_id": int(row["shot_id"]),
                "source_tracklet_id": int(row["source_tracklet_id"]),
                "positive_group_key": row["positive_group_key"],
                "tracklet_key": row["tracklet_key"],
                "embedding": extracted[index],
            }
            target.write(json.dumps(output, ensure_ascii=False, sort_keys=True) + "\n")
    manifest = {
        "schema_version": 1,
        "git_commit": args.git_commit,
        "model": args.model,
        "checkpoint": str(args.checkpoint),
        "checkpoint_sha256": sha256(args.checkpoint),
        "checkpoint_epoch": int(checkpoint["epoch"]),
        "dataset_manifest": str(args.dataset / "manifest.json"),
        "dataset_manifest_sha256": sha256(args.dataset / "manifest.json"),
        "quality": str(args.quality),
        "quality_sha256": sha256(args.quality),
        "tracklets": str(args.tracklets),
        "tracklets_sha256": sha256(args.tracklets),
        "embeddings": str(embeddings_path),
        "embeddings_sha256": sha256(embeddings_path),
        "samples": len(prepared),
        "coverage": coverage,
        "parameters": {
            "batch_size": args.batch_size,
            "device": args.device,
            "workers": args.workers,
            "amp": device.type == "cuda" and not args.no_amp,
            "min_inside_observations": args.min_inside_observations,
        },
    }
    (args.output_dir / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True) + "\n"
    )
    print(json.dumps({"samples": len(prepared), **coverage}, sort_keys=True), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
