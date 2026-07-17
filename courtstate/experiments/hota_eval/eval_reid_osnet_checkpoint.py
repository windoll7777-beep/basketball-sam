"""Evaluate one frozen OSNet checkpoint with a validation-selected threshold."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from eval_reid_training_baselines import fixed_metrics, select_validation_threshold
from train_reid_osnet_triplet import (
    ReIDDataset,
    evaluation_transform,
    import_torchreid_models,
    read_jsonl,
    score_pairs,
    sha256,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest-dir", required=True, type=Path)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--torchreid-root", required=True, type=Path)
    parser.add_argument("--extra-site-packages", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--scored-output", type=Path)
    parser.add_argument("--model", default="osnet_x1_0")
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--no-amp", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.output.exists():
        raise FileExistsError(f"refusing to overwrite output: {args.output}")
    if args.scored_output is not None and args.scored_output.exists():
        raise FileExistsError(f"refusing to overwrite scored output: {args.scored_output}")
    if args.scored_output is not None and args.output.resolve() == args.scored_output.resolve():
        raise ValueError("--output and --scored-output must be different paths")
    if args.workers < 0 or args.workers > 4:
        raise ValueError("--workers must be between 0 and 4")
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")

    samples = read_jsonl(args.manifest_dir / "samples.jsonl")
    evaluation_pairs = [
        row
        for row in read_jsonl(args.manifest_dir / "evaluation_pairs.jsonl")
        if row.get("source_role") == "evaluation"
        and row.get("status") == "eligible"
        and row.get("split") in ("validation", "test")
        and row.get("label") in ("same", "different")
    ]
    required_tracklets = {
        str(key)
        for row in evaluation_pairs
        for key in (row["left_tracklet_key"], row["right_tracklet_key"])
    }
    evaluation_rows = [
        row
        for row in samples
        if row["split"] in ("validation", "test") and str(row["tracklet_key"]) in required_tracklets
    ]
    loader = DataLoader(
        ReIDDataset(evaluation_rows, {}, evaluation_transform()),
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.workers,
        pin_memory=device.type == "cuda",
        persistent_workers=args.workers > 0,
    )

    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    num_classes = int(checkpoint["provenance"]["train_identities"])
    models = import_torchreid_models(args.torchreid_root, args.extra_site_packages)
    model = models.build_model(
        args.model,
        num_classes=num_classes,
        loss="triplet",
        pretrained=False,
        use_gpu=device.type == "cuda",
    )
    model.load_state_dict(checkpoint["model"])
    model.to(device)
    scored = score_pairs(model, loader, evaluation_pairs, device, device.type == "cuda" and not args.no_amp)
    if len(scored) != len(evaluation_pairs):
        raise RuntimeError(f"pair coverage mismatch: {len(scored)} != {len(evaluation_pairs)}")
    validation_rows = [row for row in scored if row["split"] == "validation"]
    test_rows = [row for row in scored if row["split"] == "test"]
    selected = select_validation_threshold(validation_rows)
    if selected["status"] != "ok":
        raise RuntimeError(f"validation threshold selection failed: {selected}")
    threshold = float(selected["threshold"])
    output = {
        "schema_version": 1,
        "model": args.model,
        "checkpoint": str(args.checkpoint),
        "checkpoint_sha256": sha256(args.checkpoint),
        "checkpoint_epoch": int(checkpoint["epoch"]),
        "manifest_dir": str(args.manifest_dir),
        "manifest_sha256": sha256(args.manifest_dir / "manifest.json"),
        "validation_selection": selected,
        "fixed_threshold_test": fixed_metrics(test_rows, threshold),
        "coverage": {"validation": len(validation_rows), "test": len(test_rows)},
    }
    if args.scored_output is not None:
        args.scored_output.parent.mkdir(parents=True, exist_ok=True)
        with args.scored_output.open("w") as target:
            for row in sorted(scored, key=lambda item: (str(item["split"]), str(item["pair_id"]))):
                target.write(json.dumps(row, sort_keys=True) + "\n")
        output["scored_pairs"] = str(args.scored_output)
        output["scored_pairs_sha256"] = sha256(args.scored_output)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, indent=2, sort_keys=True) + "\n")
    print(json.dumps(output, sort_keys=True), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
