"""Run frozen temporal identity head inference for one split, once.

加载训练产物 manifest 绑定的冻结权重,对指定 split 的 pair 逐对算余弦距离,
输出 distances.jsonl(只含 pair_id/distance/split,不含 label)与
infer-manifest.json(权重/cache/adapter 全链 checksum 绑定)。
本脚本不做任何选择或调参;对 test split 的整个项目生命周期只应执行一次。
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

from train_temporal_identity_head import (
    TrainError,
    TemporalIdentityHead,
    _load_json,
    compute_pair_distances,
    load_bound_inputs,
    sequence_index,
    sha256_file,
    write_json,
    write_jsonl,
)

SPLITS = ("train", "tune", "test")


def infer(args: argparse.Namespace) -> dict:
    output: Path = args.output
    if output.exists():
        raise FileExistsError(f"output already exists: {output}")
    training_manifest_path: Path = args.training_manifest
    training_manifest = _load_json(training_manifest_path, "training manifest")
    outputs = training_manifest.get("outputs") or {}
    weights_path = training_manifest_path.parent / "head-weights.pt"
    if not weights_path.is_file() or outputs.get("head-weights.pt") != sha256_file(
        weights_path
    ):
        raise TrainError("frozen head weights checksum mismatch")
    bound_cache = (training_manifest.get("inputs") or {}).get("cache_manifest") or {}
    record_path = training_manifest_path.parent / "training-record.json"
    if not record_path.is_file() or outputs.get(
        "training-record.json"
    ) != sha256_file(record_path):
        raise TrainError("training record checksum mismatch")
    record = _load_json(record_path, "training record")
    config = record.get("config") or {}

    inputs = load_bound_inputs(args.cache, args.dataset)
    if bound_cache.get("sha256") != inputs["cache_manifest_sha256"]:
        raise TrainError("training manifest does not bind this cache")

    arrays = inputs["arrays"]
    seq_index = sequence_index(arrays)
    pairs = sorted(
        (row for row in inputs["labels"] if row.get("split") == args.split),
        key=lambda row: row["pair_id"],
    )
    if not pairs:
        raise TrainError(f"no pairs for split: {args.split}")

    model = TemporalIdentityHead(
        dim=int(config.get("dim", 128)),
        heads=int(config.get("heads", 4)),
        ff_dim=int(config.get("ff_dim", 256)),
        dropout=float(config.get("dropout", 0.1)),
    )
    state = torch.load(weights_path, map_location="cpu", weights_only=True)
    model.load_state_dict(state)
    scored = compute_pair_distances(
        model, arrays, pairs, seq_index, inputs["motion"]
    )

    output.mkdir(parents=True)
    distances_path = output / "distances.jsonl"
    write_jsonl(
        distances_path,
        [
            {"distance": row["distance"], "pair_id": row["pair_id"], "split": args.split}
            for row in scored
        ],
    )
    manifest = {
        "infer_mode": "temporal_identity_head_inference",
        "inputs": {
            "adapter_manifest": {
                "path": str(args.dataset / "manifest.json"),
                "sha256": inputs["adapter_manifest_sha256"],
            },
            "cache_manifest": {
                "path": str(args.cache / "cache-manifest.json"),
                "sha256": inputs["cache_manifest_sha256"],
            },
            "training_manifest": {
                "path": str(training_manifest_path),
                "sha256": sha256_file(training_manifest_path),
            },
            "weights": {
                "path": str(weights_path),
                "sha256": sha256_file(weights_path),
            },
        },
        "outputs": {"distances.jsonl": sha256_file(distances_path)},
        "runtime": {"device": "cpu", "torch": torch.__version__},
        "schema_version": 1,
        "split": args.split,
        "summary": {"pairs": len(scored)},
    }
    write_json(output / "infer-manifest.json", manifest)
    return manifest


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", required=True, type=Path)
    parser.add_argument("--dataset", required=True, type=Path)
    parser.add_argument("--training-manifest", required=True, type=Path)
    parser.add_argument("--split", choices=SPLITS, required=True)
    parser.add_argument("--output", required=True, type=Path)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        manifest = infer(args)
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
