"""Validate a ReID training manifest before baseline or GPU training."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


SPLITS = ("train", "validation", "test")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest-dir", required=True, type=Path)
    parser.add_argument("--skip-image-files", action="store_true")
    return parser.parse_args()


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def unique_by(rows: list[dict], key: str) -> dict[str, dict]:
    output = {}
    for row in rows:
        value = str(row[key])
        if value in output:
            raise ValueError(f"duplicate {key}: {value}")
        output[value] = row
    return output


def validate_records(
    manifest: dict,
    identities: list[dict],
    samples: list[dict],
    hard_negatives: list[dict],
    evaluation_pairs: list[dict],
    check_image_files: bool,
) -> dict:
    if manifest.get("schema_version") != 1:
        raise ValueError(f"unsupported schema_version: {manifest.get('schema_version')}")
    if not manifest.get("git_commit"):
        raise ValueError("git_commit is required")
    identity_by_id = unique_by(identities, "identity_id")
    sample_by_id = unique_by(samples, "sample_id")

    identity_splits: dict[str, set[str]] = {}
    tracklet_splits: dict[str, set[str]] = {}
    missing_images = []
    for sample in samples:
        identity_id = str(sample["identity_id"])
        identity = identity_by_id.get(identity_id)
        if identity is None:
            raise ValueError(f"sample references unknown identity: {sample['sample_id']} -> {identity_id}")
        split = str(sample["split"])
        if split not in SPLITS or split != identity["split"]:
            raise ValueError(f"sample split mismatch: {sample['sample_id']} -> {split}/{identity['split']}")
        identity_splits.setdefault(identity_id, set()).add(split)
        tracklet_splits.setdefault(str(sample["tracklet_key"]), set()).add(split)
        if check_image_files and not Path(sample["image_path"]).is_file():
            missing_images.append(str(sample["image_path"]))
    leaking_identities = sorted(key for key, splits in identity_splits.items() if len(splits) != 1)
    leaking_tracklets = sorted(key for key, splits in tracklet_splits.items() if len(splits) != 1)
    if leaking_identities or leaking_tracklets:
        raise ValueError(f"split leakage: identities={leaking_identities} tracklets={leaking_tracklets}")
    if missing_images:
        raise ValueError(f"missing image files ({len(missing_images)}): {missing_images[:5]}")

    seen_negative_pairs = set()
    for row in hard_negatives:
        left = sample_by_id.get(str(row["left_sample_id"]))
        right = sample_by_id.get(str(row["right_sample_id"]))
        if left is None or right is None:
            raise ValueError(f"hard negative references missing sample: {row}")
        if left["split"] != "train" or right["split"] != "train":
            raise ValueError(f"hard negative is not train-only: {row}")
        if left["identity_id"] == right["identity_id"]:
            raise ValueError(f"hard negative shares identity: {row}")
        if int(left["frame_idx"]) != int(right["frame_idx"]) or str(left.get("team_id")) != str(right.get("team_id")):
            raise ValueError(f"hard negative evidence mismatch: {row}")
        pair_key = tuple(sorted((str(row["left_sample_id"]), str(row["right_sample_id"]))))
        if pair_key in seen_negative_pairs:
            raise ValueError(f"duplicate hard negative: {pair_key}")
        seen_negative_pairs.add(pair_key)

    pair_statuses = {"eligible": 0, "cross_split": 0, "missing_clean_identity": 0}
    for row in evaluation_pairs:
        status = str(row["status"])
        if status not in pair_statuses:
            raise ValueError(f"unknown evaluation pair status: {status}")
        pair_statuses[status] += 1
        left_id, right_id = row.get("left_identity_id"), row.get("right_identity_id")
        if status == "missing_clean_identity":
            if left_id in identity_by_id and right_id in identity_by_id:
                raise ValueError(f"pair marked missing but both identities exist: {row['pair_id']}")
            continue
        if left_id not in identity_by_id or right_id not in identity_by_id:
            raise ValueError(f"evaluation pair references unknown identity: {row['pair_id']}")
        left_split = identity_by_id[left_id]["split"]
        right_split = identity_by_id[right_id]["split"]
        if status == "eligible" and (left_split != right_split or row.get("split") != left_split):
            raise ValueError(f"eligible pair split mismatch: {row['pair_id']}")
        if status == "cross_split" and (left_split == right_split or row.get("split") is not None):
            raise ValueError(f"cross-split pair mismatch: {row['pair_id']}")

    pair_by_id = {str(row["pair_id"]): row for row in evaluation_pairs}
    split_anchors = manifest.get("split_anchors", {})
    for split in ("validation", "test"):
        anchor = split_anchors.get(split)
        if not anchor:
            continue
        anchor_pairs = [pair_by_id.get(str(pair_id)) for pair_id in anchor.get("pair_ids", [])]
        if any(row is None for row in anchor_pairs):
            raise ValueError(f"unknown {split} split anchor pair")
        if {row["label"] for row in anchor_pairs} != {"same", "different"}:
            raise ValueError(f"{split} split anchors require same and different labels")
        if any(row["status"] != "eligible" or row.get("split") != split for row in anchor_pairs):
            raise ValueError(f"{split} split anchor is not eligible in its declared split")

    split_counts = {
        split: {
            "identities": sum(row["split"] == split for row in identities),
            "samples": sum(row["split"] == split for row in samples),
        }
        for split in SPLITS
    }
    audit = manifest.get("audit", {})
    expected = {
        "accepted_identities": len(identities),
        "accepted_samples": len(samples),
        "hard_negatives": len(hard_negatives),
        "evaluation_pairs": len(evaluation_pairs),
        "eligible_evaluation_pairs": pair_statuses["eligible"],
        "cross_split_evaluation_pairs": pair_statuses["cross_split"],
        "splits": split_counts,
    }
    for key, value in expected.items():
        if audit.get(key) != value:
            raise ValueError(f"manifest audit mismatch for {key}: {audit.get(key)} != {value}")
    return expected | {"missing_clean_identity_pairs": pair_statuses["missing_clean_identity"], "image_files_checked": check_image_files}


def main() -> int:
    args = parse_args()
    required = ("manifest.json", "identities.jsonl", "samples.jsonl", "hard_negatives.jsonl", "evaluation_pairs.jsonl")
    missing = [name for name in required if not (args.manifest_dir / name).is_file()]
    if missing:
        raise FileNotFoundError(f"missing manifest files: {missing}")
    manifest = json.loads((args.manifest_dir / "manifest.json").read_text())
    result = validate_records(
        manifest,
        read_jsonl(args.manifest_dir / "identities.jsonl"),
        read_jsonl(args.manifest_dir / "samples.jsonl"),
        read_jsonl(args.manifest_dir / "hard_negatives.jsonl"),
        read_jsonl(args.manifest_dir / "evaluation_pairs.jsonl"),
        not args.skip_image_files,
    )
    print(json.dumps(result, ensure_ascii=False, sort_keys=True), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
