"""Validate SAM-assisted ReID smoke output without model dependencies."""
from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import cv2


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("dataset", type=Path)
    args = parser.parse_args()
    manifest = json.loads((args.dataset / "manifest.json").read_text())
    samples = read_jsonl(args.dataset / "samples.jsonl")
    negatives = read_jsonl(args.dataset / "negative_pairs.jsonl")
    sample_by_id = {row["sample_id"]: row for row in samples}
    if len(sample_by_id) != len(samples):
        raise AssertionError("duplicate sample_id")

    group_frames: dict[str, set[int]] = defaultdict(set)
    for row in samples:
        group = row["positive_group_key"]
        frame_idx = int(row["frame_idx"])
        if frame_idx in group_frames[group]:
            raise AssertionError(f"positive group has multiple players in frame: {group} f{frame_idx}")
        group_frames[group].add(frame_idx)
        for key in ("mask_path", "bbox_crop_path", "masked_crop_path", "rgba_crop_path", "frame_crop_path"):
            path = args.dataset / row[key]
            if not path.exists():
                raise AssertionError(f"missing {path}")
        mask = cv2.imread(str(args.dataset / row["mask_path"]), cv2.IMREAD_GRAYSCALE)
        bbox = cv2.imread(str(args.dataset / row["bbox_crop_path"]))
        if mask is None or bbox is None or not mask.any():
            raise AssertionError(f"invalid mask/crop: {row['sample_id']}")
        expected_width, expected_height = row["crop_size"]
        if mask.shape != (expected_height, expected_width) or bbox.shape[:2] != mask.shape:
            raise AssertionError(f"crop shape mismatch: {row['sample_id']}")

    for pair in negatives:
        left = sample_by_id[pair["a"]]
        right = sample_by_id[pair["b"]]
        if left["positive_group_key"] == right["positive_group_key"]:
            raise AssertionError(f"negative has same ID: {pair}")
        if left["frame_idx"] != right["frame_idx"]:
            raise AssertionError(f"negative is not same-frame: {pair}")
    if manifest["stats"]["valid_samples"] != len(samples):
        raise AssertionError("manifest sample count mismatch")
    print(f"ok samples={len(samples)} groups={len(group_frames)} negatives={len(negatives)}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
