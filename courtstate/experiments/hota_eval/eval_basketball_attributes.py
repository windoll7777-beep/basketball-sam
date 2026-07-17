"""Aggregate basketball attributes by tracklet and evaluate identity evidence."""
from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from eval_tracklet_prototypes import best_metrics, fixed_metrics


REGION_WEIGHTS = {"torso": 0.10, "shorts": 0.10, "socks": 0.35, "shoes": 0.45}


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def aggregate(rows: list[dict]) -> dict:
    regions = {}
    for name in REGION_WEIGHTS:
        values = [row["attributes"][name] for row in rows if row["attributes"][name]["vector"] is not None]
        if not values:
            regions[name] = {"vector": None, "color": "unknown", "stability": 0.0, "samples": 0}
            continue
        vectors = np.asarray([value["vector"] for value in values], dtype=np.float32)
        colors = Counter(value["color"] for value in values)
        color, count = colors.most_common(1)[0]
        regions[name] = {
            "vector": np.median(vectors, axis=0).round(3).tolist(),
            "color": color,
            "stability": round(count / len(values), 4),
            "samples": len(values),
        }
    return regions


def similarity(left: dict, right: dict) -> float | None:
    total = weight_sum = 0.0
    for name, base_weight in REGION_WEIGHTS.items():
        left_region, right_region = left["regions"][name], right["regions"][name]
        if left_region["vector"] is None or right_region["vector"] is None:
            continue
        left_lab = np.asarray(left_region["vector"][3:], dtype=np.float32)
        right_lab = np.asarray(right_region["vector"][3:], dtype=np.float32)
        distance = float(np.linalg.norm(left_lab - right_lab))
        stability = min(float(left_region["stability"]), float(right_region["stability"]))
        weight = base_weight * max(0.25, stability)
        total += float(np.exp(-distance / 45.0)) * weight
        weight_sum += weight
    return total / weight_sum if weight_sum else None


def self_test() -> int:
    left = {"regions": {name: {"vector": [0, 0, 0, 100, 120, 140], "stability": 1.0} for name in REGION_WEIGHTS}}
    same = {"regions": {name: {"vector": [0, 0, 0, 101, 121, 141], "stability": 1.0} for name in REGION_WEIGHTS}}
    different = {"regions": {name: {"vector": [0, 0, 0, 220, 30, 30], "stability": 1.0} for name in REGION_WEIGHTS}}
    assert similarity(left, same) > similarity(left, different)
    print("ok", flush=True)
    return 0


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--attributes", type=Path)
    parser.add_argument("--pairs", type=Path)
    parser.add_argument("--prototypes-output", type=Path)
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    if args.self_test:
        return self_test()
    if args.attributes is None or args.pairs is None or args.prototypes_output is None:
        raise ValueError("--attributes, --pairs, and --prototypes-output required")
    by_group: dict[str, list[dict]] = defaultdict(list)
    for row in read_jsonl(args.attributes):
        by_group[row["positive_group_key"]].append(row)
    prototypes = []
    for group, rows in sorted(by_group.items()):
        first = rows[0]
        prototypes.append({
            "tracklet_key": group.replace("shot", "").replace("tracklet", ""),
            "positive_group_key": group,
            "shot_id": first["shot_id"],
            "tracklet_id": first["source_tracklet_id"],
            "sample_count": len(rows),
            "regions": aggregate(rows),
        })
    args.prototypes_output.parent.mkdir(parents=True, exist_ok=True)
    with args.prototypes_output.open("w") as target:
        for row in prototypes:
            target.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
    prototype_by_key = {row["tracklet_key"]: row for row in prototypes}
    pairs = [row for row in read_jsonl(args.pairs) if row.get("validity") == "player_pair" and row.get("label") in {"same", "different"}]
    split_scores = {split: [] for split in ("train", "validation", "test")}
    for pair in pairs:
        left = prototype_by_key.get(pair["left_tracklet_key"])
        right = prototype_by_key.get(pair["right_tracklet_key"])
        if left is None or right is None:
            continue
        score = similarity(left, right)
        if score is not None:
            split_scores[pair["split"]].append((score, int(pair["label"] == "same")))
    train_metrics = best_metrics(split_scores["train"])
    threshold = train_metrics["threshold"]
    result = {
        "tracklets": len(prototypes),
        "train": fixed_metrics(split_scores["train"], threshold),
        "validation": fixed_metrics(split_scores["validation"], threshold),
        "test": fixed_metrics(split_scores["test"], threshold),
    }
    print(json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
