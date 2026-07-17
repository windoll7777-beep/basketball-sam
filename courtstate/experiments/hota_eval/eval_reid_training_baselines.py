"""Evaluate frozen ReID baselines on the identity-disjoint training manifest.

Thresholds are selected on validation only. Trusted identity anchors are
excluded from held-out metrics because they participated in identity creation.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from pathlib import Path

import numpy as np


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest-dir", required=True, type=Path)
    parser.add_argument("--pair-score", action="append", default=[], help="NAME=PATH#FIELD")
    parser.add_argument("--kpr-prototype", action="append", default=[], help="NAME=PATH#PREFIX")
    parser.add_argument("--output", required=True, type=Path)
    return parser.parse_args()


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def canonical_pair_id(left: str, right: str) -> str:
    return "__".join(sorted((str(left), str(right))))


def parse_source(spec: str) -> tuple[str, Path, str]:
    if "=" not in spec or "#" not in spec:
        raise ValueError(f"source must be NAME=PATH#FIELD, got: {spec}")
    name, payload = spec.split("=", 1)
    path, field = payload.rsplit("#", 1)
    if not name or not path or not field:
        raise ValueError(f"source must be NAME=PATH#FIELD, got: {spec}")
    return name, Path(path), field


def safe_div(numerator: int, denominator: int) -> float:
    return numerator / denominator if denominator else 0.0


def fixed_metrics(rows: list[dict], threshold: float) -> dict:
    true_positive = sum(row["score"] >= threshold and row["label"] == "same" for row in rows)
    false_positive = sum(row["score"] >= threshold and row["label"] == "different" for row in rows)
    true_negative = sum(row["score"] < threshold and row["label"] == "different" for row in rows)
    false_negative = sum(row["score"] < threshold and row["label"] == "same" for row in rows)
    precision = safe_div(true_positive, true_positive + false_positive)
    recall = safe_div(true_positive, true_positive + false_negative)
    return {
        "pairs": len(rows),
        "same": sum(row["label"] == "same" for row in rows),
        "different": sum(row["label"] == "different" for row in rows),
        "threshold": threshold,
        "true_positive": true_positive,
        "false_positive": false_positive,
        "true_negative": true_negative,
        "false_negative": false_negative,
        "precision": precision,
        "recall": recall,
        "f1": safe_div(2 * precision * recall, precision + recall),
        "false_merge_pair_ids": sorted(
            row["pair_id"] for row in rows if row["score"] >= threshold and row["label"] == "different"
        ),
        "missed_merge_pair_ids": sorted(
            row["pair_id"] for row in rows if row["score"] < threshold and row["label"] == "same"
        ),
    }


def select_validation_threshold(rows: list[dict]) -> dict:
    if not rows:
        return {"status": "insufficient", "reason": "no_validation_pairs"}
    labels = {row["label"] for row in rows}
    if labels != {"same", "different"}:
        return {"status": "insufficient", "reason": "validation_requires_both_classes", "labels": sorted(labels)}
    scores = sorted({float(row["score"]) for row in rows})
    candidates = scores + [math.nextafter(scores[-1], math.inf)]
    evaluated = [fixed_metrics(rows, threshold) for threshold in candidates]
    best = max(
        evaluated,
        key=lambda result: (
            result["f1"],
            result["precision"],
            -result["false_positive"],
            result["threshold"],
        ),
    )
    return {"status": "ok", **best}


def kpr_similarity(left: dict, right: dict, prefix: str) -> float | None:
    left_embedding = np.asarray(left[f"{prefix}_embedding"], dtype=np.float32)
    right_embedding = np.asarray(right[f"{prefix}_embedding"], dtype=np.float32)
    left_visibility = np.asarray(left[f"{prefix}_visibility"], dtype=np.float32)
    right_visibility = np.asarray(right[f"{prefix}_visibility"], dtype=np.float32)
    weights = left_visibility * right_visibility
    if not weights.any():
        return None
    numerator = np.sum(left_embedding * right_embedding, axis=1)
    denominator = np.linalg.norm(left_embedding, axis=1) * np.linalg.norm(right_embedding, axis=1)
    part_scores = np.divide(numerator, denominator, out=np.zeros_like(numerator), where=denominator > 0)
    return float(np.sum(part_scores * weights) / np.sum(weights))


def eligible_evaluation_pairs(rows: list[dict]) -> list[dict]:
    return [
        row
        for row in rows
        if row.get("status") == "eligible"
        and row.get("source_role") == "evaluation"
        and row.get("label") in {"same", "different"}
        and row.get("split") in {"train", "validation", "test"}
    ]


def evaluate_model(name: str, scored_rows: list[dict], source: dict) -> tuple[dict, list[dict]]:
    by_split = {
        split: sorted((row for row in scored_rows if row["split"] == split), key=lambda row: row["pair_id"])
        for split in ("train", "validation", "test")
    }
    selected = select_validation_threshold(by_split["validation"])
    output = {
        "name": name,
        "source": source,
        "covered_pairs": len(scored_rows),
        "coverage_by_split": {split: len(rows) for split, rows in by_split.items()},
        "validation_selection": selected,
    }
    if selected["status"] == "ok":
        threshold = float(selected["threshold"])
        output["fixed_threshold_metrics"] = {
            split: fixed_metrics(rows, threshold) for split, rows in by_split.items()
        }
    return output, sorted(scored_rows, key=lambda row: (row["split"], row["pair_id"]))


def load_pair_score_model(name: str, path: Path, field: str, pairs: list[dict]) -> tuple[dict, list[dict]]:
    scores = {}
    metadata = {}
    for row in read_jsonl(path):
        left = row.get("left_tracklet_key")
        right = row.get("right_tracklet_key")
        if not left or not right or row.get(field) is None:
            continue
        pair_id = canonical_pair_id(left, right)
        scores[pair_id] = float(row[field])
        metadata[pair_id] = {key: row.get(key) for key in ("same_team", "stratum") if key in row}
    scored = [
        pair | metadata.get(pair["pair_id"], {}) | {"model": name, "score": scores[pair["pair_id"]]}
        for pair in pairs
        if pair["pair_id"] in scores
    ]
    return {"type": "pair_score", "path": str(path), "sha256": sha256(path), "field": field}, scored


def load_kpr_model(name: str, path: Path, prefix: str, pairs: list[dict]) -> tuple[dict, list[dict]]:
    prototypes = {str(row["tracklet_key"]): row for row in read_jsonl(path)}
    scored = []
    for pair in pairs:
        left = prototypes.get(str(pair["left_tracklet_key"]))
        right = prototypes.get(str(pair["right_tracklet_key"]))
        if left is None or right is None:
            continue
        score = kpr_similarity(left, right, prefix)
        if score is not None:
            scored.append(pair | {"model": name, "score": score})
    return {
        "type": "kpr_prototype",
        "path": str(path),
        "sha256": sha256(path),
        "prefix": prefix,
        "prototype_tracklets": len(prototypes),
    }, scored


def main() -> int:
    args = parse_args()
    if not args.pair_score and not args.kpr_prototype:
        raise ValueError("at least one --pair-score or --kpr-prototype is required")
    if args.output.exists() and any(args.output.iterdir()):
        raise FileExistsError(f"refusing to overwrite non-empty output: {args.output}")
    pair_path = args.manifest_dir / "evaluation_pairs.jsonl"
    pairs = eligible_evaluation_pairs(read_jsonl(pair_path))
    args.output.mkdir(parents=True, exist_ok=True)
    models = []
    all_scored = []
    names = set()
    for spec in args.pair_score:
        name, path, field = parse_source(spec)
        if name in names:
            raise ValueError(f"duplicate model name: {name}")
        names.add(name)
        source, scored = load_pair_score_model(name, path, field, pairs)
        result, rows = evaluate_model(name, scored, source)
        models.append(result)
        all_scored.extend(rows)
    for spec in args.kpr_prototype:
        name, path, prefix = parse_source(spec)
        if name in names:
            raise ValueError(f"duplicate model name: {name}")
        names.add(name)
        source, scored = load_kpr_model(name, path, prefix, pairs)
        result, rows = evaluate_model(name, scored, source)
        models.append(result)
        all_scored.extend(rows)
    output = {
        "schema_version": 1,
        "manifest_dir": str(args.manifest_dir),
        "evaluation_pairs": str(pair_path),
        "evaluation_pairs_sha256": sha256(pair_path),
        "eligible_heldout_pairs": len(pairs),
        "models": models,
    }
    scored_path = args.output / "scored_pairs.jsonl"
    with scored_path.open("w") as target:
        for row in all_scored:
            target.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
    output["scored_pairs"] = str(scored_path)
    output["scored_pairs_sha256"] = sha256(scored_path)
    (args.output / "metrics.json").write_text(json.dumps(output, ensure_ascii=False, indent=2, sort_keys=True) + "\n")
    print(json.dumps(output, ensure_ascii=False, sort_keys=True), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
