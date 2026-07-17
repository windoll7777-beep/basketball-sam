"""Compare global and visible-part ReID scores on fixed pair files."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def cosine(left: list[float], right: list[float]) -> float:
    a = np.asarray(left, dtype=np.float32)
    b = np.asarray(right, dtype=np.float32)
    denominator = float(np.linalg.norm(a) * np.linalg.norm(b))
    return float(np.dot(a, b) / denominator) if denominator else 0.0


def scores(left: dict, right: dict) -> dict[str, float | None]:
    global_score = cosine(left["embeddings"]["global"], right["embeddings"]["global"])
    common = sorted((set(left["embeddings"]) & set(right["embeddings"])) - {"global"})
    part_values = [cosine(left["embeddings"][name], right["embeddings"][name]) for name in common]
    part_score = float(np.mean(part_values)) if part_values else None
    combined = 0.5 * global_score + 0.5 * part_score if part_score is not None else global_score
    return {"global": global_score, "parts": part_score, "global_parts": combined, "common_parts": len(common)}


def metrics(rows: list[tuple[float, int]]) -> dict:
    rows = sorted(rows, reverse=True)
    positives = sum(label for _, label in rows)
    negatives = len(rows) - positives
    true_positive = false_positive = 0
    previous_recall = 0.0
    average_precision = 0.0
    best = {"f1": 0.0, "threshold": None, "precision": 0.0, "recall": 0.0}
    auc_area = 0.0
    previous_fpr = previous_tpr = 0.0
    for score, label in rows:
        true_positive += label
        false_positive += 1 - label
        precision = true_positive / (true_positive + false_positive)
        recall = true_positive / positives if positives else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        if label:
            average_precision += precision * (recall - previous_recall)
            previous_recall = recall
        false_positive_rate = false_positive / negatives if negatives else 0.0
        true_positive_rate = recall
        auc_area += (false_positive_rate - previous_fpr) * (true_positive_rate + previous_tpr) / 2
        previous_fpr, previous_tpr = false_positive_rate, true_positive_rate
        if f1 > best["f1"]:
            best = {"f1": f1, "threshold": score, "precision": precision, "recall": recall}
    return {"pairs": len(rows), "positives": positives, "negatives": negatives, "roc_auc": auc_area, "average_precision": average_precision, **best}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--embeddings", required=True, type=Path)
    parser.add_argument("--positive-pairs", required=True, type=Path)
    parser.add_argument("--negative-pairs", required=True, type=Path)
    args = parser.parse_args()
    embeddings = {row["sample_id"]: row for row in read_jsonl(args.embeddings)}
    pairs = [(row, 1) for row in read_jsonl(args.positive_pairs)] + [(row, 0) for row in read_jsonl(args.negative_pairs)]
    scored = {"global": [], "parts": [], "global_parts": []}
    common_parts = []
    for pair, label in pairs:
        if pair["a"] not in embeddings or pair["b"] not in embeddings:
            continue
        pair_scores = scores(embeddings[pair["a"]], embeddings[pair["b"]])
        common_parts.append(pair_scores["common_parts"])
        for name in scored:
            if pair_scores[name] is not None:
                scored[name].append((float(pair_scores[name]), label))
    result = {name: metrics(rows) for name, rows in scored.items()}
    result["mean_common_parts"] = float(np.mean(common_parts)) if common_parts else 0.0
    print(json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
