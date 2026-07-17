"""Evaluate tracklet prototypes against human-reviewed identity pairs."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def similarity(left: dict, right: dict, prefix: str) -> float | None:
    left_embedding = np.asarray(left[f"{prefix}_embedding"], dtype=np.float32)
    right_embedding = np.asarray(right[f"{prefix}_embedding"], dtype=np.float32)
    left_visibility = np.asarray(left[f"{prefix}_visibility"], dtype=np.float32)
    right_visibility = np.asarray(right[f"{prefix}_visibility"], dtype=np.float32)
    weights = left_visibility * right_visibility
    if not weights.any():
        return None
    numerator = np.sum(left_embedding * right_embedding, axis=1)
    denominator = np.linalg.norm(left_embedding, axis=1) * np.linalg.norm(right_embedding, axis=1)
    scores = np.divide(numerator, denominator, out=np.zeros_like(numerator), where=denominator > 0)
    return float(np.sum(scores * weights) / np.sum(weights))


def best_metrics(scored: list[tuple[float, int]]) -> dict:
    best = {"f1": 0.0}
    for threshold in sorted({score for score, _ in scored}):
        tp = fp = tn = fn = 0
        for score, label in scored:
            predicted = score >= threshold
            tp += predicted and label == 1
            fp += predicted and label == 0
            tn += not predicted and label == 0
            fn += not predicted and label == 1
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        if f1 > best["f1"]:
            best = {"threshold": threshold, "precision": precision, "recall": recall, "f1": f1,
                    "true_positive": tp, "false_positive": fp, "true_negative": tn, "false_negative": fn}
    return best


def fixed_metrics(scored: list[tuple[float, int]], threshold: float) -> dict:
    tp = sum(score >= threshold and label == 1 for score, label in scored)
    fp = sum(score >= threshold and label == 0 for score, label in scored)
    tn = sum(score < threshold and label == 0 for score, label in scored)
    fn = sum(score < threshold and label == 1 for score, label in scored)
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {"pairs": len(scored), "threshold": threshold, "precision": precision, "recall": recall, "f1": f1,
            "true_positive": tp, "false_positive": fp, "true_negative": tn, "false_negative": fn}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--prototypes", required=True, type=Path)
    parser.add_argument("--pairs", required=True, type=Path)
    args = parser.parse_args()
    prototypes = {row["tracklet_key"]: row for row in read_jsonl(args.prototypes)}
    pairs = [row for row in read_jsonl(args.pairs) if row.get("validity") == "player_pair" and row.get("label") in {"same", "different"}]
    output = {"labeled": len(pairs), "prototype_tracklets": len(prototypes)}
    covered_pairs = [pair for pair in pairs if pair["left_tracklet_key"] in prototypes and pair["right_tracklet_key"] in prototypes]
    appearance = [(float(pair["appearance_cosine"]), int(pair["label"] == "same")) for pair in covered_pairs]
    output["appearance_cosine"] = {"covered_pairs": len(appearance), **best_metrics(appearance)}
    for prefix in ("mean", "weighted", "medoid"):
        scored = []
        for pair in pairs:
            left = prototypes.get(pair["left_tracklet_key"])
            right = prototypes.get(pair["right_tracklet_key"])
            if left is None or right is None:
                continue
            score = similarity(left, right, prefix)
            if score is not None:
                scored.append((score, int(pair["label"] == "same")))
        output[prefix] = {"covered_pairs": len(scored), **best_metrics(scored)}
    split_scores: dict[str, dict[str, list[tuple[float, int]]]] = {}
    for name in ("appearance_cosine", "medoid"):
        split_scores[name] = {split: [] for split in ("train", "validation", "test")}
        for pair in covered_pairs:
            if name == "appearance_cosine":
                score = float(pair["appearance_cosine"])
            else:
                score = similarity(prototypes[pair["left_tracklet_key"]], prototypes[pair["right_tracklet_key"]], "medoid")
            if score is not None:
                split_scores[name][pair["split"]].append((score, int(pair["label"] == "same")))
        threshold = best_metrics(split_scores[name]["train"])["threshold"]
        output[f"{name}_split"] = {
            split: fixed_metrics(scores, threshold) for split, scores in split_scores[name].items()
        }
    print(json.dumps(output, ensure_ascii=False, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
