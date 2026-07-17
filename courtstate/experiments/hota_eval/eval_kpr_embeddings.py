"""Evaluate KPR part embeddings on fixed positive/negative pair files."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

from eval_part_embeddings import metrics, read_jsonl


def kpr_similarity(left: dict, right: dict) -> float | None:
    left_embeddings = np.asarray(left["embedding"], dtype=np.float32)
    right_embeddings = np.asarray(right["embedding"], dtype=np.float32)
    left_visibility = np.asarray(left["visibility_scores"], dtype=np.float32)
    right_visibility = np.asarray(right["visibility_scores"], dtype=np.float32)
    weights = left_visibility * right_visibility
    if not weights.any():
        return None
    numerator = np.sum(left_embeddings * right_embeddings, axis=1)
    denominator = np.linalg.norm(left_embeddings, axis=1) * np.linalg.norm(right_embeddings, axis=1)
    part_scores = np.divide(numerator, denominator, out=np.zeros_like(numerator), where=denominator > 0)
    return float(np.sum(part_scores * weights) / np.sum(weights))


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--embeddings", required=True, type=Path)
    parser.add_argument("--positive-pairs", required=True, type=Path)
    parser.add_argument("--negative-pairs", required=True, type=Path)
    args = parser.parse_args()
    embeddings = {row["sample_id"]: row for row in read_jsonl(args.embeddings)}
    pairs = [(row, 1) for row in read_jsonl(args.positive_pairs)] + [(row, 0) for row in read_jsonl(args.negative_pairs)]
    scored = []
    for pair, label in pairs:
        if pair["a"] not in embeddings or pair["b"] not in embeddings:
            continue
        score = kpr_similarity(embeddings[pair["a"]], embeddings[pair["b"]])
        if score is not None:
            scored.append((score, label))
    print(json.dumps({"kpr": metrics(scored)}, ensure_ascii=False, indent=2, sort_keys=True), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
