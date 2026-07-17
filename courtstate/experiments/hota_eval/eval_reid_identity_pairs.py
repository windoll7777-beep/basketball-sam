"""Evaluate pair scores against reviewed same/different labels."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


def safe_div(numerator: int, denominator: int) -> float:
    return numerator / denominator if denominator else 0.0


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("pairs", type=Path)
    parser.add_argument("--score", default="appearance_cosine")
    parser.add_argument("--threshold", type=float, default=0.8)
    args = parser.parse_args()
    rows = [json.loads(line) for line in args.pairs.read_text().splitlines() if line.strip()]
    labeled = [row for row in rows if row.get("label") in {"same", "different"} and row.get(args.score) is not None]
    true_positive = false_positive = true_negative = false_negative = 0
    for row in labeled:
        predicted_same = float(row[args.score]) >= args.threshold
        actual_same = row["label"] == "same"
        true_positive += predicted_same and actual_same
        false_positive += predicted_same and not actual_same
        true_negative += not predicted_same and not actual_same
        false_negative += not predicted_same and actual_same
    precision = safe_div(true_positive, true_positive + false_positive)
    recall = safe_div(true_positive, true_positive + false_negative)
    metrics = {
        "labeled": len(labeled),
        "threshold": args.threshold,
        "true_positive": true_positive,
        "false_positive": false_positive,
        "true_negative": true_negative,
        "false_negative": false_negative,
        "precision": precision,
        "recall": recall,
        "f1": safe_div(2 * precision * recall, precision + recall),
    }
    print(json.dumps(metrics, ensure_ascii=False, indent=2, sort_keys=True), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
