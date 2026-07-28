"""Evaluate frozen endpoint KPR features against the private final ledger.

Window 2 is a development audit.  If and only if confirmed same/different
cases are completely rank-separated, this report may propose one frozen
distance threshold for a future Window 4 held-out run.  It never changes
production identities.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

from detect_track_atom_boundaries import sha256_file


def read_jsonl(path: Path) -> list[dict]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def index_unique(rows: list[dict], key_name: str, source_name: str) -> dict[str, dict]:
    indexed = {}
    for row in rows:
        key = row.get(key_name)
        if not isinstance(key, str) or not key:
            raise ValueError(f"{source_name} row lacks {key_name}")
        if key in indexed:
            raise ValueError(f"duplicate {source_name} row: {key}")
        indexed[key] = row
    return indexed


def normalized_parts(embedding: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(embedding, axis=1, keepdims=True)
    return np.divide(embedding, norms, out=np.zeros_like(embedding), where=norms > 0)


def aggregate_side(sample_ids: list[str], embeddings: dict[str, dict]) -> dict | None:
    if not sample_ids:
        raise ValueError("endpoint side has no samples")
    rows = []
    for sample_id in sample_ids:
        row = embeddings.get(sample_id)
        if row is None:
            raise ValueError(f"endpoint embedding missing: {sample_id}")
        embedding = np.asarray(row["embedding"], dtype=np.float32)
        visibility = np.asarray(row["visibility_scores"], dtype=np.float32)
        if (
            embedding.ndim != 2
            or visibility.ndim != 1
            or embedding.shape[0] != visibility.shape[0]
        ):
            raise ValueError(f"invalid KPR embedding shape: {sample_id}")
        quality = float(row.get("quality_score", 0.0))
        if quality < 0:
            raise ValueError(f"negative endpoint quality: {sample_id}")
        rows.append((row, embedding, visibility, quality))
    weights = np.asarray([row[3] for row in rows], dtype=np.float32)
    if not np.any(weights > 0):
        return None
    weights /= weights.sum()
    embedding = np.sum(
        np.stack([row[1] for row in rows]) * weights[:, None, None], axis=0
    )
    visibility = np.sum(np.stack([row[2] for row in rows]) * weights[:, None], axis=0)
    return {
        "embedding": normalized_parts(embedding),
        "visibility": visibility,
        "quality_sum": float(sum(row[3] for row in rows)),
        "prompt_coverage": sum(
            bool(row[0].get("target_prompt_available")) for row in rows
        )
        / len(rows),
    }


def side_similarity(left: dict | None, right: dict | None) -> float | None:
    if left is None or right is None:
        return None
    if left["embedding"].shape != right["embedding"].shape:
        raise ValueError("left/right endpoint embedding shapes differ")
    weights = np.asarray(left["visibility"]) * np.asarray(right["visibility"])
    if not np.any(weights > 0):
        return None
    part_scores = np.sum(left["embedding"] * right["embedding"], axis=1)
    return float(np.sum(part_scores * weights) / np.sum(weights))


def rank_auc(positives: list[float], negatives: list[float]) -> float | None:
    if not positives or not negatives:
        return None
    wins = 0.0
    for positive in positives:
        for negative in negatives:
            if positive > negative:
                wins += 1.0
            elif positive == negative:
                wins += 0.5
    return round(wins / (len(positives) * len(negatives)), 6)


def distribution(values: list[float]) -> dict:
    if not values:
        return {"count": 0, "min": None, "median": None, "max": None, "mean": None}
    array = np.asarray(values, dtype=np.float64)
    return {
        "count": len(values),
        "min": round(float(array.min()), 6),
        "median": round(float(np.median(array)), 6),
        "max": round(float(array.max()), 6),
        "mean": round(float(array.mean()), 6),
    }


def evaluate(
    samples: list[dict], cases: list[dict], embedding_rows: list[dict]
) -> dict:
    sample_by_id = index_unique(samples, "sample_id", "sample")
    embedding_by_id = index_unique(embedding_rows, "sample_id", "embedding")
    if set(sample_by_id) != set(embedding_by_id):
        missing = sorted(set(sample_by_id) - set(embedding_by_id))
        extra = sorted(set(embedding_by_id) - set(sample_by_id))
        raise ValueError(
            f"embedding coverage mismatch: missing={missing}, extra={extra}"
        )
    for row in embedding_rows:
        leaked = {
            "label",
            "gold_eligible",
            "detector_outcome",
            "detector_score",
            "primary_error",
        } & set(row)
        if leaked:
            raise ValueError(
                f"embedding output leaks private fields: {row['sample_id']}"
            )

    scored_cases = []
    unavailable = 0
    for case in sorted(cases, key=lambda row: row["case_id"]):
        label = case.get("label")
        eligible = case.get("gold_eligible") is True
        if label not in {"same_identity", "different_identity", "uncertain"}:
            raise ValueError(
                f"private case has unsupported label: {case.get('case_id')}"
            )
        if label == "uncertain" and eligible:
            raise ValueError(
                f"uncertain private case cannot be eligible: {case['case_id']}"
            )
        left = aggregate_side(case["left_sample_ids"], embedding_by_id)
        right = aggregate_side(case["right_sample_ids"], embedding_by_id)
        similarity = side_similarity(left, right)
        if similarity is None:
            unavailable += 1
        scored_cases.append(
            {
                "case_id": case["case_id"],
                "event_key": case["event_key"],
                "event_kind": case["event_kind"],
                "label": label,
                "gold_eligible": eligible,
                "detector_outcome": case["detector_outcome"],
                "primary_error": bool(case["primary_error"]),
                "kpr_similarity": round(similarity, 6)
                if similarity is not None
                else None,
                "identity_change_distance": round(1.0 - similarity, 6)
                if similarity is not None
                else None,
                "left_prompt_coverage": round(left["prompt_coverage"], 6)
                if left
                else None,
                "right_prompt_coverage": round(right["prompt_coverage"], 6)
                if right
                else None,
            }
        )

    different = [
        row["identity_change_distance"]
        for row in scored_cases
        if row["gold_eligible"]
        and row["label"] == "different_identity"
        and row["identity_change_distance"] is not None
    ]
    same = [
        row["identity_change_distance"]
        for row in scored_cases
        if row["gold_eligible"]
        and row["label"] == "same_identity"
        and row["identity_change_distance"] is not None
    ]
    complete_separation = bool(different and same and min(different) > max(same))
    prompt_values = [
        value
        for row in scored_cases
        for value in (row["left_prompt_coverage"], row["right_prompt_coverage"])
        if value is not None
    ]
    all_prompts_available = bool(prompt_values) and all(
        value == 1.0 for value in prompt_values
    )
    threshold_ready = complete_separation and unavailable == 0 and all_prompts_available
    threshold = round((min(different) + max(same)) / 2, 6) if threshold_ready else None
    summary = {
        "cases": len(scored_cases),
        "eligible_cases": sum(row["gold_eligible"] for row in scored_cases),
        "uncertain_cases": sum(row["label"] == "uncertain" for row in scored_cases),
        "feature_unavailable_cases": unavailable,
        "different_distance": distribution(different),
        "same_distance": distribution(same),
        "change_rank_auc": rank_auc(different, same),
        "complete_same_different_separation": complete_separation,
        "proposed_window_4_threshold": threshold,
        "mean_prompt_coverage": round(float(np.mean(prompt_values)), 6)
        if prompt_values
        else None,
        "all_endpoint_prompts_available": all_prompts_available,
        "status": (
            "eligible_to_freeze_for_window_4"
            if threshold_ready
            else "development_signal_insufficient"
        ),
    }
    return {
        "schema_version": 1,
        "advisory_only": True,
        "production_change_allowed": False,
        "training_allowed": False,
        "metric_scope": "Window 2 development audit; uncertain excluded; any threshold is for frozen Window 4 held-out only",
        "summary": summary,
        "cases": scored_cases,
    }


def build_report(
    samples_path: Path, cases_path: Path, embeddings_path: Path, output: Path
) -> dict:
    report = evaluate(
        read_jsonl(samples_path),
        read_jsonl(cases_path),
        read_jsonl(embeddings_path),
    )
    report["inputs"] = {
        "samples": {"path": str(samples_path), "sha256": sha256_file(samples_path)},
        "private_cases": {"path": str(cases_path), "sha256": sha256_file(cases_path)},
        "embeddings": {
            "path": str(embeddings_path),
            "sha256": sha256_file(embeddings_path),
        },
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return report


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--samples", required=True, type=Path)
    parser.add_argument("--private-cases", required=True, type=Path)
    parser.add_argument("--embeddings", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    report = build_report(
        args.samples, args.private_cases, args.embeddings, args.output
    )
    print(json.dumps(report["summary"], ensure_ascii=False, sort_keys=True), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
