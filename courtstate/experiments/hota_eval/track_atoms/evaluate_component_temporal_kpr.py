"""Compare single-anchor and temporal-pooled KPR on reviewed components."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from detect_track_atom_boundaries import sha256_file
from evaluate_boundary_endpoint_kpr import (
    aggregate_side,
    distribution,
    index_unique,
    rank_auc,
    read_jsonl,
    side_similarity,
)

FORBIDDEN_PUBLIC_KEYS = {
    "label",
    "gold_eligible",
    "provisional_metric_eligible",
    "exclusion_reason",
    "identity_component_id",
    "left_component_id",
    "right_component_id",
}


def _distance(
    left_ids: list[str], right_ids: list[str], embeddings: dict[str, dict]
) -> tuple[float | None, float | None, float | None]:
    left = aggregate_side(left_ids, embeddings)
    right = aggregate_side(right_ids, embeddings)
    similarity = side_similarity(left, right)
    return (
        round(1.0 - similarity, 6) if similarity is not None else None,
        round(left["prompt_coverage"], 6) if left is not None else None,
        round(right["prompt_coverage"], 6) if right is not None else None,
    )


def _metric_summary(scored: list[dict], field: str) -> dict:
    different = [
        row[field]
        for row in scored
        if row["label"] == "different_identity" and row[field] is not None
    ]
    same = [
        row[field]
        for row in scored
        if row["label"] == "same_identity" and row[field] is not None
    ]
    complete = bool(different and same and min(different) > max(same))
    return {
        "different_distance": distribution(different),
        "same_distance": distribution(same),
        "change_rank_auc": rank_auc(different, same),
        "complete_same_different_separation": complete,
        "threshold": None,
    }


def _source_package_competition(samples_path: Path) -> tuple[str, Path]:
    """校验输入 package manifest 显式 competition=CBA;缺失或非 CBA 失败关闭。"""

    manifest_path = samples_path.parent / "manifest.json"
    if not manifest_path.is_file():
        raise ValueError(f"source package manifest is missing: {manifest_path}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    competition = manifest.get("competition")
    if competition != "CBA":
        raise ValueError("source package manifest lacks explicit competition=CBA")
    return competition, manifest_path


def evaluate(
    samples: list[dict], cases: list[dict], embedding_rows: list[dict]
) -> dict:
    sample_by_id = index_unique(samples, "sample_id", "sample")
    embedding_by_id = index_unique(embedding_rows, "sample_id", "embedding")
    if set(sample_by_id) != set(embedding_by_id):
        missing = sorted(set(sample_by_id) - set(embedding_by_id))
        extra = sorted(set(embedding_by_id) - set(sample_by_id))
        raise ValueError(f"embedding coverage mismatch: missing={missing}, extra={extra}")
    for sample in samples:
        leaked = FORBIDDEN_PUBLIC_KEYS & set(sample)
        if leaked:
            raise ValueError(f"public sample leaks private fields: {sample['sample_id']}")
    for row in embedding_rows:
        leaked = FORBIDDEN_PUBLIC_KEYS & set(row)
        if leaked:
            raise ValueError(f"embedding output leaks private fields: {row['sample_id']}")

    scored = []
    excluded = []
    unavailable = 0
    prompt_values = []
    for case in sorted(cases, key=lambda row: row["case_id"]):
        eligible = case.get("provisional_metric_eligible") is True
        label = case.get("label")
        if label not in {"same_identity", "different_identity", "uncertain"}:
            raise ValueError(f"private case has invalid label: {case.get('case_id')}")
        if case.get("gold_eligible") is not False:
            raise ValueError(f"component case cannot be Gold-eligible: {case.get('case_id')}")
        if not eligible:
            if not isinstance(case.get("exclusion_reason"), str):
                raise ValueError(f"excluded case lacks reason: {case.get('case_id')}")
            excluded.append(
                {
                    "case_id": case["case_id"],
                    "review_id": case["review_id"],
                    "label": label,
                    "exclusion_reason": case["exclusion_reason"],
                }
            )
            continue
        if label == "uncertain":
            raise ValueError(f"uncertain case cannot be metric-eligible: {case['case_id']}")
        required = {
            "left_sample_ids",
            "right_sample_ids",
            "left_anchor_sample_id",
            "right_anchor_sample_id",
        }
        if not required <= set(case):
            raise ValueError(f"eligible case lacks sample binding: {case['case_id']}")
        anchor_distance, anchor_left_prompt, anchor_right_prompt = _distance(
            [case["left_anchor_sample_id"]],
            [case["right_anchor_sample_id"]],
            embedding_by_id,
        )
        temporal_distance, temporal_left_prompt, temporal_right_prompt = _distance(
            case["left_sample_ids"], case["right_sample_ids"], embedding_by_id
        )
        if anchor_distance is None or temporal_distance is None:
            unavailable += 1
        prompt_values.extend(
            value
            for value in (
                anchor_left_prompt,
                anchor_right_prompt,
                temporal_left_prompt,
                temporal_right_prompt,
            )
            if value is not None
        )
        scored.append(
            {
                "case_id": case["case_id"],
                "review_id": case["review_id"],
                "source": case["source"],
                "label": label,
                "single_anchor_distance": anchor_distance,
                "temporal_pool_distance": temporal_distance,
                "left_samples": len(case["left_sample_ids"]),
                "right_samples": len(case["right_sample_ids"]),
                "single_anchor_prompt_coverage": [
                    anchor_left_prompt,
                    anchor_right_prompt,
                ],
                "temporal_prompt_coverage": [
                    temporal_left_prompt,
                    temporal_right_prompt,
                ],
            }
        )

    anchor = _metric_summary(scored, "single_anchor_distance")
    temporal = _metric_summary(scored, "temporal_pool_distance")
    all_prompts = bool(prompt_values) and all(value == 1.0 for value in prompt_values)
    temporal_auc = temporal["change_rank_auc"]
    anchor_auc = anchor["change_rank_auc"]
    auc_delta = (
        round(temporal_auc - anchor_auc, 6)
        if temporal_auc is not None and anchor_auc is not None
        else None
    )
    complete = (
        temporal["complete_same_different_separation"]
        and unavailable == 0
        and all_prompts
    )
    status = (
        "development_complete_separation_requires_independent_confirmation"
        if complete
        else "generic_kpr_crossgame_signal_insufficient"
    )
    decision = (
        "collect independent double-review confirmation before any threshold work"
        if complete
        else "stop generic KPR thresholding and pivot to a basketball-specific temporal identity encoder"
    )
    return {
        "schema_version": 1,
        "advisory_only": True,
        "provisional_single_review": True,
        "gold_eligible": False,
        "production_change_allowed": False,
        "training_allowed": False,
        "metric_scope": "CBA3 cross-game development audit; uncertain and unknown-component edges excluded",
        "summary": {
            "reviewed_relations": len(cases),
            "eligible_relations": len(scored),
            "excluded_relations": len(excluded),
            "same_relations": sum(row["label"] == "same_identity" for row in scored),
            "different_relations": sum(
                row["label"] == "different_identity" for row in scored
            ),
            "feature_unavailable_relations": unavailable,
            "all_prompts_available": all_prompts,
            "single_anchor": anchor,
            "quality_weighted_temporal_pool": temporal,
            "temporal_minus_anchor_auc": auc_delta,
            "proposed_threshold": None,
            "status": status,
            "decision": decision,
        },
        "cases": scored,
        "excluded_cases": excluded,
    }


def build_report(
    samples_path: Path, cases_path: Path, embeddings_path: Path, output: Path
) -> dict:
    competition, manifest_path = _source_package_competition(samples_path)
    report = evaluate(
        read_jsonl(samples_path),
        read_jsonl(cases_path),
        read_jsonl(embeddings_path),
    )
    report["competition"] = competition
    report["inputs"] = {
        "samples": {"path": str(samples_path), "sha256": sha256_file(samples_path)},
        "private_cases": {
            "path": str(cases_path),
            "sha256": sha256_file(cases_path),
        },
        "embeddings": {
            "path": str(embeddings_path),
            "sha256": sha256_file(embeddings_path),
        },
        "package_manifest": {
            "path": str(manifest_path),
            "sha256": sha256_file(manifest_path),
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
    print(json.dumps(report["summary"], ensure_ascii=False, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
