"""Re-evaluate reviewed Window 2 boundaries using exact endpoint anchors only.

The earlier endpoint audit pooled nearby raw-track samples.  Once consecutive
different-identity boundaries were adjudicated, some of those pools were known
to cross another identity boundary.  This evaluator deliberately selects one
checksum-bound observation at each exact endpoint and never uses the mixed
context pool as an identity sequence.
"""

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


def _anchor_sample_id(case: dict, side: str, samples: dict[str, dict]) -> str:
    sample_ids = case.get(f"{side}_sample_ids")
    if not isinstance(sample_ids, list) or not sample_ids:
        raise ValueError(f"{side} endpoint has no samples")
    candidates = []
    for sample_id in sample_ids:
        row = samples.get(sample_id)
        if row is None:
            raise ValueError(f"private case references unknown sample: {sample_id}")
        frame_idx = row.get("frame_idx")
        if not isinstance(frame_idx, int):
            raise ValueError(f"sample has no frame_idx: {sample_id}")
        candidates.append((frame_idx, sample_id))

    event_kind = case.get("event_kind")
    if event_kind == "gap":
        anchor = case.get(f"{side}_frame")
        if not isinstance(anchor, int):
            raise ValueError(f"gap case has no {side}_frame")
        matches = [
            sample_id for frame_idx, sample_id in candidates if frame_idx == anchor
        ]
    elif event_kind == "continuous":
        split = case.get("split_after_frame")
        if not isinstance(split, int):
            raise ValueError("continuous case has no split_after_frame")
        valid = [
            (frame_idx, sample_id)
            for frame_idx, sample_id in candidates
            if (frame_idx <= split if side == "left" else frame_idx > split)
        ]
        if not valid:
            raise ValueError(f"continuous case has no {side} anchor candidate")
        target_frame = (
            max(frame for frame, _ in valid)
            if side == "left"
            else min(frame for frame, _ in valid)
        )
        matches = [
            sample_id for frame_idx, sample_id in valid if frame_idx == target_frame
        ]
    else:
        raise ValueError(f"unsupported event_kind: {event_kind}")
    if len(matches) != 1:
        raise ValueError(f"{side} endpoint must resolve to exactly one anchor sample")
    return matches[0]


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
        raise ValueError(
            f"embedding coverage mismatch: missing={missing}, extra={extra}"
        )
    for row in embedding_rows:
        leaked = {
            "label",
            "gold_eligible",
            "detector_outcome",
            "primary_error",
        }.intersection(row)
        if leaked:
            raise ValueError(
                f"embedding output leaks private fields: {row['sample_id']}"
            )

    scored = []
    unavailable = 0
    for case in sorted(cases, key=lambda row: row["case_id"]):
        label = case.get("label")
        eligible = case.get("gold_eligible") is True
        if label not in {"same_identity", "different_identity", "uncertain"}:
            raise ValueError(
                f"private case has unsupported label: {case.get('case_id')}"
            )
        if label == "uncertain" and eligible:
            raise ValueError("uncertain private case cannot be eligible")
        left_id = _anchor_sample_id(case, "left", sample_by_id)
        right_id = _anchor_sample_id(case, "right", sample_by_id)
        left = aggregate_side([left_id], embedding_by_id)
        right = aggregate_side([right_id], embedding_by_id)
        similarity = side_similarity(left, right)
        unavailable += int(similarity is None)
        scored.append(
            {
                "anchor_distance": (
                    round(1.0 - similarity, 6) if similarity is not None else None
                ),
                "anchor_similarity": (
                    round(similarity, 6) if similarity is not None else None
                ),
                "case_id": case["case_id"],
                "event_kind": case["event_kind"],
                "gold_eligible": eligible,
                "label": label,
                "left_anchor_sample_id": left_id,
                "left_prompt_available": (
                    left["prompt_coverage"] == 1.0 if left is not None else False
                ),
                "right_anchor_sample_id": right_id,
                "right_prompt_available": (
                    right["prompt_coverage"] == 1.0 if right is not None else False
                ),
            }
        )

    different = [
        row["anchor_distance"]
        for row in scored
        if row["gold_eligible"]
        and row["label"] == "different_identity"
        and row["anchor_distance"] is not None
    ]
    same = [
        row["anchor_distance"]
        for row in scored
        if row["gold_eligible"]
        and row["label"] == "same_identity"
        and row["anchor_distance"] is not None
    ]
    prompts_available = all(
        row["left_prompt_available"] and row["right_prompt_available"] for row in scored
    )
    return {
        "advisory_only": True,
        "anchor_only": True,
        "cases": scored,
        "metric_scope": "Window 2 exact reviewed anchors; nearby mixed raw-track pools excluded",
        "pooling_contamination_excluded": True,
        "production_change_allowed": False,
        "schema_version": 1,
        "summary": {
            "all_anchor_prompts_available": prompts_available,
            "anchor_feature_unavailable_cases": unavailable,
            "change_rank_auc": rank_auc(different, same),
            "complete_same_different_separation": bool(
                same and different and min(different) > max(same)
            ),
            "different_distance": distribution(different),
            "eligible_cases": sum(row["gold_eligible"] for row in scored),
            "proposed_threshold": None,
            "same_distance": distribution(same),
            "status": "anchor_development_audit_only",
            "uncertain_cases": sum(row["label"] == "uncertain" for row in scored),
        },
        "training_allowed": False,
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
        "embeddings": {
            "path": str(embeddings_path),
            "sha256": sha256_file(embeddings_path),
        },
        "package_manifest": {
            "path": str(manifest_path),
            "sha256": sha256_file(manifest_path),
        },
        "private_cases": {
            "path": str(cases_path),
            "sha256": sha256_file(cases_path),
        },
        "samples": {"path": str(samples_path), "sha256": sha256_file(samples_path)},
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return report


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--samples", required=True, type=Path)
    parser.add_argument("--private-cases", required=True, type=Path)
    parser.add_argument("--embeddings", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        report = build_report(
            args.samples, args.private_cases, args.embeddings, args.output
        )
    except (FileNotFoundError, ValueError, json.JSONDecodeError) as exc:
        print(str(exc), file=sys.stderr)
        return 2
    print(json.dumps(report["summary"], sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
