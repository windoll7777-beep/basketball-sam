"""Audit whether generic KPR distances generalize across reviewed games."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from bisect_impure_track_atoms import load_json
from detect_track_atom_boundaries import sha256_file
from evaluate_boundary_endpoint_kpr import distribution, rank_auc


def _validate_base_flags(report: dict, description: str) -> None:
    if (
        report.get("advisory_only") is not True
        or report.get("production_change_allowed") is not False
        or report.get("training_allowed") is not False
    ):
        raise ValueError(f"{description} has unsafe flags")


def _window2_rows(report: dict) -> list[dict]:
    _validate_base_flags(report, "Window 2 report")
    if (
        report.get("anchor_only") is not True
        or report.get("pooling_contamination_excluded") is not True
    ):
        raise ValueError("Window 2 report must use exact anchors only")
    cases = report.get("cases")
    if not isinstance(cases, list):
        raise ValueError("Window 2 report has no cases")
    rows = []
    for case in cases:
        label = case.get("label")
        distance = case.get("anchor_distance")
        eligible = case.get("gold_eligible") is True
        if label == "uncertain":
            if eligible:
                raise ValueError("Window 2 uncertain case is Gold-eligible")
            continue
        if not eligible:
            continue
        if label not in {"same_identity", "different_identity"} or not isinstance(
            distance, (int, float)
        ):
            raise ValueError("Window 2 eligible case has invalid label/distance")
        rows.append(
            {
                "dataset": "window2",
                "case_id": case.get("case_id"),
                "label": label,
                "distance": float(distance),
            }
        )
    summary = report.get("summary", {})
    if len(rows) != summary.get("eligible_cases"):
        raise ValueError("Window 2 eligible case count mismatch")
    return rows


def _cba3_rows(report: dict) -> list[dict]:
    _validate_base_flags(report, "CBA3 report")
    if (
        report.get("provisional_single_review") is not True
        or report.get("gold_eligible") is not False
    ):
        raise ValueError("CBA3 report must remain provisional and non-Gold")
    cases = report.get("cases")
    if not isinstance(cases, list):
        raise ValueError("CBA3 report has no eligible case array")
    rows = []
    for case in cases:
        label = case.get("label")
        distance = case.get("single_anchor_distance")
        if label not in {"same_identity", "different_identity"} or not isinstance(
            distance, (int, float)
        ):
            raise ValueError("CBA3 eligible case has invalid label/distance")
        rows.append(
            {
                "dataset": "cba3",
                "case_id": case.get("case_id"),
                "label": label,
                "distance": float(distance),
            }
        )
    summary = report.get("summary", {})
    if len(rows) != summary.get("eligible_relations"):
        raise ValueError("CBA3 eligible relation count mismatch")
    return rows


def _metric(rows: list[dict]) -> dict:
    different = [
        row["distance"] for row in rows if row["label"] == "different_identity"
    ]
    same = [row["distance"] for row in rows if row["label"] == "same_identity"]
    return {
        "same_distance": distribution(same),
        "different_distance": distribution(different),
        "change_rank_auc": rank_auc(different, same),
        "complete_same_different_separation": bool(
            same and different and min(different) > max(same)
        ),
    }


def _threshold_transfer(source: list[dict], target: list[dict]) -> dict:
    source_same = [row["distance"] for row in source if row["label"] == "same_identity"]
    source_different = [
        row["distance"] for row in source if row["label"] == "different_identity"
    ]
    if (
        not source_same
        or not source_different
        or min(source_different) <= max(source_same)
    ):
        return {
            "available": False,
            "diagnostic_threshold": None,
            "reason": "source_dataset_has_no_complete_separation",
        }
    threshold = (max(source_same) + min(source_different)) / 2
    target_same = [row for row in target if row["label"] == "same_identity"]
    target_different = [row for row in target if row["label"] == "different_identity"]
    false_positive = sum(row["distance"] >= threshold for row in target_same)
    true_positive = sum(row["distance"] >= threshold for row in target_different)
    false_negative = len(target_different) - true_positive
    precision = (
        true_positive / (true_positive + false_positive)
        if true_positive + false_positive
        else None
    )
    recall = true_positive / len(target_different) if target_different else None
    return {
        "available": True,
        "diagnostic_threshold": round(threshold, 6),
        "target_same": len(target_same),
        "target_different": len(target_different),
        "true_positive": true_positive,
        "false_positive": false_positive,
        "false_negative": false_negative,
        "precision": round(precision, 6) if precision is not None else None,
        "recall": round(recall, 6) if recall is not None else None,
        "production_use_allowed": False,
    }


def compare(window2: dict, cba3: dict) -> dict:
    window2_rows = _window2_rows(window2)
    cba3_rows = _cba3_rows(cba3)
    combined = window2_rows + cba3_rows
    metrics = {
        "window2": _metric(window2_rows),
        "cba3": _metric(cba3_rows),
        "combined": _metric(combined),
    }
    cba3_to_window2 = _threshold_transfer(cba3_rows, window2_rows)
    standalone_rejected = not metrics["combined"][
        "complete_same_different_separation"
    ] or (
        cba3_to_window2.get("available") is True
        and cba3_to_window2.get("recall") != 1.0
    )
    return {
        "schema_version": 1,
        "advisory_only": True,
        "gold_eligible": False,
        "production_change_allowed": False,
        "training_allowed": False,
        "metric_scope": "cross-game exact-anchor diagnostic; mixed Window 2 context pools excluded",
        "summary": {
            "comparison_feature": "exact_single_anchor_endpoint",
            "window2_cases": len(window2_rows),
            "cba3_cases": len(cba3_rows),
            "combined_cases": len(combined),
            "metrics": metrics,
            "cba3_threshold_transferred_to_window2": cba3_to_window2,
            "proposed_production_threshold": None,
            "standalone_generic_kpr_rejected": standalone_rejected,
            "generic_kpr_role": "weak_evidence_only",
            "decision": (
                "freeze generic KPR threshold work; next model must be basketball-specific and temporal"
                if standalone_rejected
                else "collect independent held-out confirmation before any threshold work"
            ),
        },
    }


def build_report(window2_path: Path, cba3_path: Path, output: Path) -> dict:
    report = compare(load_json(window2_path), load_json(cba3_path))
    report["inputs"] = {
        "window2_report": {
            "path": str(window2_path),
            "sha256": sha256_file(window2_path),
        },
        "cba3_report": {"path": str(cba3_path), "sha256": sha256_file(cba3_path)},
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return report


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--window2-report", required=True, type=Path)
    parser.add_argument("--cba3-report", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    report = build_report(args.window2_report, args.cba3_report, args.output)
    print(json.dumps(report["summary"], ensure_ascii=False, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
