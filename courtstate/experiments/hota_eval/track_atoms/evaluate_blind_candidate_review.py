"""Import one completed blind candidate review and audit detector precision.

This is deliberately not a Gold-ledger builder.  A single candidate-only
review can measure provisional candidate precision, but it cannot measure
recall and does not satisfy the project's double-review Gold gate.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from detect_track_atom_boundaries import sha256_file
from evaluate_atom_boundary_detectors import event_key, index_unique
from reconcile_simple_atom_review import index_unique as index_review_ids
from reconcile_simple_atom_review import validate_inputs


def load_json(path: Path) -> dict:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"JSON root must be an object: {path}")
    return payload


def candidate_events(gap_payload: dict, continuous_payload: dict) -> dict[str, dict]:
    gap_events = gap_payload.get("events")
    continuous_candidates = continuous_payload.get("candidates")
    if not isinstance(gap_events, list) or not isinstance(continuous_candidates, list):
        raise ValueError(
            "prediction reports require gap events and continuous candidates arrays"
        )
    gap_candidates = [
        event for event in gap_events if event.get("boundary_candidate") is True
    ]
    if any(
        event.get("boundary_candidate") is not True for event in continuous_candidates
    ):
        raise ValueError("all continuous candidates must have boundary_candidate=true")
    indexed = index_unique(
        gap_candidates + continuous_candidates, "prediction candidate"
    )
    gap_summary = gap_payload.get("summary")
    continuous_summary = continuous_payload.get("summary")
    if not isinstance(gap_summary, dict) or not isinstance(continuous_summary, dict):
        raise ValueError("prediction reports require summary objects")
    if gap_summary.get("boundary_candidates") != len(gap_candidates):
        raise ValueError("gap summary candidate count mismatch")
    if continuous_summary.get("boundary_candidates_after_suppression") != len(
        continuous_candidates
    ):
        raise ValueError("continuous summary candidate count mismatch")
    return indexed


def summarize(rows: list[dict]) -> dict:
    tp = sum(row["outcome"] == "tp" for row in rows)
    fp = sum(row["outcome"] == "fp" for row in rows)
    excluded = sum(row["outcome"] == "excluded_uncertain" for row in rows)
    denominator = tp + fp
    return {
        "reviewed_candidates": len(rows),
        "eligible_candidates": denominator,
        "tp": tp,
        "fp": fp,
        "excluded_uncertain": excluded,
        "candidate_precision": round(tp / denominator, 6) if denominator else None,
        "recall": None,
        "metric_scope": (
            "single-review candidate-only precision audit; non-candidates are unreviewed, "
            "so recall is undefined"
        ),
        "status": (
            "provisional_single_review_no_confirmed_tp"
            if tp == 0
            else "provisional_single_review_candidate_precision_measured"
        ),
    }


def evaluate(
    package_manifest: dict,
    private_rows: list[dict],
    decisions: list[dict],
    gap_payload: dict,
    continuous_payload: dict,
) -> dict:
    if package_manifest.get("candidate_only") is not True:
        raise ValueError("review package must be built with candidate_only=true")
    predictions = candidate_events(gap_payload, continuous_payload)
    decisions_by_id = index_review_ids(decisions, "decision")
    reviewed_keys = {event_key(private["source_event"]) for private in private_rows}
    if reviewed_keys != set(predictions):
        missing = sorted(set(predictions) - reviewed_keys)
        extra = sorted(reviewed_keys - set(predictions))
        raise ValueError(
            f"candidate review coverage mismatch: missing={missing}, extra={extra}"
        )

    rows = []
    for private in sorted(private_rows, key=lambda row: row["review_order"]):
        decision = decisions_by_id[private["review_id"]]
        label = decision["label"]
        if label == "different_identity":
            outcome = "tp"
        elif label == "same_identity":
            outcome = "fp"
        else:
            outcome = "excluded_uncertain"
        source_event = private["source_event"]
        kind = "continuous" if "split_after_frame" in source_event else "gap"
        row = {
            "review_id": private["review_id"],
            "review_order": private["review_order"],
            "detector": kind,
            "event_key": event_key(source_event),
            "label": label,
            "outcome": outcome,
            "review_seconds": decision["review_seconds"],
            "tracklet_key": str(source_event["tracklet_key"]),
            "score": source_event.get("score"),
        }
        if kind == "continuous":
            row["split_after_frame"] = int(source_event["split_after_frame"])
        else:
            row["left_frame"] = int(source_event["left_frame"])
            row["right_frame"] = int(source_event["right_frame"])
        rows.append(row)

    gap_rows = [row for row in rows if row["detector"] == "gap"]
    continuous_rows = [row for row in rows if row["detector"] == "continuous"]
    return {
        "schema_version": 1,
        "advisory_only": True,
        "provisional_single_review": True,
        "gold_eligible": False,
        "production_change_allowed": False,
        "policy": (
            "uncertain is excluded; one candidate-only review cannot become Gold or measure recall"
        ),
        "overall": summarize(rows),
        "gap": {"summary": summarize(gap_rows), "events": gap_rows},
        "continuous": {
            "summary": summarize(continuous_rows),
            "events": continuous_rows,
        },
    }


def write_json(path: Path, payload: object) -> None:
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def build_audit(
    package: Path,
    decisions_path: Path,
    gap_path: Path,
    continuous_path: Path,
    output: Path,
) -> dict:
    package_manifest, _, private_rows, decisions = validate_inputs(
        package, decisions_path, require_first_labels=False
    )
    expected_ledger_hashes = {
        item.get("sha256")
        for item in package_manifest.get("inputs", {}).get("ledgers", [])
    }
    supplied_hashes = {sha256_file(gap_path), sha256_file(continuous_path)}
    if expected_ledger_hashes != supplied_hashes:
        raise ValueError(
            "supplied predictions do not match review-package ledger bindings"
        )

    report = evaluate(
        package_manifest,
        private_rows,
        decisions,
        load_json(gap_path),
        load_json(continuous_path),
    )
    report["inputs"] = {
        "package_manifest": {
            "path": str(package / "manifest.json"),
            "sha256": sha256_file(package / "manifest.json"),
        },
        "decisions": {
            "path": str(decisions_path),
            "sha256": sha256_file(decisions_path),
        },
        "gap_predictions": {"path": str(gap_path), "sha256": sha256_file(gap_path)},
        "continuous_predictions": {
            "path": str(continuous_path),
            "sha256": sha256_file(continuous_path),
        },
    }
    output.mkdir(parents=True, exist_ok=True)
    submitted_path = output / "submitted_decisions.jsonl"
    submitted_path.write_bytes(decisions_path.read_bytes())
    report_path = output / "candidate_precision_audit.json"
    write_json(report_path, report)
    manifest = {
        "schema_version": 1,
        "advisory_only": True,
        "purpose": "validated provisional single-review candidate precision audit",
        "source_binding_sha256": package_manifest["binding_sha256"],
        "summary": report["overall"],
        "outputs": {
            "submitted_decisions.jsonl": sha256_file(submitted_path),
            "candidate_precision_audit.json": sha256_file(report_path),
        },
    }
    write_json(output / "manifest.json", manifest)
    return manifest


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--review-package", required=True, type=Path)
    parser.add_argument("--decisions", required=True, type=Path)
    parser.add_argument("--gap-predictions", required=True, type=Path)
    parser.add_argument("--continuous-predictions", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    manifest = build_audit(
        args.review_package,
        args.decisions,
        args.gap_predictions,
        args.continuous_predictions,
        args.output,
    )
    print(json.dumps(manifest["summary"], sort_keys=True), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
