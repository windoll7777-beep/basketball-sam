"""Import blind adjudication decisions and finalize a boundary ledger.

The adjudication package must contain exactly the disagreements emitted by a
prior double-review reconciliation.  A clear adjudication label becomes the
final label; ``uncertain`` remains split but is not Gold-eligible.
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

from build_simple_atom_review import normalize_event
from detect_track_atom_boundaries import sha256_file
from reconcile_simple_atom_review import LABELS, index_unique, validate_inputs


def verify_prior_result(path: Path) -> tuple[dict, list[dict]]:
    manifest_path = path / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    outputs = manifest.get("outputs")
    if not isinstance(outputs, dict):
        raise ValueError("prior result manifest lacks output hashes")
    for name in (
        "submitted_decisions.jsonl",
        "reconciliation.json",
        "conservative_boundary_ledger.json",
        "disagreement_ledger.json",
    ):
        expected_hash = outputs.get(name)
        file_path = path / name
        if not isinstance(expected_hash, str) or sha256_file(file_path) != expected_hash:
            raise ValueError(f"prior result checksum mismatch: {name}")
    report = json.loads((path / "reconciliation.json").read_text(encoding="utf-8"))
    events = json.loads(
        (path / "conservative_boundary_ledger.json").read_text(encoding="utf-8")
    ).get("events")
    if not isinstance(events, list):
        raise ValueError("prior conservative ledger events must be an array")
    if report.get("summary", {}).get("review_cases") != len(events):
        raise ValueError("prior reconciliation and conservative ledger counts differ")
    return manifest, events


def event_key(event: dict, source: Path) -> str:
    return normalize_event(event, source)["event_key"]


def index_prior_events(events: list[dict], source: Path) -> dict[str, dict]:
    indexed = {}
    for event in events:
        key = event_key(event, source)
        if key in indexed:
            raise ValueError(f"duplicate prior boundary event: {key}")
        if event.get("label") not in LABELS:
            raise ValueError(f"prior boundary event has invalid label: {key}")
        indexed[key] = event
    return indexed


def adjudicate(
    prior_events: list[dict],
    adjudication_private: list[dict],
    decisions: list[dict],
    prior_source: Path,
) -> tuple[dict, dict]:
    prior_by_key = index_prior_events(prior_events, prior_source)
    decisions_by_id = index_unique(decisions, "adjudication decision")
    private_by_key = {}
    for row in adjudication_private:
        key = row["event_key"]
        if key in private_by_key:
            raise ValueError(f"duplicate adjudication event: {key}")
        private_by_key[key] = row

    expected = {
        key
        for key, event in prior_by_key.items()
        if event.get("double_review_status") == "disagreement"
    }
    if set(private_by_key) != expected:
        missing = sorted(expected - set(private_by_key))
        extra = sorted(set(private_by_key) - expected)
        raise ValueError(f"adjudication event mismatch: missing={missing}, extra={extra}")

    cases = []
    final_events = []
    for key, prior in prior_by_key.items():
        final_event = dict(prior)
        if key in private_by_key:
            private = private_by_key[key]
            decision = decisions_by_id[private["review_id"]]
            final_label = decision["label"]
            final_event["label"] = final_label
            final_event["adjudication_label"] = final_label
            final_event["adjudication_review_id"] = private["review_id"]
            final_event["adjudication_status"] = (
                "resolved" if final_label != "uncertain" else "remains_uncertain"
            )
            cases.append({
                "event_key": key,
                "event_kind": private["event_kind"],
                "tracklet_key": private["tracklet_key"],
                "left_anchor": private["left_anchor"],
                "right_anchor": private["right_anchor"],
                "first_review_label": prior["first_review_label"],
                "second_review_label": prior["second_review_label"],
                "adjudication_label": final_label,
                "final_label": final_label,
                "atom_boundary_action": (
                    "keep_connected" if final_label == "same_identity" else "split"
                ),
                "gold_eligible": final_label != "uncertain",
            })
        else:
            final_event["adjudication_status"] = "not_required"
        final_event["final_label"] = final_event["label"]
        final_event["gold_eligible"] = final_event["label"] != "uncertain"
        final_events.append(final_event)

    final_counts = Counter(event["label"] for event in final_events)
    summary = {
        "review_cases": len(final_events),
        "adjudicated": len(cases),
        "resolved": sum(row["adjudication_label"] != "uncertain" for row in cases),
        "remains_uncertain": sum(row["adjudication_label"] == "uncertain" for row in cases),
        "gold_eligible": sum(event["label"] != "uncertain" for event in final_events),
        "same_identity": final_counts["same_identity"],
        "different_identity": final_counts["different_identity"],
        "uncertain": final_counts["uncertain"],
        "split": sum(event["label"] != "same_identity" for event in final_events),
        "keep_connected": final_counts["same_identity"],
    }
    report = {
        "schema_version": 1,
        "advisory_only": True,
        "policy": "adjudication_label_is_final; uncertain_remains_split_and_not_gold_eligible",
        "summary": summary,
        "cases": cases,
    }
    final_ledger = {
        "schema_version": 1,
        "advisory_only": True,
        "purpose": "adjudicated track-atom boundary ledger",
        "events": final_events,
    }
    return report, final_ledger


def write_json(path: Path, payload: object) -> None:
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def build_adjudication(
    package: Path,
    decisions_path: Path,
    prior_result: Path,
    output: Path,
) -> dict:
    package_manifest, _, private_rows, decisions = validate_inputs(
        package,
        decisions_path,
        require_first_labels=False,
    )
    prior_manifest, prior_events = verify_prior_result(prior_result)
    if prior_manifest.get("source_binding_sha256") == package_manifest["binding_sha256"]:
        raise ValueError("adjudication package must have a distinct content binding")
    report, final_ledger = adjudicate(
        prior_events,
        private_rows,
        decisions,
        prior_result / "conservative_boundary_ledger.json",
    )

    output.mkdir(parents=True, exist_ok=True)
    submitted_path = output / "submitted_adjudication.jsonl"
    submitted_path.write_bytes(decisions_path.read_bytes())
    report_path = output / "adjudication.json"
    ledger_path = output / "final_boundary_ledger.json"
    write_json(report_path, report)
    write_json(ledger_path, final_ledger)

    input_files = {
        "adjudication_package_manifest": package / "manifest.json",
        "adjudication_review_items": package / "review_items.json",
        "adjudication_private_manifest": package / "private_manifest.jsonl",
        "submitted_adjudication": decisions_path,
        "prior_result_manifest": prior_result / "manifest.json",
        "prior_reconciliation": prior_result / "reconciliation.json",
        "prior_conservative_ledger": prior_result / "conservative_boundary_ledger.json",
    }
    output_files = {
        "submitted_adjudication.jsonl": submitted_path,
        "adjudication.json": report_path,
        "final_boundary_ledger.json": ledger_path,
    }
    manifest = {
        "schema_version": 1,
        "advisory_only": True,
        "purpose": "validated blind adjudication import and final boundary ledger",
        "adjudication_binding_sha256": package_manifest["binding_sha256"],
        "prior_binding_sha256": prior_manifest["source_binding_sha256"],
        "inputs": {
            name: {"path": str(path), "sha256": sha256_file(path)}
            for name, path in input_files.items()
        },
        "summary": report["summary"],
        "outputs": {name: sha256_file(path) for name, path in output_files.items()},
    }
    write_json(output / "manifest.json", manifest)
    return manifest


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--review-package", required=True, type=Path)
    parser.add_argument("--decisions", required=True, type=Path)
    parser.add_argument("--prior-result", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    manifest = build_adjudication(
        args.review_package,
        args.decisions,
        args.prior_result,
        args.output,
    )
    print(json.dumps(manifest["summary"], sort_keys=True), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
