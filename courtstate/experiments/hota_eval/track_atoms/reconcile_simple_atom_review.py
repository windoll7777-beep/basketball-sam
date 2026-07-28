"""Validate and reconcile a completed blind track-boundary review.

The submitted JSONL is preserved byte-for-byte.  Exact first/second-review
agreements may become Gold-eligible; disagreements are conservatively resolved
to ``uncertain`` for atom splitting and remain ineligible until adjudication.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from detect_track_atom_boundaries import sha256_file

LABELS = {"same_identity", "different_identity", "uncertain"}
DECISION_KEYS = {
    "schema_version",
    "review_id",
    "review_order",
    "label",
    "reviewer",
    "review_seconds",
    "source_binding_sha256",
}


def load_jsonl(path: Path) -> list[dict]:
    rows = []
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError as error:
            raise ValueError(f"invalid JSONL at {path}:{line_number}: {error}") from error
        if not isinstance(row, dict):
            raise ValueError(f"JSONL row must be an object at {path}:{line_number}")
        rows.append(row)
    return rows


def index_unique(rows: list[dict], name: str) -> dict[str, dict]:
    indexed: dict[str, dict] = {}
    for row in rows:
        review_id = row.get("review_id")
        if not isinstance(review_id, str) or not review_id:
            raise ValueError(f"{name} row has invalid review_id")
        if review_id in indexed:
            raise ValueError(f"duplicate {name} review_id: {review_id}")
        indexed[review_id] = row
    return indexed


def validate_inputs(
    package: Path,
    decisions_path: Path,
    require_first_labels: bool = True,
) -> tuple[dict, list[dict], list[dict], list[dict]]:
    manifest = json.loads((package / "manifest.json").read_text(encoding="utf-8"))
    review_items = json.loads((package / "review_items.json").read_text(encoding="utf-8"))
    private_rows = load_jsonl(package / "private_manifest.jsonl")
    decisions = load_jsonl(decisions_path)
    if not isinstance(review_items, list):
        raise ValueError("review_items.json must contain an array")

    output_hashes = manifest.get("outputs")
    if not isinstance(output_hashes, dict):
        raise ValueError("package manifest lacks output hashes")
    for name in ("index.html", "review_items.json", "private_manifest.jsonl"):
        expected_hash = output_hashes.get(name)
        path = package / name
        if not isinstance(expected_hash, str) or sha256_file(path) != expected_hash:
            raise ValueError(f"review package output checksum mismatch: {name}")
    if manifest.get("review_cases") != len(review_items):
        raise ValueError("package review_cases does not match public review items")

    public_by_id = index_unique(review_items, "public")
    private_by_id = index_unique(private_rows, "private")
    decision_by_id = index_unique(decisions, "decision")
    expected_ids = set(public_by_id)
    if set(private_by_id) != expected_ids:
        raise ValueError("private manifest review IDs do not match public review items")
    orders = [row.get("review_order") for row in review_items]
    if any(not isinstance(order, int) or isinstance(order, bool) for order in orders):
        raise ValueError("public review_order must be an integer")
    if sorted(orders) != list(range(1, len(review_items) + 1)):
        raise ValueError("public review_order must be unique and contiguous from 1")
    missing = sorted(expected_ids - set(decision_by_id))
    extra = sorted(set(decision_by_id) - expected_ids)
    if missing or extra:
        raise ValueError(f"decision review IDs mismatch: missing={missing}, extra={extra}")

    binding = manifest.get("binding_sha256")
    if not isinstance(binding, str) or len(binding) != 64:
        raise ValueError("package manifest has invalid binding_sha256")
    for decision in decisions:
        review_id = decision["review_id"]
        if set(decision) != DECISION_KEYS:
            raise ValueError(f"decision {review_id} has unexpected schema keys")
        if decision["schema_version"] != 1:
            raise ValueError(f"decision {review_id} has unsupported schema_version")
        if decision["label"] not in LABELS:
            raise ValueError(f"decision {review_id} has invalid label")
        if decision["source_binding_sha256"] != binding:
            raise ValueError(f"decision {review_id} has wrong source binding")
        if decision["review_order"] != public_by_id[review_id]["review_order"]:
            raise ValueError(f"decision {review_id} has wrong review_order")
        if not isinstance(decision["reviewer"], str) or not decision["reviewer"].strip():
            raise ValueError(f"decision {review_id} has invalid reviewer")
        seconds = decision["review_seconds"]
        if not isinstance(seconds, int) or isinstance(seconds, bool) or seconds < 1:
            raise ValueError(f"decision {review_id} has invalid review_seconds")
    for private in private_rows:
        if require_first_labels and private.get("first_review_label") not in LABELS:
            raise ValueError(f"private row {private['review_id']} lacks a canonical first label")
        if private["review_order"] != public_by_id[private["review_id"]]["review_order"]:
            raise ValueError(f"private row {private['review_id']} has wrong review_order")
    return manifest, review_items, private_rows, decisions


def source_event_with_label(private: dict, label: str, status: str, second_label: str) -> dict:
    event = dict(private["source_event"])
    event["label"] = label
    event["double_review_status"] = status
    event["first_review_label"] = private["first_review_label"]
    event["second_review_label"] = second_label
    event["review_id"] = private["review_id"]
    return event


def source_event_for_adjudication(private: dict) -> dict:
    event = dict(private["source_event"])
    for key in (
        "label",
        "evidence",
        "notes",
        "first_review_label",
        "second_review_label",
        "double_review_status",
        "review_id",
    ):
        event.pop(key, None)
    return event


def reconcile(private_rows: list[dict], decisions: list[dict]) -> tuple[dict, dict, dict]:
    decisions_by_id = index_unique(decisions, "decision")
    cases = []
    conservative_events = []
    disagreement_events = []
    for private in sorted(private_rows, key=lambda row: row["review_order"]):
        decision = decisions_by_id[private["review_id"]]
        first_label = private["first_review_label"]
        second_label = decision["label"]
        agreed = first_label == second_label
        status = "agreed" if agreed else "disagreement"
        resolved_label = first_label if agreed else "uncertain"
        gold_eligible = agreed and resolved_label != "uncertain"
        cases.append({
            "review_id": private["review_id"],
            "review_order": private["review_order"],
            "event_kind": private["event_kind"],
            "tracklet_key": private["tracklet_key"],
            "left_anchor": private["left_anchor"],
            "right_anchor": private["right_anchor"],
            "first_review_label": first_label,
            "second_review_label": second_label,
            "status": status,
            "resolved_label": resolved_label,
            "atom_boundary_action": "keep_connected" if resolved_label == "same_identity" else "split",
            "gold_eligible": gold_eligible,
        })
        conservative_events.append(
            source_event_with_label(private, resolved_label, status, second_label)
        )
        if not agreed:
            disagreement_events.append(source_event_for_adjudication(private))

    summary = {
        "review_cases": len(cases),
        "agreements": sum(row["status"] == "agreed" for row in cases),
        "disagreements": sum(row["status"] == "disagreement" for row in cases),
        "gold_eligible": sum(row["gold_eligible"] for row in cases),
        "split": sum(row["atom_boundary_action"] == "split" for row in cases),
        "keep_connected": sum(row["atom_boundary_action"] == "keep_connected" for row in cases),
    }
    report = {
        "schema_version": 1,
        "advisory_only": True,
        "disagreement_policy": "resolve_to_uncertain_and_split_until_adjudicated",
        "summary": summary,
        "cases": cases,
    }
    conservative_ledger = {
        "schema_version": 1,
        "advisory_only": True,
        "purpose": "double-review conservative atom-boundary ledger",
        "events": conservative_events,
    }
    disagreement_ledger = {
        "schema_version": 1,
        "advisory_only": True,
        "purpose": "blind adjudication queue for double-review disagreements",
        "events": disagreement_events,
    }
    return report, conservative_ledger, disagreement_ledger


def write_json(path: Path, payload: object) -> None:
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def build_reconciliation(package: Path, decisions_path: Path, output: Path) -> dict:
    package_manifest, _, private_rows, decisions = validate_inputs(package, decisions_path)
    report, conservative_ledger, disagreement_ledger = reconcile(private_rows, decisions)
    output.mkdir(parents=True, exist_ok=True)

    submitted_path = output / "submitted_decisions.jsonl"
    submitted_path.write_bytes(decisions_path.read_bytes())
    report_path = output / "reconciliation.json"
    conservative_path = output / "conservative_boundary_ledger.json"
    disagreement_path = output / "disagreement_ledger.json"
    write_json(report_path, report)
    write_json(conservative_path, conservative_ledger)
    write_json(disagreement_path, disagreement_ledger)

    input_files = {
        "package_manifest": package / "manifest.json",
        "review_items": package / "review_items.json",
        "private_manifest": package / "private_manifest.jsonl",
        "submitted_decisions": decisions_path,
    }
    output_files = {
        "submitted_decisions.jsonl": submitted_path,
        "reconciliation.json": report_path,
        "conservative_boundary_ledger.json": conservative_path,
        "disagreement_ledger.json": disagreement_path,
    }
    manifest = {
        "schema_version": 1,
        "advisory_only": True,
        "purpose": "validated blind-review import and double-review reconciliation",
        "source_binding_sha256": package_manifest["binding_sha256"],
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
    parser.add_argument("--output", required=True, type=Path)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    manifest = build_reconciliation(args.review_package, args.decisions, args.output)
    print(json.dumps(manifest["summary"], sort_keys=True), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
