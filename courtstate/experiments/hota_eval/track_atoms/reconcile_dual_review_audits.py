"""Reconcile two independently imported review audits (first vs second).

Both audits must bind the same review package content and cover the identical
question set.  Exact agreements on a non-uncertain label are Gold-eligible;
disagreements and any question touched by ``uncertain`` are queued for blind
adjudication and stay ineligible.  This tool only reconciles archived audits:
it never edits them and never opens training or production permission.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from build_temporal_identity_benchmark import write_json, write_jsonl
from detect_track_atom_boundaries import sha256_file

LABELS = {
    "same_identity",
    "different_identity",
    "pure_track",
    "impure_track",
    "uncertain",
}


def _load_audit(audit: Path, role: str) -> tuple[dict, list[dict]]:
    manifest_path = audit / "manifest.json"
    decisions_path = audit / "submitted_decisions.jsonl"
    if not manifest_path.is_file() or not decisions_path.is_file():
        raise FileNotFoundError(f"{role} audit lacks manifest or decisions: {audit}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("advisory_only") is not True:
        raise ValueError(f"{role} audit manifest is not advisory_only")
    binding = manifest.get("source_binding_sha256")
    if not isinstance(binding, str) or not binding:
        raise ValueError(f"{role} audit manifest lacks source_binding_sha256")
    decisions = [
        json.loads(line)
        for line in decisions_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if not decisions:
        raise ValueError(f"{role} audit has no decisions")
    seen = set()
    for row in decisions:
        review_id = row.get("review_id")
        if (
            row.get("schema_version") != 1
            or not isinstance(review_id, str)
            or not review_id
            or review_id in seen
            or not isinstance(row.get("review_order"), int)
            or row.get("label") not in LABELS
            or row.get("source_binding_sha256") != binding
        ):
            raise ValueError(f"{role} audit has invalid decision row: {review_id}")
        seen.add(review_id)
    return manifest, decisions


def reconcile_audits(
    *,
    first_audit: Path,
    second_audit: Path,
    output: Path,
    note: str | None = None,
) -> dict:
    if output.exists():
        raise FileExistsError(f"output already exists: {output}")

    first_manifest, first_rows = _load_audit(first_audit, "first")
    second_manifest, second_rows = _load_audit(second_audit, "second")
    binding = first_manifest["source_binding_sha256"]
    if second_manifest["source_binding_sha256"] != binding:
        raise ValueError("first/second audits bind different review content")

    first_by_id = {row["review_id"]: row for row in first_rows}
    second_by_id = {row["review_id"]: row for row in second_rows}
    if set(first_by_id) != set(second_by_id):
        raise ValueError("first/second audits cover different question sets")
    for review_id, row in first_by_id.items():
        if second_by_id[review_id]["review_order"] != row["review_order"]:
            raise ValueError(f"review order mismatch: {review_id}")

    questions = []
    disagreements = []
    for review_id, first in sorted(
        first_by_id.items(), key=lambda item: item[1]["review_order"]
    ):
        second = second_by_id[review_id]
        agreed = first["label"] == second["label"]
        gold_eligible = agreed and first["label"] != "uncertain"
        row = {
            "agreed": agreed,
            "first_label": first["label"],
            "gold_eligible": gold_eligible,
            "review_id": review_id,
            "review_order": first["review_order"],
            "second_label": second["label"],
        }
        questions.append(row)
        if not gold_eligible:
            disagreements.append(row)

    summary = {
        "agreed": sum(1 for row in questions if row["agreed"]),
        "disagreement_queue": len(disagreements),
        "gold_eligible": sum(1 for row in questions if row["gold_eligible"]),
        "questions": len(questions),
    }
    report = {
        "advisory_only": True,
        "gold_eligible_questions": summary["gold_eligible"],
        "note": note,
        "questions": questions,
        "schema_version": 1,
        "source_binding_sha256": binding,
        "summary": summary,
        "training_allowed": False,
    }

    output.mkdir(parents=True)
    report_path = output / "reconciliation.json"
    queue_path = output / "disagreements.jsonl"
    write_json(report_path, report)
    write_jsonl(queue_path, disagreements)
    manifest = {
        "advisory_only": True,
        "inputs": {
            "first_audit": {
                "decisions_sha256": sha256_file(first_audit / "submitted_decisions.jsonl"),
                "manifest_sha256": sha256_file(first_audit / "manifest.json"),
                "path": str(first_audit),
            },
            "second_audit": {
                "decisions_sha256": sha256_file(
                    second_audit / "submitted_decisions.jsonl"
                ),
                "manifest_sha256": sha256_file(second_audit / "manifest.json"),
                "path": str(second_audit),
            },
        },
        "outputs": {
            "disagreements.jsonl": sha256_file(queue_path),
            "reconciliation.json": sha256_file(report_path),
        },
        "schema_version": 1,
        "summary": summary,
        "training_allowed": False,
    }
    write_json(output / "manifest.json", manifest)
    return report


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--first-audit", required=True, type=Path)
    parser.add_argument("--second-audit", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--note", default=None)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        report = reconcile_audits(
            first_audit=args.first_audit,
            second_audit=args.second_audit,
            output=args.output,
            note=args.note,
        )
    except (
        FileExistsError,
        FileNotFoundError,
        KeyError,
        TypeError,
        ValueError,
        json.JSONDecodeError,
    ) as exc:
        print(str(exc), file=sys.stderr)
        return 2
    print(json.dumps(report["summary"], sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
