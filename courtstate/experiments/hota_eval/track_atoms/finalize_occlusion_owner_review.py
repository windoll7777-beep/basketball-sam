"""Finalize checksum-bound Feishu owner answers as development-only review Gold."""

from __future__ import annotations

import argparse
import collections
import json
import sys
from pathlib import Path

from audit_automatic_identity_benchmark_readiness import ReadinessError, _read_json, _read_jsonl, _reject_test10, sha256_file


class OwnerReviewFinalizeError(ReadinessError):
    """Owner review files are incomplete, inconsistent, or unsafe."""


def _write_json(path: Path, value: object) -> None:
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    path.write_text("".join(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in rows), encoding="utf-8")


def finalize(package: Path) -> tuple[list[dict], dict]:
    _reject_test10(package, "occlusion owner review package")
    manifest = _read_json(package / "manifest.json", "owner review manifest")
    if (
        manifest.get("schema_version") != 1
        or manifest.get("review_tier") != "owner_single_review"
        or manifest.get("gold_eligible") is not False
        or manifest.get("production_change_allowed") is not False
        or manifest.get("test10_opened") is not False
    ):
        raise OwnerReviewFinalizeError("owner review manifest safety mismatch")
    outputs = manifest.get("outputs") or {}
    private_path = package / "private_manifest.jsonl"
    if not private_path.is_file() or sha256_file(private_path) != outputs.get("private_manifest.jsonl"):
        raise OwnerReviewFinalizeError("private manifest checksum mismatch")
    private = _read_jsonl(private_path, "owner private manifest")
    private_by_id = {row.get("review_id"): row for row in private}
    if len(private_by_id) != len(private) or None in private_by_id:
        raise OwnerReviewFinalizeError("private manifest review_id mismatch")

    state_path = package / "feishu_owner_answers.json"
    audit_path = package / "feishu_owner_answer_events.jsonl"
    state = _read_json(state_path, "Feishu owner answer state")
    audit = _read_jsonl(audit_path, "Feishu owner answer audit")
    if state.get("binding_sha256") != manifest.get("binding_sha256"):
        raise OwnerReviewFinalizeError("answer state binding mismatch")
    answers = state.get("answers")
    if not isinstance(answers, dict) or set(answers) != set(private_by_id):
        raise OwnerReviewFinalizeError("owner answer coverage is incomplete")
    revision = state.get("revision")
    if revision != len(audit) or sorted(row.get("revision") for row in audit) != list(range(1, revision + 1)):
        raise OwnerReviewFinalizeError("owner answer audit revision chain mismatch")
    operators = {row.get("open_id") for row in audit}
    if len(operators) != 1 or not next(iter(operators), None):
        raise OwnerReviewFinalizeError("owner answers do not have one stable operator")

    allowed = {"same_identity", "different_identity", "uncertain"}
    rows = []
    for review_id in sorted(private_by_id):
        answer = answers[review_id]
        label = answer.get("label")
        if answer.get("review_id") != review_id or answer.get("reviewer") != "owner" or label not in allowed:
            raise OwnerReviewFinalizeError(f"invalid owner answer: {review_id}")
        source = private_by_id[review_id]
        rows.append({
            "development_evaluation_eligible": label in {"same_identity", "different_identity"},
            "event_id": source["event_id"],
            "game": source["game"],
            "label": label,
            "review_id": review_id,
            "review_tier": "owner_single_review",
            "reviewer_role": "owner",
            "role_inference_allowed": False,
            "source_rank": source["rank"],
            "target_tracklet_id": source["target_tracklet_id"],
        })
    labels = collections.Counter(row["label"] for row in rows)
    summary = {
        "answer_events": len(audit),
        "complete": True,
        "development_evaluation_eligible": sum(row["development_evaluation_eligible"] for row in rows),
        "labels": dict(sorted(labels.items())),
        "operator_count": len(operators),
        "review_cases": len(rows),
    }
    return rows, {
        "answers": {"path": str(state_path), "sha256": sha256_file(state_path)},
        "audit": {"path": str(audit_path), "sha256": sha256_file(audit_path)},
        "source_manifest": {"path": str(package / "manifest.json"), "sha256": sha256_file(package / "manifest.json")},
        "summary": summary,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--package", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args(argv)
    try:
        if args.output.exists():
            raise OwnerReviewFinalizeError(f"output already exists: {args.output}")
        rows, result = finalize(args.package.resolve())
        args.output.mkdir(parents=True)
        relations = args.output / "reviewed_relations.jsonl"
        report = args.output / "report.json"
        _write_jsonl(relations, rows)
        _write_json(report, result["summary"])
        _write_json(args.output / "manifest.json", {
            "advisory_only": True,
            "gold_scope": "development_owner_single_review_only",
            "inputs": {key: value for key, value in result.items() if key != "summary"},
            "outputs": {"report.json": sha256_file(report), "reviewed_relations.jsonl": sha256_file(relations)},
            "production_change_allowed": False,
            "review_tier": "owner_single_review",
            "schema_version": 1,
            "summary": result["summary"],
            "test10_opened": False,
            "training_allowed": False,
        })
        print(json.dumps(result["summary"], ensure_ascii=False, sort_keys=True)); return 0
    except (OwnerReviewFinalizeError, ReadinessError, OSError, ValueError, TypeError, KeyError) as error:
        print(f"owner review finalization failed closed: {error}", file=sys.stderr); return 2


if __name__ == "__main__": sys.exit(main())
