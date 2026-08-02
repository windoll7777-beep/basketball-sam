"""Import blind adjudication decisions and finalize dual-review labels.

The adjudication export must bind the adjudication package content, answer
every question exactly once with an allowed label, and precisely cover every
disagreement emitted by the dual-review reconciliations.  A clear adjudication
label becomes the final label; ``uncertain`` stays split and is not
Gold-eligible.  Extra questions (e.g. a pending first-review item answered in
the same session) are re-keyed back to their source review package with
explicit derivation provenance.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from build_temporal_identity_benchmark import write_json, write_jsonl
from detect_track_atom_boundaries import load_jsonl, sha256_file

UNCERTAIN = "uncertain"


def _read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def finalize_adjudication(
    *,
    package: Path,
    decisions_path: Path,
    reconciliation_dirs: list[tuple[str, Path]],
    review_packages: Path,
    output: Path,
) -> dict:
    if output.exists():
        raise FileExistsError(f"output already exists: {output}")

    manifest = _read_json(package / "manifest.json")
    if manifest.get("advisory_only") is not True:
        raise ValueError("adjudication package is not advisory_only")
    binding = manifest.get("binding_sha256")
    if not isinstance(binding, str) or not binding:
        raise ValueError("adjudication package lacks binding_sha256")
    outputs = manifest.get("outputs") or {}
    for name in ("review_items.json", "private_manifest.jsonl", "index.html"):
        if outputs.get(name) != sha256_file(package / name):
            raise ValueError(f"adjudication package output checksum mismatch: {name}")

    items = _read_json(package / "review_items.json")
    if len(items) != manifest.get("review_cases"):
        raise ValueError("adjudication package review case count mismatch")
    labels_by_id = {item["review_id"]: set(item["labels"]) for item in items}

    private_rows = load_jsonl(package / "private_manifest.jsonl")
    private_by_id = {row["review_id"]: row for row in private_rows}
    if set(private_by_id) != set(labels_by_id):
        raise ValueError("adjudication package public/private question mismatch")

    decisions = load_jsonl(decisions_path)
    seen = set()
    for row in decisions:
        review_id = row.get("review_id")
        if (
            row.get("schema_version") != 1
            or review_id not in labels_by_id
            or review_id in seen
            or row.get("label") not in labels_by_id.get(review_id, set())
            or not isinstance(row.get("review_seconds"), int)
            or row["review_seconds"] < 1
            or row.get("source_binding_sha256") != binding
        ):
            raise ValueError(f"invalid adjudication decision: {review_id}")
        seen.add(review_id)
    if seen != set(labels_by_id):
        missing = sorted(set(labels_by_id) - seen)
        raise ValueError(f"adjudication does not answer every question: {missing}")

    expected_sources = set()
    for _family, directory in reconciliation_dirs:
        for row in load_jsonl(directory / "disagreements.jsonl"):
            if row.get("first_label") == row.get("second_label"):
                continue  # 双方一致的 uncertain 是终态,不在裁决覆盖范围
            expected_sources.add(row["review_id"])
    answered_sources = set()
    final_rows = []
    derived_rows = []
    for row in sorted(decisions, key=lambda item: item["review_order"]):
        private = private_by_id[row["review_id"]]
        source_review_id = private["source_review_id"]
        final = row["label"]
        record = {
            "family": private["family"],
            "final_label": final,
            "gold_eligible": final != UNCERTAIN,
            "resolution": "adjudicated" if final != UNCERTAIN else "held_uncertain",
            "review_order": private["review_order"],
            "source_package": private["source_package"],
            "source_review_id": source_review_id,
        }
        if source_review_id in expected_sources:
            answered_sources.add(source_review_id)
        else:
            source_manifest = _read_json(
                review_packages / private["source_package"] / "manifest.json"
            )
            source_binding = source_manifest.get("binding_sha256")
            if not isinstance(source_binding, str) or not source_binding:
                raise ValueError(
                    f"source package lacks binding: {private['source_package']}"
                )
            source_items = _read_json(
                review_packages / private["source_package"] / "review_items.json"
            )
            source_order = {
                item["review_id"]: item["review_order"] for item in source_items
            }.get(source_review_id)
            if source_order is None:
                raise ValueError(
                    f"source package lacks question {source_review_id}"
                )
            record["resolution"] = "first_review_completion"
            record["source_review_order"] = source_order
            derived_rows.append(
                {
                    "derived_from_adjudication": {
                        "binding_sha256": binding,
                        "review_id": row["review_id"],
                    },
                    "label": final,
                    "review_id": source_review_id,
                    "review_order": source_order,
                    "review_seconds": row["review_seconds"],
                    "reviewer": "owner_track_integrity_review",
                    "schema_version": 1,
                    "source_binding_sha256": source_binding,
                }
            )
        final_rows.append(record)
    if answered_sources != expected_sources:
        missing = sorted(expected_sources - answered_sources)
        raise ValueError(f"adjudication misses disagreement questions: {missing}")

    summary = {
        "adjudicated": sum(1 for row in final_rows if row["gold_eligible"]),
        "derived_first_review": len(derived_rows),
        "held_uncertain": sum(1 for row in final_rows if not row["gold_eligible"]),
        "questions": len(final_rows),
    }
    output.mkdir(parents=True)
    submitted_path = output / "submitted_decisions.jsonl"
    submitted_path.write_bytes(decisions_path.read_bytes())
    final_path = output / "final_labels.jsonl"
    write_jsonl(final_path, final_rows)
    derived_path = output / "derived_first_review_decisions.jsonl"
    write_jsonl(derived_path, derived_rows)
    report = {
        "advisory_only": True,
        "binding_sha256": binding,
        "questions": final_rows,
        "schema_version": 1,
        "summary": summary,
        "training_allowed": False,
    }
    report_path = output / "finalization.json"
    write_json(report_path, report)
    out_manifest = {
        "advisory_only": True,
        "inputs": {
            "decisions": {
                "path": str(decisions_path),
                "sha256": sha256_file(decisions_path),
            },
            "package_manifest": {
                "path": str(package / "manifest.json"),
                "sha256": sha256_file(package / "manifest.json"),
            },
            "reconciliations": [
                {
                    "family": family,
                    "path": str(directory),
                    "sha256": sha256_file(directory / "disagreements.jsonl"),
                }
                for family, directory in reconciliation_dirs
            ],
        },
        "outputs": {
            "derived_first_review_decisions.jsonl": sha256_file(derived_path),
            "final_labels.jsonl": sha256_file(final_path),
            "finalization.json": sha256_file(report_path),
            "submitted_decisions.jsonl": sha256_file(submitted_path),
        },
        "schema_version": 1,
        "summary": summary,
        "training_allowed": False,
    }
    write_json(output / "manifest.json", out_manifest)
    return report


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--package", required=True, type=Path)
    parser.add_argument("--decisions", required=True, type=Path)
    parser.add_argument(
        "--reconciliation",
        required=True,
        action="append",
        metavar="FAMILY=DIR",
    )
    parser.add_argument("--review-packages", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        reconciliation_dirs = []
        for spec in args.reconciliation:
            family, separator, path = spec.partition("=")
            if not separator or not family:
                raise ValueError(f"--reconciliation must be FAMILY=DIR: {spec}")
            reconciliation_dirs.append((family, Path(path)))
        report = finalize_adjudication(
            package=args.package,
            decisions_path=args.decisions,
            reconciliation_dirs=reconciliation_dirs,
            review_packages=args.review_packages,
            output=args.output,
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
