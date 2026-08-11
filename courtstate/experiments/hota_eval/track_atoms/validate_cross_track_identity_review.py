"""Validate and preserve one completed cross-track identity blind review.

One complete review closes the candidate-labeling pass, but it is deliberately
not promoted to Gold.  The exact submitted bytes are preserved, all package
outputs are checksum-verified, and label counts are reported by game, queue
priority, and soft team relation.  A distinct blind second reviewer plus
adjudication is still required.
"""

from __future__ import annotations

import argparse
import collections
import json
import sys
from pathlib import Path

from detect_track_atom_boundaries import sha256_file
from reconcile_simple_atom_review import validate_inputs


def _write_json(path: Path, value: object) -> None:
    path.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def _verify_all_outputs(package: Path, manifest: dict) -> None:
    outputs = manifest.get("outputs")
    if not isinstance(outputs, dict) or not outputs:
        raise ValueError("review package has no output bindings")
    for name, expected in outputs.items():
        path = package / name
        if not isinstance(expected, str) or not path.is_file():
            raise ValueError(f"review package output is missing: {name}")
        if sha256_file(path) != expected:
            raise ValueError(f"review package output checksum mismatch: {name}")


def _summary(rows: list[dict], private_by_id: dict[str, dict]) -> dict:
    labels = collections.Counter()
    games: dict[str, collections.Counter] = collections.defaultdict(collections.Counter)
    priority: dict[str, collections.Counter] = collections.defaultdict(
        collections.Counter
    )
    team_relation: dict[str, collections.Counter] = collections.defaultdict(
        collections.Counter
    )
    seconds = []
    for decision in rows:
        private = private_by_id[decision["review_id"]]
        label = decision["label"]
        labels[label] += 1
        games[str(private["game"])][label] += 1
        priority[str(private["priority_tier"])][label] += 1
        team_relation[str(private["team_relation"])][label] += 1
        seconds.append(int(decision["review_seconds"]))

    def nested(value: dict[str, collections.Counter]) -> dict[str, dict[str, int]]:
        return {
            key: dict(sorted(counter.items())) for key, counter in sorted(value.items())
        }

    ordered = sorted(seconds)
    return {
        "candidate_pairs": len(rows),
        "coverage": 1.0,
        "games": nested(games),
        "labels": dict(sorted(labels.items())),
        "priority_tiers": nested(priority),
        "review_seconds": {
            "maximum": max(seconds),
            "median": ordered[len(ordered) // 2],
            "minimum": min(seconds),
            "total": sum(seconds),
        },
        "team_relation": nested(team_relation),
    }


def validate_submission(
    *, package: Path, decisions_path: Path, output: Path
) -> dict:
    if output.exists():
        raise FileExistsError(f"output already exists: {output}")
    manifest, _, private_rows, decisions = validate_inputs(
        package, decisions_path, require_first_labels=False
    )
    _verify_all_outputs(package, manifest)
    if manifest.get("purpose") != "blind real cross-raw identity continuation review":
        raise ValueError("unexpected review-package purpose")
    if manifest.get("test10_opened") is not False:
        raise ValueError("review package does not preserve sealed test10")
    if manifest.get("gold_eligible") is not False:
        raise ValueError("single-review source package must not be Gold-eligible")
    expected_reviewer = manifest.get("reviewer")
    reviewers = {row["reviewer"] for row in decisions}
    if reviewers != {expected_reviewer}:
        raise ValueError(
            f"submitted reviewer does not match package: {sorted(reviewers)}"
        )
    private_by_id = {row["review_id"]: row for row in private_rows}
    summary = _summary(decisions, private_by_id)
    if summary["candidate_pairs"] != manifest.get("review_cases"):
        raise ValueError("review coverage does not match frozen candidate universe")

    output.mkdir(parents=True)
    submitted_path = output / "submitted_decisions.jsonl"
    submitted_path.write_bytes(decisions_path.read_bytes())
    report = {
        "advisory_only": True,
        "gold_eligible": False,
        "independent_second_review_required": True,
        "production_change_allowed": False,
        "schema_version": 1,
        "status": "single_review_complete_requires_independent_second_review",
        "summary": summary,
        "test10_opened": False,
        "training_allowed": False,
    }
    report_path = output / "single_review_audit.json"
    _write_json(report_path, report)
    output_manifest = {
        "advisory_only": True,
        "gold_eligible": False,
        "inputs": {
            "decisions": {
                "path": str(decisions_path),
                "sha256": sha256_file(decisions_path),
            },
            "review_package_manifest": {
                "path": str(package / "manifest.json"),
                "sha256": sha256_file(package / "manifest.json"),
            },
        },
        "outputs": {
            "single_review_audit.json": sha256_file(report_path),
            "submitted_decisions.jsonl": sha256_file(submitted_path),
        },
        "schema_version": 1,
        "source_binding_sha256": manifest["binding_sha256"],
        "status": report["status"],
        "summary": summary,
        "test10_opened": False,
    }
    _write_json(output / "manifest.json", output_manifest)
    return output_manifest


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--review-package", required=True, type=Path)
    parser.add_argument("--decisions", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        manifest = validate_submission(
            package=args.review_package,
            decisions_path=args.decisions,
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
    print(json.dumps(manifest["summary"], sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
