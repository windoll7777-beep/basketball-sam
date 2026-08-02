"""Consolidate dual-review reconciliations and adjudication into a Gold ledger.

Every reviewed question ends with exactly one final label.  Agreements from
dual-review reconciliation, adjudicated finals, and held uncertainties are
merged with full provenance; coverage must be exact (no question missing, no
adjudication row without a queued question).  The ledger is the only label
source allowed for downstream Gold component replay.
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


def _check_bound_file(directory: Path, name: str) -> str:
    manifest = _read_json(directory / "manifest.json")
    outputs = manifest.get("outputs") or {}
    actual = sha256_file(directory / name)
    if outputs.get(name) != actual:
        raise ValueError(f"{directory.name} output checksum mismatch: {name}")
    return actual


def consolidate_gold_labels(
    *,
    reconciliation_dirs: list[tuple[str, Path]],
    adjudication_final: Path | None,
    output: Path,
) -> dict:
    if output.exists():
        raise FileExistsError(f"output already exists: {output}")

    final_by_source = {}
    final_shas = {}
    for family, directory in reconciliation_dirs:
        final_shas[family] = {
            "path": str(directory),
            "reconciliation_sha256": _check_bound_file(directory, "reconciliation.json"),
        }
        report = _read_json(directory / "reconciliation.json")
        for question in report["questions"]:
            review_id = question["review_id"]
            if review_id in final_by_source:
                raise ValueError(f"duplicate question across reconciliations: {review_id}")
            agreed_uncertain = (
                question["agreed"] and question["first_label"] == UNCERTAIN
            )
            final_by_source[review_id] = {
                "adjudicated_label": None,
                "family": family,
                "final_label": question["first_label"]
                if (question["gold_eligible"] or agreed_uncertain)
                else None,
                "first_label": question["first_label"],
                "gold_eligible": bool(question["gold_eligible"]),
                "resolution": "agreed"
                if (question["gold_eligible"] or agreed_uncertain)
                else None,
                "review_id": review_id,
                "review_order": question["review_order"],
                "second_label": question["second_label"],
                "source_binding_sha256": report["source_binding_sha256"],
            }

    queued = {
        review_id
        for review_id, row in final_by_source.items()
        if row["resolution"] is None
    }
    upgradable = {
        review_id
        for review_id, row in final_by_source.items()
        if row["resolution"] == "agreed" and not row["gold_eligible"]
    }
    if adjudication_final is None:
        if queued:
            raise ValueError(
                f"queued questions lack adjudication: {sorted(queued)}"
            )
        answered = set()
    else:
        _check_bound_file(adjudication_final, "final_labels.jsonl")
        answered = set()
        for row in load_jsonl(adjudication_final / "final_labels.jsonl"):
            source_review_id = row["source_review_id"]
            if row.get("resolution") == "first_review_completion":
                continue  # 首审补答已由其 reconciliation 覆盖
            if source_review_id not in queued and source_review_id not in upgradable:
                raise ValueError(
                    f"adjudication row has no queued question: {source_review_id}"
                )
            answered.add(source_review_id)
            target = final_by_source[source_review_id]
            target["adjudicated_label"] = row["final_label"]
            if row["gold_eligible"]:
                target["final_label"] = row["final_label"]
                target["gold_eligible"] = True
                target["resolution"] = "adjudicated"
            else:
                target["final_label"] = UNCERTAIN
                target["gold_eligible"] = False
                target["resolution"] = "held_uncertain"
        missing = sorted(queued - answered)
        if missing:
            raise ValueError(f"queued questions lack adjudication: {missing}")

    rows = [
        final_by_source[review_id]
        for review_id in sorted(
            final_by_source,
            key=lambda key: (
                final_by_source[key]["family"],
                final_by_source[key]["review_order"],
            ),
        )
    ]
    for row in rows:
        if row["resolution"] is None or row["final_label"] is None:
            raise ValueError(f"question has no final label: {row['review_id']}")
        if row["gold_eligible"] and row["final_label"] == UNCERTAIN:
            raise ValueError(f"uncertain label marked Gold: {row['review_id']}")

    summary = {
        "adjudicated": sum(1 for row in rows if row["resolution"] == "adjudicated"),
        "agreed": sum(1 for row in rows if row["resolution"] == "agreed"),
        "gold_eligible": sum(1 for row in rows if row["gold_eligible"]),
        "held_uncertain": sum(1 for row in rows if row["resolution"] == "held_uncertain"),
        "questions": len(rows),
    }
    output.mkdir(parents=True)
    labels_path = output / "gold_labels.jsonl"
    write_jsonl(labels_path, rows)
    manifest = {
        "advisory_only": True,
        "inputs": {
            "adjudication_final": (
                {
                    "final_labels_sha256": sha256_file(
                        adjudication_final / "final_labels.jsonl"
                    ),
                    "path": str(adjudication_final),
                }
                if adjudication_final is not None
                else None
            ),
            "reconciliations": final_shas,
        },
        "outputs": {"gold_labels.jsonl": sha256_file(labels_path)},
        "schema_version": 1,
        "summary": summary,
        "training_allowed": False,
    }
    write_json(output / "manifest.json", manifest)
    return manifest


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--reconciliation",
        required=True,
        action="append",
        metavar="FAMILY=DIR",
    )
    parser.add_argument("--adjudication-final", type=Path, default=None)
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
        manifest = consolidate_gold_labels(
            reconciliation_dirs=reconciliation_dirs,
            adjudication_final=args.adjudication_final,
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
