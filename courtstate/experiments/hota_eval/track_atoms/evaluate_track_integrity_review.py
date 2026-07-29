"""Validate one whole-track integrity census export and summarize its labels.

The result remains provisional and cannot become boundary Gold.  Impure tracks
must be localized and independently reviewed before detector recall is scored.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from build_track_integrity_review import evidence_tree_sha256
from detect_track_atom_boundaries import sha256_file

LABELS = {"pure_track", "impure_track", "uncertain"}


def read_json(path: Path) -> dict:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"JSON root must be an object: {path}")
    return payload


def read_jsonl(path: Path) -> list[dict]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def index_unique(rows: list[dict], field: str, description: str) -> dict[str, dict]:
    indexed: dict[str, dict] = {}
    for row in rows:
        value = str(row.get(field, ""))
        if not value:
            raise ValueError(f"{description} is missing {field}")
        if value in indexed:
            raise ValueError(f"duplicate {description} {field}: {value}")
        indexed[value] = row
    return indexed


def validate_package(package: Path, decisions_path: Path) -> tuple[dict, list[dict], list[dict]]:
    manifest = read_json(package / "manifest.json")
    if manifest.get("review_mode") != "whole_raw_track_integrity_census":
        raise ValueError("package is not a whole raw-track integrity census")
    outputs = manifest.get("outputs", {})
    for name in ("review_items.json", "private_manifest.jsonl", "index.html"):
        expected = outputs.get(name)
        if not isinstance(expected, str) or sha256_file(package / name) != expected:
            raise ValueError(f"package output checksum mismatch: {name}")
    public_rows = json.loads((package / "review_items.json").read_text(encoding="utf-8"))
    private_rows = read_jsonl(package / "private_manifest.jsonl")
    if not isinstance(public_rows, list):
        raise ValueError("review_items.json must contain an array")
    public_by_id = index_unique(public_rows, "review_id", "public review item")
    private_by_id = index_unique(private_rows, "review_id", "private review item")
    if set(public_by_id) != set(private_by_id):
        raise ValueError("public/private review coverage mismatch")
    if len(public_rows) != manifest.get("review_cases"):
        raise ValueError("manifest review case count mismatch")
    evidence_paths = []
    for row in public_rows:
        evidence = row.get("evidence")
        if not isinstance(evidence, list) or not evidence:
            raise ValueError(f"public review item has no evidence: {row['review_id']}")
        for item in evidence:
            path = item.get("path")
            if not isinstance(path, str) or not path:
                raise ValueError(f"public evidence has no path: {row['review_id']}")
            relative = Path(path)
            if relative.is_absolute() or ".." in relative.parts:
                raise ValueError(f"unsafe public evidence path: {path}")
            evidence_paths.append(relative)
    if len(evidence_paths) != len(set(evidence_paths)):
        raise ValueError("duplicate public evidence path")
    if evidence_tree_sha256(package, evidence_paths) != outputs.get(
        "evidence_tree_sha256"
    ):
        raise ValueError("package evidence tree checksum mismatch")

    decisions = read_jsonl(decisions_path)
    decisions_by_id = index_unique(decisions, "review_id", "decision")
    if set(decisions_by_id) != set(private_by_id):
        missing = sorted(set(private_by_id) - set(decisions_by_id))
        extra = sorted(set(decisions_by_id) - set(private_by_id))
        raise ValueError(f"decision coverage mismatch: missing={missing}, extra={extra}")
    binding = manifest.get("binding_sha256")
    for review_id, decision in decisions_by_id.items():
        if decision.get("label") not in LABELS:
            raise ValueError(f"unsupported integrity label for {review_id}")
        if decision.get("source_binding_sha256") != binding:
            raise ValueError(f"decision binding mismatch for {review_id}")
        if int(decision.get("review_order", -1)) != int(
            private_by_id[review_id]["review_order"]
        ):
            raise ValueError(f"decision order mismatch for {review_id}")
    return manifest, private_rows, decisions


def evaluate(private_rows: list[dict], decisions: list[dict]) -> dict:
    decisions_by_id = index_unique(decisions, "review_id", "decision")
    rows = []
    for private in sorted(private_rows, key=lambda row: row["review_order"]):
        decision = decisions_by_id[private["review_id"]]
        rows.append(
            {
                "review_id": private["review_id"],
                "review_order": private["review_order"],
                "tracklet_key": private["tracklet_key"],
                "observation_count": private["observation_count"],
                "gap_count": private["gap_count"],
                "label": decision["label"],
                "review_seconds": decision.get("review_seconds"),
            }
        )
    pure = sum(row["label"] == "pure_track" for row in rows)
    impure = sum(row["label"] == "impure_track" for row in rows)
    uncertain = sum(row["label"] == "uncertain" for row in rows)
    eligible = pure + impure
    summary = {
        "reviewed_raw_tracks": len(rows),
        "eligible_raw_tracks": eligible,
        "pure_tracks": pure,
        "impure_tracks": impure,
        "uncertain_tracks": uncertain,
        "provisional_track_purity": round(pure / eligible, 6) if eligible else None,
        "detector_boundary_recall": None,
        "status": (
            "impure_tracks_require_boundary_localization"
            if impure
            else "single_review_census_has_no_observed_impure_track"
        ),
    }
    return {
        "schema_version": 1,
        "advisory_only": True,
        "provisional_single_review": True,
        "gold_eligible": False,
        "production_change_allowed": False,
        "training_allowed": False,
        "policy": (
            "impure tracks require boundary localization and independent review; "
            "uncertain remains unknown; track-level labels cannot score boundary recall"
        ),
        "summary": summary,
        "tracks": rows,
    }


def build_audit(package: Path, decisions_path: Path, output: Path) -> dict:
    package_manifest, private_rows, decisions = validate_package(package, decisions_path)
    report = evaluate(private_rows, decisions)
    report["inputs"] = {
        "package_manifest": {
            "path": str(package / "manifest.json"),
            "sha256": sha256_file(package / "manifest.json"),
        },
        "decisions": {
            "path": str(decisions_path),
            "sha256": sha256_file(decisions_path),
        },
    }
    output.mkdir(parents=True, exist_ok=True)
    submitted = output / "submitted_decisions.jsonl"
    submitted.write_bytes(decisions_path.read_bytes())
    report_path = output / "track_integrity_audit.json"
    report_path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    manifest = {
        "schema_version": 1,
        "advisory_only": True,
        "source_binding_sha256": package_manifest["binding_sha256"],
        "summary": report["summary"],
        "outputs": {
            "submitted_decisions.jsonl": sha256_file(submitted),
            "track_integrity_audit.json": sha256_file(report_path),
        },
    }
    (output / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return manifest


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--review-package", required=True, type=Path)
    parser.add_argument("--decisions", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    manifest = build_audit(args.review_package, args.decisions, args.output)
    print(json.dumps(manifest["summary"], sort_keys=True), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
