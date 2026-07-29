"""Audit frozen detector candidates against a whole-track integrity census.

Whole-track labels and boundary labels have different granularity.  A pure
whole track disproves every boundary candidate on that raw track, but an impure
whole track does not prove that a candidate found the correct boundary.
Uncertain and unreviewed tracks remain excluded.  Consequently this audit can
count provisional false positives and track-level impure coverage, but it must
leave boundary precision and recall undefined.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from detect_track_atom_boundaries import sha256_file
from evaluate_atom_boundary_detectors import event_kind, ratio
from evaluate_blind_candidate_review import candidate_events, load_json, write_json

TRACK_LABELS = {"pure_track", "impure_track", "uncertain"}


def validate_integrity_summary(audit: dict, tracks: list[dict]) -> None:
    summary = audit.get("summary")
    if not isinstance(summary, dict):
        raise ValueError("integrity audit requires a summary object")
    expected = {
        "reviewed_raw_tracks": len(tracks),
        "eligible_raw_tracks": sum(
            row["label"] in {"pure_track", "impure_track"} for row in tracks
        ),
        "pure_tracks": sum(row["label"] == "pure_track" for row in tracks),
        "impure_tracks": sum(row["label"] == "impure_track" for row in tracks),
        "uncertain_tracks": sum(row["label"] == "uncertain" for row in tracks),
    }
    mismatched = {
        key: {"expected": value, "actual": summary.get(key)}
        for key, value in expected.items()
        if summary.get(key) != value
    }
    if mismatched:
        raise ValueError(f"integrity summary mismatch: {mismatched}")


def load_integrity_result(result: Path) -> tuple[dict, dict, str]:
    manifest = load_json(result / "manifest.json")
    outputs = manifest.get("outputs")
    if not isinstance(outputs, dict):
        raise ValueError("integrity result manifest requires outputs")
    for name in ("submitted_decisions.jsonl", "track_integrity_audit.json"):
        expected = outputs.get(name)
        if not isinstance(expected, str) or sha256_file(result / name) != expected:
            raise ValueError(f"integrity result checksum mismatch: {name}")

    audit = load_json(result / "track_integrity_audit.json")
    if audit.get("provisional_single_review") is not True:
        raise ValueError("integrity audit must be a provisional single review")
    for field in ("gold_eligible", "production_change_allowed", "training_allowed"):
        if audit.get(field) is not False:
            raise ValueError(f"integrity audit must set {field}=false")
    if manifest.get("summary") != audit.get("summary"):
        raise ValueError("integrity result manifest summary mismatch")

    tracks = audit.get("tracks")
    if not isinstance(tracks, list):
        raise ValueError("integrity audit requires tracks")
    seen = set()
    for row in tracks:
        key = str(row.get("tracklet_key", ""))
        if not key or key in seen:
            raise ValueError(f"invalid or duplicate integrity track key: {key!r}")
        if row.get("label") not in TRACK_LABELS:
            raise ValueError(f"unsupported integrity track label: {row.get('label')!r}")
        seen.add(key)
    validate_integrity_summary(audit, tracks)

    inputs = audit.get("inputs")
    if not isinstance(inputs, dict):
        raise ValueError("integrity audit requires inputs")
    decisions = inputs.get("decisions")
    archived_decisions_hash = outputs["submitted_decisions.jsonl"]
    if not isinstance(decisions, dict) or decisions.get("sha256") != archived_decisions_hash:
        raise ValueError("integrity audit decisions do not match archived submission")
    package_input = inputs.get("package_manifest")
    if not isinstance(package_input, dict):
        raise ValueError("integrity audit requires package manifest input")
    package_path_text = package_input.get("path")
    package_hash = package_input.get("sha256")
    if not isinstance(package_path_text, str) or not isinstance(package_hash, str):
        raise ValueError("invalid integrity package manifest input")
    package_path = Path(package_path_text)
    if sha256_file(package_path) != package_hash:
        raise ValueError("integrity package manifest checksum mismatch")
    package_manifest = load_json(package_path)
    if package_manifest.get("binding_sha256") != manifest.get("source_binding_sha256"):
        raise ValueError("integrity result binding mismatch")
    tracklets = package_manifest.get("inputs", {}).get("tracklets")
    tracklets_hash = tracklets.get("sha256") if isinstance(tracklets, dict) else None
    if not isinstance(tracklets_hash, str) or not tracklets_hash:
        raise ValueError("integrity package has no tracklets checksum")
    return manifest, audit, tracklets_hash


def prediction_tracklets_sha256(payload: dict, name: str) -> str:
    tracklets = payload.get("inputs", {}).get("tracklets")
    value = tracklets.get("sha256") if isinstance(tracklets, dict) else None
    if not isinstance(value, str) or not value:
        raise ValueError(f"{name} predictions have no tracklets checksum")
    return value


def summarize_candidate_rows(rows: list[dict]) -> dict:
    statuses = (
        "provisional_false_positive",
        "requires_boundary_localization",
        "excluded_uncertain_track",
        "excluded_unreviewed_track",
    )
    return {
        "detector_candidates": len(rows),
        **{status: sum(row["outcome"] == status for row in rows) for status in statuses},
        "candidate_precision": None,
        "detector_boundary_recall": None,
    }


def evaluate(audit: dict, gap_payload: dict, continuous_payload: dict) -> dict:
    tracks_by_key = {str(row["tracklet_key"]): row for row in audit["tracks"]}
    predictions = candidate_events(gap_payload, continuous_payload)
    rows = []
    for key, event in sorted(predictions.items()):
        tracklet_key = str(event["tracklet_key"])
        track = tracks_by_key.get(tracklet_key)
        label = track.get("label") if track else None
        if label == "pure_track":
            outcome = "provisional_false_positive"
        elif label == "impure_track":
            outcome = "requires_boundary_localization"
        elif label == "uncertain":
            outcome = "excluded_uncertain_track"
        else:
            outcome = "excluded_unreviewed_track"
        row = {
            "event_key": key,
            "detector": event_kind(event),
            "tracklet_key": tracklet_key,
            "track_label": label,
            "outcome": outcome,
            "score": event.get("score"),
        }
        if row["detector"] == "continuous":
            row["split_after_frame"] = int(event["split_after_frame"])
        else:
            row["left_frame"] = int(event["left_frame"])
            row["right_frame"] = int(event["right_frame"])
        rows.append(row)

    impure_tracks = {
        key for key, row in tracks_by_key.items() if row["label"] == "impure_track"
    }
    impure_with_candidate = {
        row["tracklet_key"]
        for row in rows
        if row["outcome"] == "requires_boundary_localization"
    }
    unresolved_impure = sorted(impure_tracks - impure_with_candidate)
    overall = summarize_candidate_rows(rows) | {
        "reviewed_impure_tracks": len(impure_tracks),
        "impure_tracks_with_candidates": len(impure_with_candidate),
        "impure_tracks_without_candidates": len(unresolved_impure),
        "impure_track_candidate_coverage": ratio(
            len(impure_with_candidate), len(impure_tracks)
        ),
        "status": (
            "impure_tracks_require_boundary_localization"
            if impure_tracks
            else "no_observed_impure_track_boundary_metrics_undefined"
        ),
    }
    by_detector = {}
    for name in ("gap", "continuous"):
        detector_rows = [row for row in rows if row["detector"] == name]
        by_detector[name] = {
            "summary": summarize_candidate_rows(detector_rows),
            "events": detector_rows,
        }
    return {
        "schema_version": 1,
        "advisory_only": True,
        "provisional_single_review": True,
        "gold_eligible": False,
        "production_change_allowed": False,
        "training_allowed": False,
        "metric_scope": "whole-track integrity labels; boundary precision and recall undefined",
        "policy": (
            "pure-track candidates are provisional false positives; candidates on impure "
            "tracks require boundary localization; uncertain and unreviewed tracks stay excluded"
        ),
        "overall": overall,
        "unresolved_impure_track_keys": unresolved_impure,
        **by_detector,
    }


def build_audit(
    integrity_result: Path,
    gap_path: Path,
    continuous_path: Path,
    output: Path,
) -> dict:
    integrity_manifest, integrity_audit, tracklets_hash = load_integrity_result(
        integrity_result
    )
    gap_payload = load_json(gap_path)
    continuous_payload = load_json(continuous_path)
    supplied_hashes = {
        prediction_tracklets_sha256(gap_payload, "gap"),
        prediction_tracklets_sha256(continuous_payload, "continuous"),
    }
    if supplied_hashes != {tracklets_hash}:
        raise ValueError("prediction and integrity tracklets checksums do not match")
    report = evaluate(integrity_audit, gap_payload, continuous_payload)
    report["inputs"] = {
        "integrity_result_manifest": {
            "path": str(integrity_result / "manifest.json"),
            "sha256": sha256_file(integrity_result / "manifest.json"),
            "source_binding_sha256": integrity_manifest["source_binding_sha256"],
        },
        "gap_predictions": {"path": str(gap_path), "sha256": sha256_file(gap_path)},
        "continuous_predictions": {
            "path": str(continuous_path),
            "sha256": sha256_file(continuous_path),
        },
        "tracklets_sha256": tracklets_hash,
    }
    output.mkdir(parents=True, exist_ok=True)
    report_path = output / "track_integrity_detector_coverage.json"
    write_json(report_path, report)
    manifest = {
        "schema_version": 1,
        "advisory_only": True,
        "purpose": "whole-track integrity versus frozen detector candidate audit",
        "source_binding_sha256": integrity_manifest["source_binding_sha256"],
        "summary": report["overall"],
        "outputs": {
            "track_integrity_detector_coverage.json": sha256_file(report_path),
        },
    }
    write_json(output / "manifest.json", manifest)
    return manifest


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--integrity-result", required=True, type=Path)
    parser.add_argument("--gap-predictions", required=True, type=Path)
    parser.add_argument("--continuous-predictions", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    manifest = build_audit(
        args.integrity_result,
        args.gap_predictions,
        args.continuous_predictions,
        args.output,
    )
    print(json.dumps(manifest["summary"], sort_keys=True), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
