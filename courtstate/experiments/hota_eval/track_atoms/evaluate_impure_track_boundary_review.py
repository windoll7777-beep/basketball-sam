"""Import a focused boundary review for owner-marked impure raw tracks."""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

from detect_track_atom_boundaries import sha256_file
from reconcile_simple_atom_review import index_unique, validate_inputs


def load_selection_scope(package_manifest: dict, private_rows: list[dict]) -> dict:
    ledgers = package_manifest.get("inputs", {}).get("ledgers")
    if not isinstance(ledgers, list) or len(ledgers) != 1:
        raise ValueError("localization package must bind exactly one selection ledger")
    ledger_meta = ledgers[0]
    ledger_path = Path(str(ledger_meta.get("path", "")))
    expected_hash = ledger_meta.get("sha256")
    if not ledger_path.is_file() or sha256_file(ledger_path) != expected_hash:
        raise ValueError("bound localization selection ledger checksum mismatch")
    selection = json.loads(ledger_path.read_text(encoding="utf-8"))
    review_mode = selection.get("review_mode")
    supported_modes = {
        "impure_track_candidate_boundary_localization",
        "impure_track_adjacent_boundary_localization",
    }
    if (
        review_mode not in supported_modes
        or selection.get("label_informed_selection") is not True
        or selection.get("held_out_evaluation") is not False
    ):
        raise ValueError("bound ledger is not an impure-track localization selection")
    events = selection.get("events")
    if not isinstance(events, list) or len(events) != len(private_rows):
        raise ValueError("selection/package case count mismatch")
    for private in private_rows:
        event = private.get("source_event", {})
        is_candidate = (
            event.get("localization_reason")
            == "candidate_on_owner_marked_impure_track"
            and event.get("source_detector") in {"gap", "continuous"}
        )
        is_adjacent = (
            event.get("localization_reason")
            == "exhaustive_adjacent_pair_on_owner_marked_impure_track"
            and event.get("source_detector") == "exhaustive_adjacent"
        )
        is_expected_mode = (
            is_candidate
            if review_mode == "impure_track_candidate_boundary_localization"
            else is_adjacent
        )
        marker_is_valid = (
            event.get("boundary_candidate") is True
            if review_mode == "impure_track_candidate_boundary_localization"
            else event.get("boundary_pair") is True
        )
        if not marker_is_valid or not is_expected_mode:
            raise ValueError("package contains a non-localization boundary event")
    impure = selection.get("impure_track_keys")
    unresolved = selection.get("unresolved_impure_track_keys")
    if not isinstance(impure, list) or not isinstance(unresolved, list):
        raise ValueError("selection ledger has invalid impure-track scope")
    return {
        "review_mode": review_mode,
        "impure_track_keys": sorted(str(key) for key in impure),
        "unresolved_impure_track_keys": sorted(str(key) for key in unresolved),
    }


def evaluate(private_rows: list[dict], decisions: list[dict]) -> dict:
    decisions_by_id = index_unique(decisions, "decision")
    rows = []
    by_track: dict[str, list[dict]] = defaultdict(list)
    for private in sorted(private_rows, key=lambda row: row["review_order"]):
        decision = decisions_by_id[private["review_id"]]
        event = private["source_event"]
        label = decision["label"]
        row = {
            "review_id": private["review_id"],
            "review_order": private["review_order"],
            "tracklet_key": private["tracklet_key"],
            "event_kind": private["event_kind"],
            "left_anchor": private["left_anchor"],
            "right_anchor": private["right_anchor"],
            "label": label,
            "source_detector": event.get("source_detector"),
            "review_seconds": decision["review_seconds"],
        }
        if "split_after_frame" in event:
            row["split_after_frame"] = int(event["split_after_frame"])
        else:
            row["left_frame"] = int(event["left_frame"])
            row["right_frame"] = int(event["right_frame"])
        rows.append(row)
        by_track[row["tracklet_key"]].append(row)

    tracks = []
    for tracklet_key, cases in sorted(by_track.items()):
        different = sum(row["label"] == "different_identity" for row in cases)
        same = sum(row["label"] == "same_identity" for row in cases)
        uncertain = sum(row["label"] == "uncertain" for row in cases)
        tracks.append(
            {
                "tracklet_key": tracklet_key,
                "candidate_cases": len(cases),
                "confirmed_different_candidates": different,
                "same_candidates": same,
                "uncertain_candidates": uncertain,
                "status": (
                    "candidate_boundary_localized"
                    if different
                    else "impure_track_still_unlocalized"
                ),
            }
        )
    localized = sum(
        row["status"] == "candidate_boundary_localized" for row in tracks
    )
    summary = {
        "reviewed_candidates": len(rows),
        "impure_tracks_in_package": len(tracks),
        "tracks_with_localized_candidate_boundary": localized,
        "tracks_still_unlocalized": len(tracks) - localized,
        "different_candidates": sum(
            row["label"] == "different_identity" for row in rows
        ),
        "same_candidates": sum(row["label"] == "same_identity" for row in rows),
        "uncertain_candidates": sum(row["label"] == "uncertain" for row in rows),
        "detector_boundary_recall": None,
        "status": (
            "localized_atoms_require_purity_review"
            if localized == len(tracks)
            else "coarse_localization_required"
        ),
    }
    return {
        "schema_version": 1,
        "advisory_only": True,
        "label_informed_selection": True,
        "provisional_single_review": True,
        "gold_eligible": False,
        "production_change_allowed": False,
        "training_allowed": False,
        "policy": (
            "different localizes a candidate boundary but does not prove all changes "
            "were found; split atoms require whole-atom purity review"
        ),
        "summary": summary,
        "tracks": tracks,
        "cases": rows,
    }


def build_audit(package: Path, decisions_path: Path, output: Path) -> dict:
    package_manifest, _, private_rows, decisions = validate_inputs(
        package, decisions_path, require_first_labels=False
    )
    if package_manifest.get("candidate_only") is not False:
        raise ValueError("localization package must contain an explicit selected ledger")
    scope = load_selection_scope(package_manifest, private_rows)
    report = evaluate(private_rows, decisions)
    report["selection_scope"] = scope
    report["localization_method"] = scope["review_mode"]
    report["summary"]["impure_tracks_selected_scope"] = len(
        scope["impure_track_keys"]
    )
    report["summary"]["unresolved_impure_tracks_before_review"] = len(
        scope["unresolved_impure_track_keys"]
    )
    if scope["unresolved_impure_track_keys"]:
        report["summary"]["status"] = "coarse_localization_required"
    output.mkdir(parents=True, exist_ok=True)
    submitted = output / "submitted_decisions.jsonl"
    submitted.write_bytes(decisions_path.read_bytes())
    report_path = output / "impure_boundary_localization.json"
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
            "impure_boundary_localization.json": sha256_file(report_path),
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
