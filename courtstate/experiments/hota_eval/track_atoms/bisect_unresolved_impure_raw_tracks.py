"""Materialize and losslessly bisect detector-uncovered impure raw tracks.

Whole-track integrity labels identify polluted raw tracks, but do not identify
the change boundary.  This entry point handles only owner-marked impure tracks
that have no frozen detector candidate.  It first materializes anonymous,
identity-ineligible root atoms, then bisects roots with enough observations.
Short roots remain explicit unknown observations.  No midpoint is interpreted
as an identity boundary and no observation is discarded.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

from bisect_impure_track_atoms import bisect_rows, load_json
from build_track_atoms import identity_unassigned_row
from build_track_integrity_review import group_window_rows
from detect_contiguous_track_drift import load_rows
from detect_track_atom_boundaries import frame_of, sha256_file
from evaluate_track_integrity_detector_coverage import load_integrity_result


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.write_text(
        "".join(
            json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in rows
        ),
        encoding="utf-8",
    )


def verify_artifact(reference: dict, name: str) -> Path:
    if not isinstance(reference, dict):
        raise ValueError(f"{name} reference must be an object")
    path_text = reference.get("path")
    expected = reference.get("sha256")
    if not isinstance(path_text, str) or not isinstance(expected, str):
        raise ValueError(f"{name} reference requires path and sha256")
    path = Path(path_text)
    if not path.is_file() or sha256_file(path) != expected:
        raise ValueError(f"{name} checksum mismatch")
    return path


def validate_selection(
    selection_path: Path,
    integrity_audit_path: Path,
    impure_keys: set[str],
) -> tuple[dict, list[str], list[str]]:
    selection = load_json(selection_path)
    if selection.get("label_informed_selection") is not True:
        raise ValueError("localization selection must be label-informed")
    if selection.get("held_out_evaluation") is not False:
        raise ValueError("localization selection must not claim held-out evaluation")
    if selection.get("review_mode") != "impure_track_candidate_boundary_localization":
        raise ValueError("unsupported localization selection mode")

    inputs = selection.get("inputs")
    if not isinstance(inputs, dict):
        raise ValueError("localization selection requires inputs")
    report_path = verify_artifact(inputs.get("integrity_report"), "integrity report")
    if (
        sha256_file(report_path) != sha256_file(integrity_audit_path)
        or report_path.read_bytes() != integrity_audit_path.read_bytes()
    ):
        raise ValueError("localization selection is not bound to integrity audit")
    verify_artifact(inputs.get("gap_predictions"), "gap predictions")
    verify_artifact(inputs.get("continuous_predictions"), "continuous predictions")

    events = selection.get("events")
    unresolved = selection.get("unresolved_impure_track_keys")
    declared_impure = selection.get("impure_track_keys")
    if not isinstance(events, list) or not isinstance(unresolved, list):
        raise ValueError("localization selection requires events and unresolved tracks")
    if not isinstance(declared_impure, list):
        raise ValueError("localization selection requires impure track keys")
    declared = [str(key) for key in declared_impure]
    unresolved_keys = [str(key) for key in unresolved]
    if len(declared) != len(set(declared)) or set(declared) != impure_keys:
        raise ValueError("localization selection impure scope mismatch")
    if len(unresolved_keys) != len(set(unresolved_keys)):
        raise ValueError("duplicate unresolved impure track key")

    candidate_keys = []
    for event in events:
        key = str(event.get("tracklet_key", ""))
        if key not in impure_keys:
            raise ValueError(f"candidate is outside impure scope: {key!r}")
        if event.get("boundary_candidate") is not True:
            raise ValueError("selected detector event lacks boundary_candidate=true")
        candidate_keys.append(key)
    candidate_track_keys = sorted(set(candidate_keys))
    if set(candidate_track_keys) & set(unresolved_keys):
        raise ValueError("candidate-covered and unresolved impure scopes overlap")
    if set(candidate_track_keys) | set(unresolved_keys) != impure_keys:
        raise ValueError("localization selection does not cover every impure track")

    summary = selection.get("summary")
    expected_summary = {
        "impure_tracks": len(impure_keys),
        "selected_candidates": len(events),
        "tracks_with_candidates": len(candidate_track_keys),
        "unresolved_impure_tracks": len(unresolved_keys),
    }
    if not isinstance(summary, dict) or any(
        summary.get(key) != value for key, value in expected_summary.items()
    ):
        raise ValueError("localization selection summary mismatch")
    return selection, candidate_track_keys, sorted(unresolved_keys)


def anonymous_root_key(
    source_tracklet_key: str,
    rows: list[dict],
    tracklets_sha256: str,
    audit_sha256: str,
    selection_sha256: str,
) -> str:
    payload = {
        "source_tracklet_key": source_tracklet_key,
        "frames": [frame_of(row) for row in rows],
        "tracklets_sha256": tracklets_sha256,
        "integrity_audit_sha256": audit_sha256,
        "localization_selection_sha256": selection_sha256,
    }
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
    return "integrity-root-" + hashlib.sha256(encoded).hexdigest()[:16]


def materialize_root_row(row: dict, source_key: str, root_key: str) -> dict:
    output = identity_unassigned_row(row)
    output.update(
        {
            "source_tracklet_key": source_key,
            "raw_tracklet_key": source_key,
            "tracklet_key": root_key,
            "track_atom_id": root_key,
            "atom_state": "stable_unassigned",
            "training_allowed": False,
        }
    )
    return output


def validate_review_scope(
    audit: dict,
    package_manifest: dict,
    grouped: dict[str, list[dict]],
) -> dict[str, dict]:
    tracks = audit["tracks"]
    indexed = {str(track["tracklet_key"]): track for track in tracks}
    min_observations = int(package_manifest.get("min_observations", 0))
    if min_observations < 2:
        raise ValueError("integrity package has invalid min_observations")
    eligible = {key for key, rows in grouped.items() if len(rows) >= min_observations}
    if eligible != set(indexed):
        raise ValueError("integrity audit does not cover every eligible window track")
    for key, track in indexed.items():
        rows = grouped[key]
        if int(track.get("observation_count", -1)) != len(rows):
            raise ValueError(f"integrity observation count mismatch: {key}")
        expected_gaps = sum(
            frame_of(right) != frame_of(left) + 1
            for left, right in zip(rows, rows[1:])
        )
        if int(track.get("gap_count", -1)) != expected_gaps:
            raise ValueError(f"integrity gap count mismatch: {key}")
    expected_counts = {
        "raw_tracks_in_window": len(grouped),
        "review_cases": len(eligible),
        "excluded_short_tracks": len(grouped) - len(eligible),
    }
    if any(package_manifest.get(key) != value for key, value in expected_counts.items()):
        raise ValueError("integrity package window summary mismatch")
    return indexed


def build_initial_bisection(
    tracklets_path: Path,
    integrity_result: Path,
    selection_path: Path,
    output: Path,
    min_child_observations: int = 2,
) -> dict:
    if min_child_observations < 2:
        raise ValueError("min-child-observations must be at least 2")
    integrity_manifest, audit, expected_tracklets_hash = load_integrity_result(
        integrity_result
    )
    tracklets_sha256 = sha256_file(tracklets_path)
    if tracklets_sha256 != expected_tracklets_hash:
        raise ValueError("raw tracklets do not match integrity review package")

    package_reference = audit["inputs"]["package_manifest"]
    package_path = Path(package_reference["path"])
    package_manifest = load_json(package_path)
    frame_window = package_manifest.get("frame_window")
    if not isinstance(frame_window, dict):
        raise ValueError("integrity package requires a frame window")
    frame_start = int(frame_window.get("start", -1))
    frame_end = int(frame_window.get("end", -1))
    grouped = group_window_rows(load_rows(tracklets_path), frame_start, frame_end)
    labels = validate_review_scope(audit, package_manifest, grouped)
    impure_keys = {
        key for key, track in labels.items() if track.get("label") == "impure_track"
    }
    selection, candidate_keys, unresolved_keys = validate_selection(
        selection_path,
        integrity_result / "track_integrity_audit.json",
        impure_keys,
    )
    if not unresolved_keys:
        raise ValueError("localization selection has no unresolved impure tracks")

    audit_sha256 = sha256_file(integrity_result / "track_integrity_audit.json")
    selection_sha256 = sha256_file(selection_path)
    root_rows: list[dict] = []
    child_rows: list[dict] = []
    unresolved_rows: list[dict] = []
    root_atoms_manifest: list[dict] = []
    parents: list[dict] = []
    children_manifest: list[dict] = []
    unresolved_manifest: list[dict] = []

    for source_key in unresolved_keys:
        source_rows = grouped[source_key]
        root_key = anonymous_root_key(
            source_key,
            source_rows,
            tracklets_sha256,
            audit_sha256,
            selection_sha256,
        )
        materialized = [
            materialize_root_row(row, source_key, root_key) for row in source_rows
        ]
        root_rows.extend(materialized)
        root_atoms_manifest.append(
            {
                "track_atom_id": root_key,
                "source_tracklet_key": source_key,
                "observation_count": len(materialized),
                "first_frame": frame_of(materialized[0]),
                "last_frame": frame_of(materialized[-1]),
                "identity_eligible": False,
            }
        )
        children = bisect_rows(
            root_key,
            materialized,
            tracklets_sha256,
            audit_sha256,
            min_child_observations,
        )
        if not children:
            unresolved_manifest.append(
                {
                    "parent_track_atom_id": root_key,
                    "source_tracklet_key": source_key,
                    "observation_count": len(materialized),
                    "first_frame": frame_of(materialized[0]),
                    "last_frame": frame_of(materialized[-1]),
                    "reason": "too_short_for_lossless_bisection",
                }
            )
            for row in materialized:
                unresolved_rows.append(
                    {
                        **row,
                        "tracklet_key": None,
                        "track_atom_id": None,
                        "atom_state": "unknown_transition",
                        "identity_assignment_status": "unknown_transition",
                        "unresolved_reason": "too_short_for_lossless_bisection",
                    }
                )
            continue

        parent = {
            "parent_track_atom_id": root_key,
            "source_tracklet_key": source_key,
            "observation_count": len(materialized),
            "first_frame": frame_of(materialized[0]),
            "last_frame": frame_of(materialized[-1]),
            "children": [],
        }
        for side, (child_key, segment_rows) in zip(("left", "right"), children):
            entry = {
                "track_atom_id": child_key,
                "parent_track_atom_id": root_key,
                "source_tracklet_key": source_key,
                "side": side,
                "observation_count": len(segment_rows),
                "first_frame": frame_of(segment_rows[0]),
                "last_frame": frame_of(segment_rows[-1]),
                "purity_review_eligible": True,
                "identity_eligible": False,
            }
            children_manifest.append(entry)
            parent["children"].append(entry)
            for row in segment_rows:
                child_rows.append(
                    {
                        **row,
                        "parent_track_atom_id": root_key,
                        "tracklet_key": child_key,
                        "track_atom_id": child_key,
                        "identity_eligible": False,
                        "training_allowed": False,
                        "purity_review_eligible": True,
                    }
                )
        parents.append(parent)

    target_observations = len(root_rows)
    preserved_observations = len(child_rows) + len(unresolved_rows)
    if target_observations != preserved_observations:
        raise ValueError("initial bisection observation conservation failed")

    output.mkdir(parents=True, exist_ok=True)
    root_path = output / "unresolved_impure_root_atoms.jsonl"
    child_path = output / "purity_bisection_tracklets.jsonl"
    unresolved_path = output / "unresolved_short_impure_tracklets.jsonl"
    write_jsonl(root_path, root_rows)
    write_jsonl(child_path, child_rows)
    write_jsonl(unresolved_path, unresolved_rows)

    summary = {
        "reviewed_raw_tracks": len(labels),
        "unreviewed_short_raw_tracks": len(grouped) - len(labels),
        "impure_raw_tracks": len(impure_keys),
        "candidate_covered_impure_tracks": len(candidate_keys),
        "target_unresolved_impure_tracks": len(unresolved_keys),
        "root_atoms": len(unresolved_keys),
        "root_observations": target_observations,
        "bisected_impure_atoms": len(parents),
        "unresolved_short_impure_atoms": len(unresolved_manifest),
        "child_atoms": len(children_manifest),
        "child_observations": len(child_rows),
        "unresolved_short_observations": len(unresolved_rows),
        "dropped_observations": 0,
        "detector_boundary_recall": None,
    }
    manifest = {
        "schema_version": 1,
        "advisory_only": True,
        "gold_eligible": False,
        "production_change_allowed": False,
        "identity_eligible": False,
        "training_allowed": False,
        "label_informed_selection": True,
        "held_out_evaluation": False,
        "purpose": "lossless initial bisection of detector-uncovered impure raw tracks",
        "policy": (
            "whole-track labels select unresolved impure roots only; anonymous midpoint "
            "partitions are not identity boundaries; every child requires purity review"
        ),
        "min_child_observations": min_child_observations,
        "source_binding_sha256": integrity_manifest["source_binding_sha256"],
        "frame_window": {"start": frame_start, "end": frame_end},
        "summary": summary,
        "candidate_covered_impure_track_keys": candidate_keys,
        "target_unresolved_impure_track_keys": unresolved_keys,
        "atoms": root_atoms_manifest,
        "parents": parents,
        "children": children_manifest,
        "unresolved": unresolved_manifest,
        "inputs": {
            "tracklets": {"path": str(tracklets_path), "sha256": tracklets_sha256},
            "integrity_result_manifest": {
                "path": str(integrity_result / "manifest.json"),
                "sha256": sha256_file(integrity_result / "manifest.json"),
            },
            "integrity_audit": {
                "path": str(integrity_result / "track_integrity_audit.json"),
                "sha256": audit_sha256,
            },
            "review_package_manifest": {
                "path": str(package_path),
                "sha256": sha256_file(package_path),
                "binding_sha256": package_manifest["binding_sha256"],
            },
            "localization_selection": {
                "path": str(selection_path),
                "sha256": selection_sha256,
            },
        },
        "outputs": {
            "unresolved_impure_root_atoms.jsonl": sha256_file(root_path),
            "purity_bisection_tracklets.jsonl": sha256_file(child_path),
            "unresolved_short_impure_tracklets.jsonl": sha256_file(
                unresolved_path
            ),
        },
    }
    (output / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return manifest


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tracklets", required=True, type=Path)
    parser.add_argument("--integrity-result", required=True, type=Path)
    parser.add_argument("--localization-selection", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--min-child-observations", type=int, default=2)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    manifest = build_initial_bisection(
        args.tracklets,
        args.integrity_result,
        args.localization_selection,
        args.output,
        args.min_child_observations,
    )
    print(json.dumps(manifest["summary"], sort_keys=True), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
