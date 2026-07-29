"""Fail closed on whole-track impurity that adjacent reviews cannot localize.

If a provisionally impure segment has exhaustive N-1 adjacent-pair coverage and
every pair is labelled ``same_identity``, further lossless bisection cannot
identify a defensible cut.  Preserve every observation, clear the active atom
assignment, and keep the segment out of identity training as an unresolved
distributed-drift conflict.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

from bisect_impure_track_atoms import group_rows, load_json
from detect_contiguous_track_drift import load_rows
from detect_track_atom_boundaries import frame_of, sha256_file

PAIR_LABELS = {"same_identity", "different_identity", "uncertain"}
CONFLICT_REASON = "whole_impure_all_adjacent_pairs_same"


def _validate_bound_package(
    audit: dict,
    tracklets_sha256: str,
    audit_name: str,
) -> dict:
    package_input = audit.get("inputs", {}).get("package_manifest", {})
    package_path_value = package_input.get("path")
    package_sha256 = package_input.get("sha256")
    if not isinstance(package_path_value, str) or not package_path_value:
        raise ValueError(f"{audit_name} is missing its review-package manifest")
    package_path = Path(package_path_value)
    if not package_path.is_file() or sha256_file(package_path) != package_sha256:
        raise ValueError(f"{audit_name} review-package manifest checksum mismatch")
    package = load_json(package_path)
    bound_tracklets = package.get("inputs", {}).get("tracklets", {})
    if bound_tracklets.get("sha256") != tracklets_sha256:
        raise ValueError(f"{audit_name} is not bound to the supplied tracklets")
    return package


def _load_impure_tracks(
    audit: dict,
    grouped: dict[str, list[dict]],
    tracklets_sha256: str,
) -> dict[str, dict]:
    if audit.get("provisional_single_review") is not True:
        raise ValueError("purity audit must be a provisional single review")
    if audit.get("training_allowed") is not False:
        raise ValueError("purity audit must forbid training")
    _validate_bound_package(audit, tracklets_sha256, "purity audit")
    tracks = audit.get("tracks")
    if not isinstance(tracks, list) or not tracks:
        raise ValueError("purity audit must contain reviewed tracks")
    indexed: dict[str, dict] = {}
    for track in tracks:
        key = str(track.get("tracklet_key", ""))
        if not key or key in indexed:
            raise ValueError(f"invalid or duplicate purity track: {key}")
        rows = grouped.get(key)
        if rows is None:
            raise ValueError(f"purity track is absent from supplied tracklets: {key}")
        if int(track.get("observation_count", -1)) != len(rows):
            raise ValueError(f"purity observation count mismatch: {key}")
        if track.get("label") == "impure_track":
            indexed[key] = track
    if not indexed:
        raise ValueError("purity audit has no impure track")
    return indexed


def _load_adjacent_cases(
    audit: dict,
    tracklets_sha256: str,
) -> dict[str, list[dict]]:
    if audit.get("localization_method") != (
        "impure_track_adjacent_boundary_localization"
    ):
        raise ValueError("adjacent audit has the wrong localization method")
    if audit.get("provisional_single_review") is not True:
        raise ValueError("adjacent audit must be a provisional single review")
    if audit.get("training_allowed") is not False:
        raise ValueError("adjacent audit must forbid training")
    _validate_bound_package(audit, tracklets_sha256, "adjacent audit")
    cases = audit.get("cases")
    if not isinstance(cases, list):
        raise ValueError("adjacent audit must contain cases")
    grouped: dict[str, list[dict]] = defaultdict(list)
    review_ids = set()
    for case in cases:
        review_id = str(case.get("review_id", ""))
        tracklet_key = str(case.get("tracklet_key", ""))
        label = case.get("label")
        if not review_id or review_id in review_ids:
            raise ValueError(f"invalid or duplicate adjacent review ID: {review_id}")
        review_ids.add(review_id)
        if not tracklet_key or label not in PAIR_LABELS:
            raise ValueError(f"invalid adjacent review case: {review_id}")
        if case.get("source_detector") != "exhaustive_adjacent":
            raise ValueError(f"case is not an exhaustive adjacent pair: {review_id}")
        left = int(case["left_anchor"])
        right = int(case["right_anchor"])
        if right <= left:
            raise ValueError(f"invalid adjacent anchors: {review_id}")
        grouped[tracklet_key].append(
            {
                "review_id": review_id,
                "left_anchor": left,
                "right_anchor": right,
                "label": label,
            }
        )
    return dict(grouped)


def _classify(
    grouped_rows: dict[str, list[dict]],
    impure_tracks: dict[str, dict],
    adjacent_by_track: dict[str, list[dict]],
) -> list[dict]:
    classifications = []
    for key, purity_track in sorted(impure_tracks.items()):
        rows = grouped_rows[key]
        frames = [frame_of(row) for row in rows]
        expected_pairs = list(zip(frames, frames[1:]))
        cases = sorted(
            adjacent_by_track.get(key, []),
            key=lambda row: (row["left_anchor"], row["right_anchor"]),
        )
        actual_pairs = [
            (case["left_anchor"], case["right_anchor"]) for case in cases
        ]
        if actual_pairs != expected_pairs:
            raise ValueError(
                f"adjacent coverage mismatch for {key}: "
                f"expected={expected_pairs}, actual={actual_pairs}"
            )
        counts = Counter(case["label"] for case in cases)
        if counts["different_identity"]:
            status = "boundary_localizable"
        elif counts["uncertain"]:
            status = "boundary_uncertain"
        else:
            status = "unresolved_distributed_identity_drift"
        classifications.append(
            {
                "tracklet_key": key,
                "observation_count": len(rows),
                "first_frame": frames[0],
                "last_frame": frames[-1],
                "whole_review_id": purity_track["review_id"],
                "whole_label": "impure_track",
                "adjacent_pair_count": len(cases),
                "adjacent_label_counts": {
                    label: counts[label] for label in sorted(PAIR_LABELS)
                },
                "adjacent_review_ids": [case["review_id"] for case in cases],
                "status": status,
                "reason": CONFLICT_REASON if status.startswith("unresolved_") else None,
            }
        )
    return classifications


def build_conflict_audit(
    tracklets_path: Path,
    purity_audit_path: Path,
    adjacent_audit_path: Path,
    output: Path,
) -> dict:
    grouped = group_rows(load_rows(tracklets_path))
    tracklets_sha256 = sha256_file(tracklets_path)
    purity_audit = load_json(purity_audit_path)
    adjacent_audit = load_json(adjacent_audit_path)
    impure_tracks = _load_impure_tracks(
        purity_audit,
        grouped,
        tracklets_sha256,
    )
    adjacent_by_track = _load_adjacent_cases(adjacent_audit, tracklets_sha256)
    classifications = _classify(grouped, impure_tracks, adjacent_by_track)

    unresolved_keys = {
        row["tracklet_key"]
        for row in classifications
        if row["status"] == "unresolved_distributed_identity_drift"
    }
    unresolved_rows = []
    for key in sorted(unresolved_keys):
        for source_row in grouped[key]:
            row = dict(source_row)
            row["source_track_atom_id"] = key
            row["tracklet_key"] = None
            row["track_atom_id"] = None
            row["identity_eligible"] = False
            row["purity_review_eligible"] = False
            row["training_allowed"] = False
            row["identity_assignment_status"] = "unknown_transition"
            row["transition_status"] = "unknown_transition"
            row["unresolved_reason"] = CONFLICT_REASON
            unresolved_rows.append(row)

    summary = {
        "impure_tracks": len(classifications),
        "unresolved_distributed_conflicts": len(unresolved_keys),
        "boundary_localizable_tracks": sum(
            row["status"] == "boundary_localizable" for row in classifications
        ),
        "boundary_uncertain_tracks": sum(
            row["status"] == "boundary_uncertain" for row in classifications
        ),
        "unresolved_observations": len(unresolved_rows),
        "dropped_observations": 0,
        "detector_boundary_recall": None,
    }
    output.mkdir(parents=True, exist_ok=True)
    unresolved_path = output / "unresolved_impure_tracklets.jsonl"
    unresolved_path.write_text(
        "".join(
            json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n"
            for row in unresolved_rows
        ),
        encoding="utf-8",
    )
    report = {
        "schema_version": 1,
        "advisory_only": True,
        "identity_eligible": False,
        "training_allowed": False,
        "production_change_allowed": False,
        "policy": (
            "whole-track impurity overrides an all-same adjacent chain for purity "
            "safety; without a defensible cut the entire segment remains unknown"
        ),
        "summary": summary,
        "tracks": classifications,
        "inputs": {
            "tracklets": {
                "path": str(tracklets_path),
                "sha256": tracklets_sha256,
            },
            "purity_audit": {
                "path": str(purity_audit_path),
                "sha256": sha256_file(purity_audit_path),
            },
            "adjacent_audit": {
                "path": str(adjacent_audit_path),
                "sha256": sha256_file(adjacent_audit_path),
            },
        },
    }
    report_path = output / "conflict_resolution.json"
    report_path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    manifest = {
        "schema_version": 1,
        "advisory_only": True,
        "identity_eligible": False,
        "training_allowed": False,
        "summary": summary,
        "outputs": {
            "conflict_resolution.json": sha256_file(report_path),
            "unresolved_impure_tracklets.jsonl": sha256_file(unresolved_path),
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
    parser.add_argument("--purity-audit", required=True, type=Path)
    parser.add_argument("--adjacent-audit", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    manifest = build_conflict_audit(
        args.tracklets,
        args.purity_audit,
        args.adjacent_audit,
        args.output,
    )
    print(json.dumps(manifest["summary"], sort_keys=True), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
