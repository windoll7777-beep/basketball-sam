"""Enumerate every adjacent observation pair in very short impure atoms.

This is the terminal step of label-informed coarse-to-fine localization.  It
does not use detector scores and cannot measure detector recall.  Pure atoms
are excluded, uncertain atoms remain unknown, and every pair from each impure
atom is written to a checksum-bound blind-review selection ledger.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from bisect_impure_track_atoms import (
    audit_labels,
    group_rows,
    validate_source_manifest,
)
from detect_contiguous_track_drift import load_rows
from detect_track_atom_boundaries import frame_of, sha256_file

REVIEW_MODE = "impure_track_adjacent_boundary_localization"
LOCALIZATION_REASON = "exhaustive_adjacent_pair_on_owner_marked_impure_track"


def adjacent_event(tracklet_key: str, left: dict, right: dict) -> dict:
    left_frame = frame_of(left)
    right_frame = frame_of(right)
    if right_frame <= left_frame:
        raise ValueError(f"non-increasing atom observations for {tracklet_key}")
    common = {
        "tracklet_key": tracklet_key,
        "boundary_pair": True,
        "source_detector": "exhaustive_adjacent",
        "localization_reason": LOCALIZATION_REASON,
    }
    if right_frame == left_frame + 1:
        return {
            **common,
            "split_after_frame": left_frame,
            "left_stable_frame": left_frame,
            "right_stable_frame": right_frame,
        }
    return {
        **common,
        "left_frame": left_frame,
        "right_frame": right_frame,
    }


def build_selection(
    tracklets_path: Path,
    source_manifest_path: Path,
    purity_audit_path: Path,
    output: Path,
) -> dict:
    validate_source_manifest(source_manifest_path, tracklets_path)
    grouped = group_rows(load_rows(tracklets_path))
    audit, labels, package_manifest = audit_labels(
        purity_audit_path, tracklets_path, grouped
    )

    impure_keys = sorted(
        key for key, row in labels.items() if row["label"] == "impure_track"
    )
    if not impure_keys:
        raise ValueError("purity audit has no impure atoms for adjacent localization")
    events = []
    unresolved = []
    for key in impure_keys:
        rows = grouped[key]
        if len(rows) < 2:
            unresolved.append(key)
            continue
        events.extend(
            adjacent_event(key, left, right)
            for left, right in zip(rows, rows[1:])
        )

    report = {
        "schema_version": 1,
        "advisory_only": True,
        "label_informed_selection": True,
        "held_out_evaluation": False,
        "review_mode": REVIEW_MODE,
        "purpose": (
            "exhaustive adjacent-pair localization inside owner-marked short "
            "impure atoms"
        ),
        "policy": (
            "different localizes one observed identity transition; uncertain remains "
            "unknown; exhaustive pairs do not measure detector recall"
        ),
        "summary": {
            "impure_tracks": len(impure_keys),
            "selected_adjacent_pairs": len(events),
            "tracks_with_adjacent_pairs": len(impure_keys) - len(unresolved),
            "unresolved_impure_tracks": len(unresolved),
        },
        "impure_track_keys": impure_keys,
        "unresolved_impure_track_keys": unresolved,
        "events": events,
        "inputs": {
            "tracklets": {
                "path": str(tracklets_path),
                "sha256": sha256_file(tracklets_path),
            },
            "source_manifest": {
                "path": str(source_manifest_path),
                "sha256": sha256_file(source_manifest_path),
            },
            "purity_audit": {
                "path": str(purity_audit_path),
                "sha256": sha256_file(purity_audit_path),
            },
            "purity_review_binding_sha256": package_manifest.get("binding_sha256"),
            "purity_audit_submission_sha256": audit.get("inputs", {})
            .get("decisions", {})
            .get("sha256"),
        },
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return report


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tracklets", required=True, type=Path)
    parser.add_argument("--source-manifest", required=True, type=Path)
    parser.add_argument("--purity-audit", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    report = build_selection(
        args.tracklets,
        args.source_manifest,
        args.purity_audit,
        args.output,
    )
    print(json.dumps(report["summary"], sort_keys=True), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
