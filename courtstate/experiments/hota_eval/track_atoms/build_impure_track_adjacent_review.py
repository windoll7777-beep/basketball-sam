"""Enumerate every adjacent observation pair in very short impure atoms.

This is the terminal step of label-informed coarse-to-fine localization.  It
does not use detector scores and cannot measure detector recall.  Pure atoms
are excluded, uncertain atoms remain unknown, and every pair from each impure
atom is written to a checksum-bound blind-review selection ledger.  An
optional bisection manifest narrows the selection to its checksum-bound
``unresolved_impure_atoms.jsonl`` scope so already-bisected impure parents are
not reviewed again.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from bisect_impure_track_atoms import (
    audit_labels,
    group_rows,
    load_json,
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


def unresolved_scope(
    bisection_manifest_path: Path,
    tracklets_path: Path,
    source_manifest_path: Path,
    purity_audit_path: Path,
    grouped: dict[str, list[dict]],
    labels: dict[str, dict],
) -> tuple[list[str], Path]:
    manifest = load_json(bisection_manifest_path)
    if manifest.get("advisory_only") is not True:
        raise ValueError("unresolved bisection manifest must be advisory-only")
    if manifest.get("identity_eligible") is not False:
        raise ValueError("unresolved bisection manifest must forbid identity eligibility")
    if manifest.get("training_allowed") is not False:
        raise ValueError("unresolved bisection manifest must forbid training")

    inputs = manifest.get("inputs")
    if not isinstance(inputs, dict):
        raise ValueError("unresolved bisection manifest is missing inputs")
    expected_inputs = {
        "tracklets": (tracklets_path, sha256_file(tracklets_path)),
        "source_manifest": (
            source_manifest_path,
            sha256_file(source_manifest_path),
        ),
        "purity_audit": (purity_audit_path, sha256_file(purity_audit_path)),
    }
    for name, (_, expected_sha256) in expected_inputs.items():
        record = inputs.get(name)
        if not isinstance(record, dict) or record.get("sha256") != expected_sha256:
            raise ValueError(
                f"unresolved bisection manifest {name} checksum mismatch"
            )

    unresolved_path = bisection_manifest_path.parent / "unresolved_impure_atoms.jsonl"
    outputs = manifest.get("outputs")
    if (
        not unresolved_path.is_file()
        or not isinstance(outputs, dict)
        or outputs.get("unresolved_impure_atoms.jsonl")
        != sha256_file(unresolved_path)
    ):
        raise ValueError("unresolved impure ledger checksum mismatch")

    unresolved_rows = load_rows(unresolved_path)
    summary = manifest.get("summary")
    if not isinstance(summary, dict):
        raise ValueError("unresolved bisection manifest is missing summary")
    if summary.get("dropped_observations") != 0:
        raise ValueError("unresolved bisection manifest must drop zero observations")
    if summary.get("unresolved_short_impure_atoms") != len(unresolved_rows):
        raise ValueError("unresolved impure ledger count mismatch")

    target_keys: list[str] = []
    seen: set[str] = set()
    for row in unresolved_rows:
        if not isinstance(row, dict):
            raise ValueError("unresolved impure ledger rows must be objects")
        key = str(row.get("parent_track_atom_id", ""))
        if not key or key in seen:
            raise ValueError(f"invalid or duplicate unresolved impure atom: {key}")
        seen.add(key)
        atom_rows = grouped.get(key)
        if atom_rows is None or labels.get(key, {}).get("label") != "impure_track":
            raise ValueError(f"unresolved scope contains non-impure atom: {key}")
        if row.get("reason") != "too_short_for_lossless_bisection":
            raise ValueError(f"unsupported unresolved reason for {key}")
        expected = {
            "observation_count": len(atom_rows),
            "first_frame": frame_of(atom_rows[0]),
            "last_frame": frame_of(atom_rows[-1]),
        }
        if any(row.get(name) != value for name, value in expected.items()):
            raise ValueError(f"unresolved impure atom metadata mismatch for {key}")
        target_keys.append(key)

    parents = manifest.get("parents")
    if not isinstance(parents, list):
        raise ValueError("unresolved bisection manifest is missing parents")
    if any(not isinstance(row, dict) for row in parents):
        raise ValueError("unresolved bisection parents must be objects")
    bisected_keys = [str(row.get("parent_track_atom_id", "")) for row in parents]
    if any(not key for key in bisected_keys) or len(set(bisected_keys)) != len(
        bisected_keys
    ):
        raise ValueError("invalid or duplicate bisected impure parent")
    if set(bisected_keys) & seen:
        raise ValueError("impure atom cannot be both bisected and unresolved")
    impure_keys = {
        key for key, row in labels.items() if row["label"] == "impure_track"
    }
    if set(bisected_keys) | seen != impure_keys:
        raise ValueError("unresolved bisection impure coverage mismatch")
    if any(labels.get(key, {}).get("label") != "impure_track" for key in bisected_keys):
        raise ValueError("bisection parents must all be impure atoms")
    expected_summary = {
        "impure_atoms": len(impure_keys),
        "bisected_impure_atoms": len(bisected_keys),
        "unresolved_short_impure_atoms": len(target_keys),
    }
    if any(summary.get(name) != value for name, value in expected_summary.items()):
        raise ValueError("unresolved bisection summary mismatch")
    if not target_keys:
        raise ValueError("unresolved bisection scope is empty")
    return sorted(target_keys), unresolved_path


def build_selection(
    tracklets_path: Path,
    source_manifest_path: Path,
    purity_audit_path: Path,
    output: Path,
    unresolved_bisection_manifest_path: Path | None = None,
) -> dict:
    validate_source_manifest(source_manifest_path, tracklets_path)
    grouped = group_rows(load_rows(tracklets_path))
    audit, labels, package_manifest = audit_labels(
        purity_audit_path, tracklets_path, grouped
    )

    unresolved_path = None
    if unresolved_bisection_manifest_path is None:
        impure_keys = sorted(
            key for key, row in labels.items() if row["label"] == "impure_track"
        )
    else:
        impure_keys, unresolved_path = unresolved_scope(
            unresolved_bisection_manifest_path,
            tracklets_path,
            source_manifest_path,
            purity_audit_path,
            grouped,
            labels,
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
        "terminal_unresolved_scope": unresolved_bisection_manifest_path is not None,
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
    if unresolved_bisection_manifest_path is not None:
        assert unresolved_path is not None
        report["inputs"]["unresolved_bisection_manifest"] = {
            "path": str(unresolved_bisection_manifest_path),
            "sha256": sha256_file(unresolved_bisection_manifest_path),
        }
        report["inputs"]["unresolved_impure_atoms"] = {
            "path": str(unresolved_path),
            "sha256": sha256_file(unresolved_path),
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
    parser.add_argument("--unresolved-bisection-manifest", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    report = build_selection(
        args.tracklets,
        args.source_manifest,
        args.purity_audit,
        args.output,
        args.unresolved_bisection_manifest,
    )
    print(json.dumps(report["summary"], sort_keys=True), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
