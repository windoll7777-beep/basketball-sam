"""Bisect provisionally impure atoms into shorter purity-review segments.

This is a coarse-to-fine localization step, not an identity decision.  Only
atoms labelled ``impure_track`` are bisected.  Pure atoms are retained by
provenance, uncertain atoms stay unknown, and no observation is discarded at
an unreviewed midpoint.  Every child remains identity-ineligible until its own
whole-segment purity review succeeds.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import defaultdict
from pathlib import Path

from detect_contiguous_track_drift import load_rows, tracklet_key_of
from detect_track_atom_boundaries import frame_of, sha256_file

PURITY_LABELS = {"pure_track", "impure_track", "uncertain"}


def load_json(path: Path) -> dict:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"JSON root must be an object: {path}")
    return payload


def group_rows(rows: list[dict]) -> dict[str, list[dict]]:
    grouped: dict[str, list[dict]] = defaultdict(list)
    seen: set[tuple[str, int]] = set()
    for row in rows:
        key = tracklet_key_of(row)
        frame_idx = frame_of(row)
        identity = (key, frame_idx)
        if identity in seen:
            raise ValueError(f"duplicate atom observation: {key} frame {frame_idx}")
        seen.add(identity)
        grouped[key].append(row)
    for atom_rows in grouped.values():
        atom_rows.sort(key=frame_of)
    return dict(grouped)


def _validate_source_manifest(manifest_path: Path, tracklets_path: Path) -> dict:
    manifest = load_json(manifest_path)
    if manifest.get("identity_eligible") is not False:
        raise ValueError("source manifest must keep atoms identity-ineligible")
    if manifest.get("training_allowed") is not False:
        raise ValueError("source manifest must forbid training")
    tracklets_sha256 = sha256_file(tracklets_path)
    outputs = manifest.get("outputs")
    if not isinstance(outputs, dict) or tracklets_sha256 not in outputs.values():
        raise ValueError("source manifest is not bound to the atom tracklets")
    return manifest


def _audit_labels(
    audit_path: Path, tracklets_path: Path, grouped: dict[str, list[dict]]
) -> tuple[dict, dict[str, dict], dict]:
    audit = load_json(audit_path)
    if audit.get("provisional_single_review") is not True:
        raise ValueError("purity audit must be a provisional single review")
    if audit.get("training_allowed") is not False:
        raise ValueError("purity audit must forbid training")

    package_input = audit.get("inputs", {}).get("package_manifest", {})
    package_path_value = package_input.get("path")
    package_sha256 = package_input.get("sha256")
    if not isinstance(package_path_value, str) or not package_path_value:
        raise ValueError("purity audit is missing its review-package manifest path")
    package_path = Path(package_path_value)
    if not package_path.is_file() or sha256_file(package_path) != package_sha256:
        raise ValueError("purity audit review-package manifest checksum mismatch")
    package_manifest = load_json(package_path)
    expected_tracklets = package_manifest.get("inputs", {}).get("tracklets", {})
    if expected_tracklets.get("sha256") != sha256_file(tracklets_path):
        raise ValueError("purity audit is not bound to the supplied atom tracklets")

    tracks = audit.get("tracks")
    if not isinstance(tracks, list):
        raise ValueError("purity audit must contain tracks")
    indexed: dict[str, dict] = {}
    for track in tracks:
        key = str(track.get("tracklet_key", ""))
        label = track.get("label")
        if not key or key in indexed:
            raise ValueError(f"invalid or duplicate purity-audit atom: {key}")
        if label not in PURITY_LABELS:
            raise ValueError(f"unsupported purity label for {key}: {label}")
        if int(track.get("observation_count", -1)) != len(grouped.get(key, [])):
            raise ValueError(f"purity-audit observation count mismatch for {key}")
        indexed[key] = track
    if set(indexed) != set(grouped):
        missing = sorted(set(grouped) - set(indexed))
        extra = sorted(set(indexed) - set(grouped))
        raise ValueError(f"purity-audit coverage mismatch: missing={missing}, extra={extra}")
    return audit, indexed, package_manifest


def child_key(
    parent_key: str,
    side: str,
    rows: list[dict],
    source_sha256: str,
    audit_sha256: str,
) -> str:
    payload = {
        "parent_track_atom_id": parent_key,
        "side": side,
        "frames": [frame_of(row) for row in rows],
        "source_sha256": source_sha256,
        "purity_audit_sha256": audit_sha256,
    }
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
    return "purity-segment-" + hashlib.sha256(encoded).hexdigest()[:16]


def bisect_rows(
    parent_key: str,
    rows: list[dict],
    source_sha256: str,
    audit_sha256: str,
    min_child_observations: int,
) -> list[tuple[str, list[dict]]]:
    if len(rows) < 2 * min_child_observations:
        return []
    split_index = len(rows) // 2
    partitions = (("left", rows[:split_index]), ("right", rows[split_index:]))
    children = []
    for side, child_rows in partitions:
        key = child_key(parent_key, side, child_rows, source_sha256, audit_sha256)
        children.append((key, child_rows))
    return children


def build_bisection(
    tracklets_path: Path,
    source_manifest_path: Path,
    purity_audit_path: Path,
    output: Path,
    min_child_observations: int = 2,
) -> dict:
    if min_child_observations < 2:
        raise ValueError("min_child_observations must be at least 2")
    _validate_source_manifest(source_manifest_path, tracklets_path)
    grouped = group_rows(load_rows(tracklets_path))
    audit, labels, package_manifest = _audit_labels(
        purity_audit_path, tracklets_path, grouped
    )
    source_sha256 = sha256_file(tracklets_path)
    audit_sha256 = sha256_file(purity_audit_path)

    child_rows: list[dict] = []
    child_manifest: list[dict] = []
    parent_manifest: list[dict] = []
    unresolved: list[dict] = []
    retained_pure = []
    held_uncertain = []

    for parent_key, rows in sorted(grouped.items()):
        label = labels[parent_key]["label"]
        if label == "pure_track":
            retained_pure.append(parent_key)
            continue
        if label == "uncertain":
            held_uncertain.append(parent_key)
            continue

        children = bisect_rows(
            parent_key,
            rows,
            source_sha256,
            audit_sha256,
            min_child_observations,
        )
        if not children:
            unresolved.append(
                {
                    "parent_track_atom_id": parent_key,
                    "observation_count": len(rows),
                    "first_frame": frame_of(rows[0]),
                    "last_frame": frame_of(rows[-1]),
                    "reason": "too_short_for_lossless_bisection",
                }
            )
            continue

        parent_entry = {
            "parent_track_atom_id": parent_key,
            "source_tracklet_key": rows[0].get("source_tracklet_key"),
            "observation_count": len(rows),
            "first_frame": frame_of(rows[0]),
            "last_frame": frame_of(rows[-1]),
            "children": [],
        }
        for side, (key, segment_rows) in zip(("left", "right"), children):
            entry = {
                "track_atom_id": key,
                "parent_track_atom_id": parent_key,
                "source_tracklet_key": rows[0].get("source_tracklet_key"),
                "side": side,
                "observation_count": len(segment_rows),
                "first_frame": frame_of(segment_rows[0]),
                "last_frame": frame_of(segment_rows[-1]),
                "purity_review_eligible": True,
                "identity_eligible": False,
            }
            child_manifest.append(entry)
            parent_entry["children"].append(entry)
            for row in segment_rows:
                child_rows.append(
                    {
                        **row,
                        "parent_track_atom_id": parent_key,
                        "tracklet_key": key,
                        "track_atom_id": key,
                        "identity_eligible": False,
                        "purity_review_eligible": True,
                    }
                )
        parent_manifest.append(parent_entry)

    output.mkdir(parents=True, exist_ok=True)
    tracklets_output = output / "purity_bisection_tracklets.jsonl"
    tracklets_output.write_text(
        "".join(
            json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n"
            for row in child_rows
        ),
        encoding="utf-8",
    )
    unresolved_output = output / "unresolved_impure_atoms.jsonl"
    unresolved_output.write_text(
        "".join(
            json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n"
            for row in unresolved
        ),
        encoding="utf-8",
    )
    manifest = {
        "schema_version": 1,
        "advisory_only": True,
        "identity_eligible": False,
        "training_allowed": False,
        "purpose": "lossless purity-guided bisection of provisionally impure atoms",
        "policy": (
            "only impure atoms are bisected; midpoint observations are not dropped; "
            "pure parents are retained by provenance; uncertain parents remain unknown; "
            "all children require independent whole-segment purity review"
        ),
        "min_child_observations": min_child_observations,
        "summary": {
            "source_atoms": len(grouped),
            "retained_pure_atoms": len(retained_pure),
            "held_uncertain_atoms": len(held_uncertain),
            "impure_atoms": sum(
                row["label"] == "impure_track" for row in labels.values()
            ),
            "bisected_impure_atoms": len(parent_manifest),
            "unresolved_short_impure_atoms": len(unresolved),
            "child_atoms": len(child_manifest),
            "child_observations": len(child_rows),
            "dropped_observations": 0,
        },
        "retained_pure_track_atom_ids": retained_pure,
        "held_uncertain_track_atom_ids": held_uncertain,
        "parents": parent_manifest,
        "children": child_manifest,
        "inputs": {
            "tracklets": {"path": str(tracklets_path), "sha256": source_sha256},
            "source_manifest": {
                "path": str(source_manifest_path),
                "sha256": sha256_file(source_manifest_path),
            },
            "purity_audit": {
                "path": str(purity_audit_path),
                "sha256": audit_sha256,
            },
            "review_package_manifest": {
                "path": audit["inputs"]["package_manifest"]["path"],
                "sha256": sha256_file(
                    Path(audit["inputs"]["package_manifest"]["path"])
                ),
                "binding_sha256": package_manifest.get("binding_sha256"),
            },
        },
        "outputs": {
            "purity_bisection_tracklets.jsonl": sha256_file(tracklets_output),
            "unresolved_impure_atoms.jsonl": sha256_file(unresolved_output),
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
    parser.add_argument("--source-manifest", required=True, type=Path)
    parser.add_argument("--purity-audit", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--min-child-observations", type=int, default=2)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    manifest = build_bisection(
        args.tracklets,
        args.source_manifest,
        args.purity_audit,
        args.output,
        args.min_child_observations,
    )
    print(json.dumps(manifest["summary"], sort_keys=True), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
