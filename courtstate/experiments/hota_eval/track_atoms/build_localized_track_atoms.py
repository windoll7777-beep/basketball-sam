"""Split localized impure raw tracks into purity-review atom candidates.

Confirmed-different and uncertain boundary cases both split.  Rows inside the
stable-anchor protection band become unknown transitions and are never assigned
to either side.  The derived atoms remain identity-unassigned and ineligible
for training until whole-atom purity review succeeds.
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

SPLIT_LABELS = {"different_identity", "uncertain"}


def load_json(path: Path) -> dict:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"JSON root must be an object: {path}")
    return payload


def split_cases(localization_report: dict) -> dict[str, list[dict]]:
    if localization_report.get("provisional_single_review") is not True:
        raise ValueError("localization report must be a provisional single review")
    cases = localization_report.get("cases")
    if not isinstance(cases, list):
        raise ValueError("localization report must contain cases")
    grouped: dict[str, list[dict]] = defaultdict(list)
    for case in cases:
        if case.get("label") not in SPLIT_LABELS:
            continue
        tracklet_key = str(case.get("tracklet_key", ""))
        left_anchor = int(case["left_anchor"])
        right_anchor = int(case["right_anchor"])
        if not tracklet_key or right_anchor <= left_anchor:
            raise ValueError("invalid localization split case")
        grouped[tracklet_key].append(
            {
                "review_id": case["review_id"],
                "label": case["label"],
                "left_anchor": left_anchor,
                "right_anchor": right_anchor,
                "event_kind": case["event_kind"],
            }
        )
    if not grouped:
        raise ValueError("localization report has no different/uncertain split cases")
    for tracklet_key, boundaries in grouped.items():
        boundaries.sort(key=lambda row: (row["left_anchor"], row["right_anchor"]))
        for left, right in zip(boundaries, boundaries[1:]):
            if right["left_anchor"] < left["right_anchor"]:
                raise ValueError(
                    f"overlapping localization protection bands: {tracklet_key}"
                )
    return dict(grouped)


def group_source_rows(
    rows: list[dict], frame_start: int, frame_end: int
) -> dict[str, list[dict]]:
    grouped: dict[str, list[dict]] = defaultdict(list)
    seen = set()
    for row in rows:
        frame_idx = frame_of(row)
        if frame_idx < frame_start or frame_idx > frame_end:
            continue
        key = tracklet_key_of(row)
        identity = (key, frame_idx)
        if identity in seen:
            raise ValueError(f"duplicate source track observation: {key} {frame_idx}")
        seen.add(identity)
        grouped[key].append(row)
    for track_rows in grouped.values():
        track_rows.sort(key=frame_of)
    return dict(grouped)


def atom_key(source_tracklet_key: str, atom_index: int, boundaries: list[dict]) -> str:
    provenance = json.dumps(
        {
            "source_tracklet_key": source_tracklet_key,
            "atom_index": atom_index,
            "boundaries": boundaries,
        },
        sort_keys=True,
        separators=(",", ":"),
    )
    return "localized-atom-" + hashlib.sha256(provenance.encode()).hexdigest()[:16]


def split_track(
    source_tracklet_key: str, rows: list[dict], boundaries: list[dict]
) -> tuple[list[list[dict]], list[dict]]:
    atoms: list[list[dict]] = [[] for _ in range(len(boundaries) + 1)]
    transitions = []
    for row in rows:
        frame_idx = frame_of(row)
        transition = next(
            (
                boundary
                for boundary in boundaries
                if boundary["left_anchor"] < frame_idx < boundary["right_anchor"]
            ),
            None,
        )
        if transition is not None:
            transitions.append(
                {
                    **row,
                    "source_tracklet_key": source_tracklet_key,
                    "tracklet_key": None,
                    "track_atom_id": None,
                    "identity_eligible": False,
                    "transition_status": "unknown_transition",
                    "boundary_review_id": transition["review_id"],
                    "boundary_label": transition["label"],
                }
            )
            continue
        atom_index = sum(
            frame_idx >= boundary["right_anchor"] for boundary in boundaries
        )
        atoms[atom_index].append(row)
    return atoms, transitions


def build_atoms(
    tracklets_path: Path,
    localization_report_path: Path,
    output: Path,
    frame_start: int,
    frame_end: int,
    min_review_observations: int = 2,
) -> dict:
    if frame_end < frame_start:
        raise ValueError("frame_end must follow frame_start")
    if min_review_observations < 2:
        raise ValueError("min_review_observations must be at least 2")
    boundaries_by_track = split_cases(load_json(localization_report_path))
    source = group_source_rows(load_rows(tracklets_path), frame_start, frame_end)

    derived_rows = []
    transition_rows = []
    atoms_manifest = []
    for source_key, boundaries in sorted(boundaries_by_track.items()):
        rows = source.get(source_key)
        if not rows:
            raise ValueError(f"localized track is absent from source rows: {source_key}")
        atoms, transitions = split_track(source_key, rows, boundaries)
        transition_rows.extend(transitions)
        for atom_index, atom_rows in enumerate(atoms):
            if not atom_rows:
                raise ValueError(f"localization produced an empty atom: {source_key}")
            key = atom_key(source_key, atom_index, boundaries)
            review_eligible = len(atom_rows) >= min_review_observations
            atoms_manifest.append(
                {
                    "track_atom_id": key,
                    "source_tracklet_key": source_key,
                    "atom_index": atom_index,
                    "observation_count": len(atom_rows),
                    "first_frame": frame_of(atom_rows[0]),
                    "last_frame": frame_of(atom_rows[-1]),
                    "purity_review_eligible": review_eligible,
                    "identity_eligible": False,
                }
            )
            for row in atom_rows:
                derived_rows.append(
                    {
                        **row,
                        "source_tracklet_key": source_key,
                        "tracklet_key": key,
                        "track_atom_id": key,
                        "identity_eligible": False,
                        "purity_review_eligible": review_eligible,
                    }
                )

    output.mkdir(parents=True, exist_ok=True)
    derived_path = output / "localized_atom_tracklets.jsonl"
    transitions_path = output / "unknown_transitions.jsonl"
    derived_path.write_text(
        "".join(
            json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n"
            for row in derived_rows
        ),
        encoding="utf-8",
    )
    transitions_path.write_text(
        "".join(
            json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n"
            for row in transition_rows
        ),
        encoding="utf-8",
    )
    manifest = {
        "schema_version": 1,
        "advisory_only": True,
        "identity_eligible": False,
        "training_allowed": False,
        "purpose": "localized impure-track atom candidates for purity review",
        "policy": (
            "different and uncertain both split; protection-band rows remain "
            "unknown_transition and are assigned to neither atom"
        ),
        "frame_window": {"start": frame_start, "end": frame_end},
        "min_review_observations": min_review_observations,
        "summary": {
            "source_tracks": len(boundaries_by_track),
            "split_boundaries": sum(len(rows) for rows in boundaries_by_track.values()),
            "derived_atoms": len(atoms_manifest),
            "purity_review_eligible_atoms": sum(
                row["purity_review_eligible"] for row in atoms_manifest
            ),
            "derived_observations": len(derived_rows),
            "unknown_transition_observations": len(transition_rows),
        },
        "atoms": atoms_manifest,
        "inputs": {
            "tracklets": {
                "path": str(tracklets_path),
                "sha256": sha256_file(tracklets_path),
            },
            "localization_report": {
                "path": str(localization_report_path),
                "sha256": sha256_file(localization_report_path),
            },
        },
        "outputs": {
            "localized_atom_tracklets.jsonl": sha256_file(derived_path),
            "unknown_transitions.jsonl": sha256_file(transitions_path),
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
    parser.add_argument("--localization-report", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--frame-start", required=True, type=int)
    parser.add_argument("--frame-end", required=True, type=int)
    parser.add_argument("--min-review-observations", type=int, default=2)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    manifest = build_atoms(
        args.tracklets,
        args.localization_report,
        args.output,
        args.frame_start,
        args.frame_end,
        args.min_review_observations,
    )
    print(json.dumps(manifest["summary"], sort_keys=True), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
