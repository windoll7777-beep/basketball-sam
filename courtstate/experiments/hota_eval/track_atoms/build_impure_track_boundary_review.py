"""Select detector candidates on owner-marked impure raw tracks for localization.

This is a label-informed adjudication queue, not a held-out detector evaluation.
It only asks whether an existing frozen candidate explains a whole-track
integrity conflict.  Impure tracks without any candidate remain explicitly
unresolved and require a separate coarse localization pass.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

from detect_track_atom_boundaries import sha256_file


def load_json(path: Path) -> dict:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"JSON root must be an object: {path}")
    return payload


def impure_track_keys(integrity_report: dict) -> list[str]:
    if integrity_report.get("provisional_single_review") is not True:
        raise ValueError("integrity report must be a provisional single review")
    tracks = integrity_report.get("tracks")
    if not isinstance(tracks, list):
        raise ValueError("integrity report must contain tracks")
    keys = []
    seen = set()
    for row in tracks:
        if row.get("label") != "impure_track":
            continue
        key = str(row.get("tracklet_key", ""))
        if not key or key in seen:
            raise ValueError(f"invalid or duplicate impure track key: {key!r}")
        seen.add(key)
        keys.append(key)
    if not keys:
        raise ValueError("integrity report has no impure tracks to localize")
    return sorted(keys)


def select_candidates(
    integrity_report: dict, gap_report: dict, continuous_report: dict
) -> dict:
    impure = impure_track_keys(integrity_report)
    impure_set = set(impure)
    gap_events = gap_report.get("events")
    continuous_candidates = continuous_report.get("candidates")
    if not isinstance(gap_events, list) or not isinstance(continuous_candidates, list):
        raise ValueError("prediction reports have invalid event arrays")

    selected = []
    for event in gap_events:
        if (
            event.get("boundary_candidate") is True
            and str(event.get("tracklet_key")) in impure_set
        ):
            selected.append(
                {
                    **event,
                    "source_detector": "gap",
                    "localization_reason": "candidate_on_owner_marked_impure_track",
                }
            )
    for event in continuous_candidates:
        if event.get("boundary_candidate") is not True:
            raise ValueError("continuous report contains an unmarked candidate")
        if str(event.get("tracklet_key")) in impure_set:
            selected.append(
                {
                    **event,
                    "source_detector": "continuous",
                    "localization_reason": "candidate_on_owner_marked_impure_track",
                }
            )

    def event_identity(event: dict) -> tuple:
        key = str(event["tracklet_key"])
        if "split_after_frame" in event:
            return "continuous", key, int(event["split_after_frame"])
        return "gap", key, int(event["left_frame"]), int(event["right_frame"])

    identities = [event_identity(event) for event in selected]
    if len(identities) != len(set(identities)):
        raise ValueError("duplicate selected boundary candidate")
    selected.sort(key=event_identity)
    counts = Counter(str(event["tracklet_key"]) for event in selected)
    unresolved = [key for key in impure if counts[key] == 0]
    return {
        "schema_version": 1,
        "advisory_only": True,
        "label_informed_selection": True,
        "held_out_evaluation": False,
        "review_mode": "impure_track_candidate_boundary_localization",
        "purpose": (
            "focused adjudication of frozen detector candidates on owner-marked "
            "impure raw tracks"
        ),
        "policy": (
            "a reviewed different candidate only localizes one possible boundary; "
            "resulting track atoms still require purity review"
        ),
        "summary": {
            "impure_tracks": len(impure),
            "selected_candidates": len(selected),
            "tracks_with_candidates": len(impure) - len(unresolved),
            "unresolved_impure_tracks": len(unresolved),
        },
        "impure_track_keys": impure,
        "unresolved_impure_track_keys": unresolved,
        "events": selected,
    }


def build_selection(
    integrity_report_path: Path,
    gap_path: Path,
    continuous_path: Path,
    output: Path,
) -> dict:
    report = select_candidates(
        load_json(integrity_report_path), load_json(gap_path), load_json(continuous_path)
    )
    report["inputs"] = {
        "integrity_report": {
            "path": str(integrity_report_path),
            "sha256": sha256_file(integrity_report_path),
        },
        "gap_predictions": {"path": str(gap_path), "sha256": sha256_file(gap_path)},
        "continuous_predictions": {
            "path": str(continuous_path),
            "sha256": sha256_file(continuous_path),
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
    parser.add_argument("--integrity-report", required=True, type=Path)
    parser.add_argument("--gap-predictions", required=True, type=Path)
    parser.add_argument("--continuous-predictions", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    report = build_selection(
        args.integrity_report,
        args.gap_predictions,
        args.continuous_predictions,
        args.output,
    )
    print(json.dumps(report["summary"], sort_keys=True), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
