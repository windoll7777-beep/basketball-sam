"""Derive a team-annotated advisory copy of a reviewed component result.

The production chain emits per-observation team assignments
(``tracks_team.jsonl``) that never reach the frozen track-atom review chain.
This script joins them onto ``component_tracklets.jsonl`` as ``source_team``
provenance so the simultaneous-component benchmark can gate same-team hard
negatives.  The derived copy stays advisory-only: identity eligibility and
training permission are unchanged, and the frozen source is never modified.
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

from bisect_impure_track_atoms import load_json
from build_component_temporal_kpr_audit import _validate_component_result
from build_temporal_identity_benchmark import write_json, write_jsonl
from detect_contiguous_track_drift import load_rows
from detect_track_atom_boundaries import sha256_file

TEAM_VALUES = {"A", "B"}


def _team_assignments(tracks_team_path: Path) -> dict[tuple[int, int, int], str]:
    assignments: dict[tuple[int, int, int], str] = {}
    for row in load_rows(tracks_team_path):
        team = row.get("team")
        if team not in TEAM_VALUES:
            raise ValueError(f"tracks_team row has invalid team: {team!r}")
        key = (
            int(row["shot_id"]),
            int(row["tracklet_id"]),
            int(row["frame_idx"]),
        )
        previous = assignments.get(key)
        if previous is not None and previous != team:
            raise ValueError(f"conflicting team assignments for {key}")
        assignments[key] = team
    if not assignments:
        raise ValueError("tracks_team has no usable assignments")
    return assignments


def backfill_source_team(
    *,
    competition: str,
    component_result: Path,
    tracks_team: Path,
    output: Path,
    review_tier: str | None = None,
) -> dict:
    if competition != "CBA":
        raise ValueError("competition must be CBA for this project")
    if output.exists():
        raise FileExistsError(f"output already exists: {output}")

    report, rows = _validate_component_result(
        component_result, require_review_tier=review_tier
    )
    manifest = load_json(component_result / "manifest.json")
    assignments = _team_assignments(tracks_team)

    backfilled = []
    for row in rows:
        key = (
            int(row["shot_id"]),
            int(row["tracklet_id"]),
            int(row["frame_idx"]),
        )
        team = assignments.get(key)
        if team is None:
            raise ValueError(f"no team assignment for observation {key}")
        backfilled.append({**row, "source_team": team})

    output.mkdir(parents=True)
    rows_output = output / "component_tracklets.jsonl"
    report_output = output / "identity_components.json"
    write_jsonl(rows_output, backfilled)
    shutil.copyfile(component_result / "identity_components.json", report_output)

    derived_manifest = {
        "advisory_only": True,
        "competition": competition,
        "derived_from": {
            "backfill_key": "(shot_id, tracklet_id, frame_idx)",
            "note": (
                "derived team-annotated copy for simultaneous-component "
                "benchmark only; frozen review/Gold chain untouched"
            ),
            "source_manifest": {
                "path": str(component_result / "manifest.json"),
                "sha256": sha256_file(component_result / "manifest.json"),
            },
            "team_evidence_source": {
                "path": str(tracks_team),
                "sha256": sha256_file(tracks_team),
            },
        },
        "identity_eligible": False,
        "outputs": {
            "component_tracklets.jsonl": sha256_file(rows_output),
            "identity_components.json": sha256_file(report_output),
        },
        "schema_version": 1,
        "summary": manifest["summary"],
        "training_allowed": False,
    }
    if review_tier is not None:
        derived_manifest["gold_eligible"] = True
        derived_manifest["provisional_single_review"] = False
        derived_manifest["review_tier"] = review_tier
    else:
        derived_manifest["provisional_single_review"] = True
    write_json(output / "manifest.json", derived_manifest)
    return derived_manifest


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--competition", choices=("CBA",), required=True)
    parser.add_argument("--component-result", required=True, type=Path)
    parser.add_argument("--tracks-team", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--review-tier", choices=("independent_dual_review",))
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        manifest = backfill_source_team(
            competition=args.competition,
            component_result=args.component_result,
            tracks_team=args.tracks_team,
            output=args.output,
            review_tier=args.review_tier,
        )
    except (
        FileExistsError,
        FileNotFoundError,
        KeyError,
        RuntimeError,
        TypeError,
        ValueError,
        json.JSONDecodeError,
    ) as exc:
        print(str(exc), file=sys.stderr)
        return 2
    print(json.dumps({"outputs": manifest["outputs"]}, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
