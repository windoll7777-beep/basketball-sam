"""Build focused boundary follow-ups across purity-bisection lineage.

The package covers two gaps left by lossless bisection: unreviewed boundaries
between sibling leaf segments, and direct bridges over an observation whose
two incident adjacent-pair reviews were both uncertain.  These are
label-informed human boundary pairs, never detector candidates.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

from bisect_impure_track_atoms import group_rows, load_json
from detect_contiguous_track_drift import load_rows
from detect_track_atom_boundaries import sha256_file

REVIEW_MODE = "track_atom_lineage_boundary_followup"
FOLLOWUP_REASONS = {
    "unreviewed_sibling_partition_boundary",
    "bridge_over_owner_marked_ambiguous_observation",
}
ADJACENT_LABELS = {"same_identity", "different_identity", "uncertain"}


def _event(
    tracklet_key: str,
    left_frame: int,
    right_frame: int,
    reason: str,
    **extra: object,
) -> dict:
    if reason not in FOLLOWUP_REASONS:
        raise ValueError(f"unsupported follow-up reason: {reason}")
    if right_frame <= left_frame:
        raise ValueError("follow-up right frame must follow left frame")
    common = {
        "tracklet_key": tracklet_key,
        "boundary_pair": True,
        "source_detector": "human_followup",
        "localization_reason": reason,
        **extra,
    }
    if right_frame == left_frame + 1:
        return {
            **common,
            "split_after_frame": left_frame,
            "left_stable_frame": left_frame,
            "right_stable_frame": right_frame,
        }
    return {**common, "left_frame": left_frame, "right_frame": right_frame}


def _root_leaves(root_manifest: dict, bisection_manifests: list[dict]) -> dict[str, dict]:
    atoms = root_manifest.get("atoms")
    if not isinstance(atoms, list) or not atoms:
        raise ValueError("root manifest must contain atoms")
    leaves: dict[str, dict] = {}
    roots: dict[str, str] = {}
    for atom in atoms:
        key = str(atom.get("track_atom_id", ""))
        if not key or key in leaves:
            raise ValueError(f"invalid or duplicate root atom: {key}")
        leaves[key] = dict(atom)
        roots[key] = key

    for manifest in bisection_manifests:
        if manifest.get("identity_eligible") is not False:
            raise ValueError("bisection manifest must keep identity ineligible")
        if manifest.get("training_allowed") is not False:
            raise ValueError("bisection manifest must forbid training")
        parents = manifest.get("parents")
        if not isinstance(parents, list):
            raise ValueError("bisection manifest must contain parents")
        for parent in parents:
            parent_key = str(parent.get("parent_track_atom_id", ""))
            parent_leaf = leaves.pop(parent_key, None)
            root_key = roots.get(parent_key)
            if parent_leaf is None or root_key is None:
                raise ValueError(f"bisection parent is not a current leaf: {parent_key}")
            children = parent.get("children")
            if not isinstance(children, list) or len(children) != 2:
                raise ValueError(f"bisection parent must have two children: {parent_key}")
            if sum(int(child["observation_count"]) for child in children) != int(
                parent_leaf["observation_count"]
            ):
                raise ValueError(f"bisection child coverage mismatch: {parent_key}")
            for child in children:
                child_key = str(child.get("track_atom_id", ""))
                if not child_key or child_key in roots:
                    raise ValueError(f"invalid or duplicate bisection child: {child_key}")
                leaves[child_key] = dict(child)
                roots[child_key] = root_key
    return {
        key: {**leaf, "root_track_atom_id": roots[key]}
        for key, leaf in leaves.items()
    }


def _cross_leaf_events(leaves: dict[str, dict]) -> list[dict]:
    by_root: dict[str, list[dict]] = defaultdict(list)
    for leaf in leaves.values():
        by_root[leaf["root_track_atom_id"]].append(leaf)
    events = []
    for root_key, root_leaves in sorted(by_root.items()):
        ordered = sorted(root_leaves, key=lambda row: (row["first_frame"], row["last_frame"]))
        if len(ordered) < 2:
            continue
        for left, right in zip(ordered, ordered[1:]):
            events.append(
                _event(
                    root_key,
                    int(left["last_frame"]),
                    int(right["first_frame"]),
                    "unreviewed_sibling_partition_boundary",
                    left_leaf_track_atom_id=left["track_atom_id"],
                    right_leaf_track_atom_id=right["track_atom_id"],
                )
            )
    return events


def _validated_adjacent_cases(
    adjacent_audits: list[dict], leaves: dict[str, dict]
) -> list[dict]:
    if not adjacent_audits:
        raise ValueError("follow-up requires at least one adjacent audit")
    validated = []
    seen_review_ids = set()
    seen_pairs = set()
    for adjacent_audit in adjacent_audits:
        if adjacent_audit.get("localization_method") != (
            "impure_track_adjacent_boundary_localization"
        ):
            raise ValueError("follow-up requires adjacent-boundary localization audits")
        if adjacent_audit.get("advisory_only") is not True:
            raise ValueError("adjacent audit must be advisory-only")
        if adjacent_audit.get("provisional_single_review") is not True:
            raise ValueError("adjacent audit must be provisional single review")
        if adjacent_audit.get("training_allowed") is not False:
            raise ValueError("adjacent audit must forbid training")
        cases = adjacent_audit.get("cases")
        if not isinstance(cases, list):
            raise ValueError("adjacent audit must contain cases")
        summary = adjacent_audit.get("summary")
        if not isinstance(summary, dict) or int(
            summary.get("reviewed_boundary_pairs", -1)
        ) != len(cases):
            raise ValueError("adjacent audit case count does not match summary")
        for case in cases:
            review_id = str(case.get("review_id", ""))
            if not review_id or review_id in seen_review_ids:
                raise ValueError(f"invalid or duplicate adjacent review ID: {review_id}")
            seen_review_ids.add(review_id)
            leaf_key = str(case.get("tracklet_key", ""))
            if leaf_key not in leaves:
                raise ValueError(f"adjacent edge references a non-leaf atom: {leaf_key}")
            if case.get("source_detector") != "exhaustive_adjacent":
                raise ValueError("adjacent case must come from exhaustive adjacent review")
            if case.get("label") not in ADJACENT_LABELS:
                raise ValueError(f"invalid adjacent label: {case.get('label')}")
            left_anchor = case.get("left_anchor")
            right_anchor = case.get("right_anchor")
            if (
                not isinstance(left_anchor, int)
                or isinstance(left_anchor, bool)
                or not isinstance(right_anchor, int)
                or isinstance(right_anchor, bool)
                or right_anchor <= left_anchor
            ):
                raise ValueError(f"invalid adjacent anchors for review: {review_id}")
            pair = (leaf_key, left_anchor, right_anchor)
            if pair in seen_pairs:
                raise ValueError(f"duplicate adjacent boundary pair: {pair}")
            seen_pairs.add(pair)
            validated.append(case)
    return validated


def _uncertain_bridge_events(
    cases: list[dict], leaves: dict[str, dict]
) -> tuple[list[dict], list[dict]]:
    by_leaf: dict[str, list[dict]] = defaultdict(list)
    for case in cases:
        if case.get("label") == "uncertain":
            by_leaf[str(case.get("tracklet_key", ""))].append(case)

    events = []
    ambiguous = []
    for leaf_key, uncertain_edges in sorted(by_leaf.items()):
        leaf = leaves.get(leaf_key)
        if leaf is None:
            raise ValueError(f"uncertain edge references a non-leaf atom: {leaf_key}")
        ordered = sorted(uncertain_edges, key=lambda row: (row["left_anchor"], row["right_anchor"]))
        runs: list[list[dict]] = []
        for edge in ordered:
            if runs and int(edge["left_anchor"]) == int(runs[-1][-1]["right_anchor"]):
                runs[-1].append(edge)
            else:
                runs.append([edge])
        for run in runs:
            if len(run) < 2:
                continue
            left_frame = int(run[0]["left_anchor"])
            right_frame = int(run[-1]["right_anchor"])
            ambiguous_frames = [int(edge["right_anchor"]) for edge in run[:-1]]
            ambiguous.append(
                {
                    "root_track_atom_id": leaf["root_track_atom_id"],
                    "leaf_track_atom_id": leaf_key,
                    "frame_indices": ambiguous_frames,
                    "source_review_ids": [edge["review_id"] for edge in run],
                }
            )
            events.append(
                _event(
                    leaf["root_track_atom_id"],
                    left_frame,
                    right_frame,
                    "bridge_over_owner_marked_ambiguous_observation",
                    ambiguous_frame_indices=ambiguous_frames,
                    source_leaf_track_atom_id=leaf_key,
                    source_review_ids=[edge["review_id"] for edge in run],
                )
            )
    return events, ambiguous


def build_selection(
    root_tracklets_path: Path,
    root_manifest_path: Path,
    bisection_manifest_paths: list[Path],
    adjacent_audit_paths: list[Path],
    output: Path,
) -> dict:
    root_manifest = load_json(root_manifest_path)
    tracklets_sha256 = sha256_file(root_tracklets_path)
    if tracklets_sha256 not in root_manifest.get("outputs", {}).values():
        raise ValueError("root manifest is not bound to root tracklets")
    grouped = group_rows(load_rows(root_tracklets_path))
    for atom in root_manifest.get("atoms", []):
        key = str(atom.get("track_atom_id", ""))
        if len(grouped.get(key, [])) != int(atom.get("observation_count", -1)):
            raise ValueError(f"root atom observation count mismatch: {key}")

    bisection_manifests = [load_json(path) for path in bisection_manifest_paths]
    leaves = _root_leaves(root_manifest, bisection_manifests)
    adjacent_audits = [load_json(path) for path in adjacent_audit_paths]
    adjacent_cases = _validated_adjacent_cases(adjacent_audits, leaves)
    cross_events = _cross_leaf_events(leaves)
    bridge_events, ambiguous = _uncertain_bridge_events(adjacent_cases, leaves)
    events = sorted(
        cross_events + bridge_events,
        key=lambda event: (
            int(event.get("left_stable_frame", event.get("left_frame"))),
            int(event.get("right_stable_frame", event.get("right_frame"))),
            event["tracklet_key"],
        ),
    )
    event_keys = [
        (
            event["tracklet_key"],
            event.get("left_stable_frame", event.get("left_frame")),
            event.get("right_stable_frame", event.get("right_frame")),
        )
        for event in events
    ]
    if len(event_keys) != len(set(event_keys)):
        raise ValueError("duplicate lineage follow-up boundary pair")
    affected_roots = sorted({str(event["tracklet_key"]) for event in events})
    report = {
        "schema_version": 1,
        "advisory_only": True,
        "label_informed_selection": True,
        "held_out_evaluation": False,
        "review_mode": REVIEW_MODE,
        "purpose": "focused review of lineage joins and bridges over ambiguous observations",
        "policy": (
            "boundary pairs close unreviewed bisection joins or bypass owner-marked "
            "ambiguous observations; they are not detector candidates"
        ),
        "summary": {
            "root_atoms": len({leaf["root_track_atom_id"] for leaf in leaves.values()}),
            "leaf_segments": len(leaves),
            "cross_leaf_boundary_pairs": len(cross_events),
            "uncertain_bridge_pairs": len(bridge_events),
            "review_pairs": len(events),
            "ambiguous_observations": sum(len(row["frame_indices"]) for row in ambiguous),
        },
        "impure_track_keys": affected_roots,
        "unresolved_impure_track_keys": [],
        "ambiguous_observations": ambiguous,
        "events": events,
        "inputs": {
            "root_tracklets": {
                "path": str(root_tracklets_path),
                "sha256": tracklets_sha256,
            },
            "root_manifest": {
                "path": str(root_manifest_path),
                "sha256": sha256_file(root_manifest_path),
            },
            "bisection_manifests": [
                {"path": str(path), "sha256": sha256_file(path)}
                for path in bisection_manifest_paths
            ],
            "adjacent_audits": [
                {"path": str(path), "sha256": sha256_file(path)}
                for path in adjacent_audit_paths
            ],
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
    parser.add_argument("--root-tracklets", required=True, type=Path)
    parser.add_argument("--root-manifest", required=True, type=Path)
    parser.add_argument(
        "--bisection-manifest", required=True, type=Path, action="append"
    )
    parser.add_argument("--adjacent-audit", required=True, type=Path, action="append")
    parser.add_argument("--output", required=True, type=Path)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    report = build_selection(
        args.root_tracklets,
        args.root_manifest,
        args.bisection_manifest,
        args.adjacent_audit,
        args.output,
    )
    print(json.dumps(report["summary"], sort_keys=True), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
