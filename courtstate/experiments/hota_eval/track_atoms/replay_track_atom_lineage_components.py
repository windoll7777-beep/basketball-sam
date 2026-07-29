"""Replay reviewed lineage evidence into conservative identity components.

Only explicit ``same_identity`` edges are unioned.  Different, uncertain,
impure-without-an-exact-terminal-split, and whole-segment uncertain evidence
remain disconnected or unknown.  The output is still provisional single-review
data and is never training-eligible or a production global identity.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import defaultdict
from pathlib import Path

from bisect_impure_track_atoms import group_rows, load_json
from build_track_atom_lineage_followup import (
    ADJACENT_LABELS,
    _root_leaves,
    _validated_adjacent_cases,
)
from detect_contiguous_track_drift import load_rows
from detect_track_atom_boundaries import frame_of, sha256_file
from reconcile_simple_atom_review import index_unique

REVIEW_MODE = "track_atom_lineage_boundary_followup"
PURITY_LABELS = {"pure_track", "impure_track", "uncertain"}


class DisjointSet:
    def __init__(self) -> None:
        self.parent: dict[tuple[str, int], tuple[str, int]] = {}

    def add(self, item: tuple[str, int]) -> None:
        self.parent.setdefault(item, item)

    def find(self, item: tuple[str, int]) -> tuple[str, int]:
        parent = self.parent[item]
        if parent != item:
            self.parent[item] = self.find(parent)
        return self.parent[item]

    def union(self, left: tuple[str, int], right: tuple[str, int]) -> None:
        left_root = self.find(left)
        right_root = self.find(right)
        if left_root != right_root:
            self.parent[right_root] = left_root


def _bound_path(meta: object, description: str) -> Path:
    if not isinstance(meta, dict):
        raise ValueError(f"missing bound {description}")
    path = Path(str(meta.get("path", "")))
    if not path.is_file() or sha256_file(path) != meta.get("sha256"):
        raise ValueError(f"bound {description} checksum mismatch")
    return path


def _event_anchors(event: dict) -> tuple[int, int]:
    left = event.get("left_stable_frame", event.get("left_frame"))
    right = event.get("right_stable_frame", event.get("right_frame"))
    if not isinstance(left, int) or not isinstance(right, int) or right <= left:
        raise ValueError("lineage event has invalid anchors")
    return left, right


def _event_key(event: dict) -> tuple[str, int, int]:
    left, right = _event_anchors(event)
    return str(event.get("tracklet_key", "")), left, right


def _load_review_archive(
    audit_path: Path, audit: dict, description: str
) -> tuple[dict, list[dict], dict[str, dict]]:
    result_manifest_path = audit_path.parent / "manifest.json"
    result_manifest = load_json(result_manifest_path)
    if result_manifest.get("outputs", {}).get(
        "impure_boundary_localization.json"
    ) != sha256_file(audit_path):
        raise ValueError(f"{description} result manifest does not bind the audit")
    package_manifest_path = _bound_path(
        audit.get("inputs", {}).get("package_manifest"),
        f"{description} package manifest",
    )
    package_manifest = load_json(package_manifest_path)
    private_path = package_manifest_path.parent / "private_manifest.jsonl"
    if package_manifest.get("outputs", {}).get("private_manifest.jsonl") != sha256_file(
        private_path
    ):
        raise ValueError(f"{description} package private manifest checksum mismatch")
    decisions_path = _bound_path(
        audit.get("inputs", {}).get("decisions"), f"{description} decisions"
    )
    if result_manifest.get("outputs", {}).get(
        "submitted_decisions.jsonl"
    ) != sha256_file(decisions_path):
        raise ValueError(f"{description} result decisions checksum mismatch")
    private_rows = load_rows(private_path)
    decisions = index_unique(load_rows(decisions_path), f"{description} decision")
    return package_manifest, private_rows, decisions


def _validate_audit_archive_cases(
    audit: dict,
    private_rows: list[dict],
    decisions: dict[str, dict],
    description: str,
) -> dict[str, dict]:
    cases = audit.get("cases")
    if not isinstance(cases, list) or len(cases) != len(private_rows):
        raise ValueError(f"{description} audit/package case count mismatch")
    cases_by_id = index_unique(cases, f"{description} audit case")
    if set(cases_by_id) != set(decisions):
        raise ValueError(f"{description} audit/decision review IDs differ")
    for private in private_rows:
        review_id = str(private.get("review_id", ""))
        case = cases_by_id.get(review_id)
        decision = decisions.get(review_id)
        if (
            case is None
            or decision is None
            or decision.get("label") != case.get("label")
            or private.get("review_order") != case.get("review_order")
            or private.get("tracklet_key") != case.get("tracklet_key")
            or private.get("left_anchor") != case.get("left_anchor")
            or private.get("right_anchor") != case.get("right_anchor")
        ):
            raise ValueError(f"{description} archive case mismatch: {review_id}")
    return cases_by_id


def _load_lineage_cases(
    lineage_audit_path: Path, selection_path: Path, selection: dict
) -> list[tuple[dict, dict]]:
    audit = load_json(lineage_audit_path)
    required_flags = {
        "advisory_only": True,
        "label_informed_selection": True,
        "provisional_single_review": True,
        "gold_eligible": False,
        "production_change_allowed": False,
        "training_allowed": False,
    }
    if any(audit.get(key) is not value for key, value in required_flags.items()):
        raise ValueError("lineage audit has unsafe review flags")
    if audit.get("localization_method") != REVIEW_MODE:
        raise ValueError("lineage audit has the wrong review mode")

    package_manifest, private_rows, decisions = _load_review_archive(
        lineage_audit_path, audit, "lineage"
    )
    cases_by_id = _validate_audit_archive_cases(
        audit, private_rows, decisions, "lineage"
    )
    ledgers = package_manifest.get("inputs", {}).get("ledgers")
    if not isinstance(ledgers, list) or len(ledgers) != 1:
        raise ValueError("lineage package must bind exactly one selection")
    bound_selection = _bound_path(ledgers[0], "lineage selection")
    if bound_selection.resolve() != selection_path.resolve() or sha256_file(
        bound_selection
    ) != sha256_file(selection_path):
        raise ValueError("lineage package is bound to a different selection")

    cases = list(audit["cases"])

    selection_events = selection.get("events")
    if not isinstance(selection_events, list):
        raise ValueError("lineage selection must contain events")
    selection_by_key = {_event_key(event): event for event in selection_events}
    if len(selection_by_key) != len(selection_events):
        raise ValueError("lineage selection contains duplicate boundary pairs")

    paired = []
    for private in private_rows:
        review_id = str(private.get("review_id", ""))
        source_event = private.get("source_event")
        if not isinstance(source_event, dict):
            raise ValueError(f"lineage private row has no source event: {review_id}")
        selected_event = selection_by_key.get(_event_key(source_event))
        if selected_event != source_event:
            raise ValueError(f"lineage private event is not in selection: {review_id}")
        case = cases_by_id.get(review_id)
        if case is None:
            raise ValueError(f"lineage audit case missing: {review_id}")
        if case.get("label") not in ADJACENT_LABELS:
            raise ValueError(f"invalid lineage label: {review_id}")
        left, right = _event_anchors(source_event)
        if (
            case.get("tracklet_key") != source_event.get("tracklet_key")
            or case.get("left_anchor") != left
            or case.get("right_anchor") != right
            or case.get("source_detector") != "human_followup"
        ):
            raise ValueError(f"lineage case/source event mismatch: {review_id}")
        paired.append((source_event, case))

    summary = audit.get("summary")
    label_counts = {
        label: sum(case.get("label") == label for case in cases)
        for label in ADJACENT_LABELS
    }
    if (
        not isinstance(summary, dict)
        or summary.get("reviewed_boundary_pairs") != len(cases)
        or summary.get("same_boundary_pairs") != label_counts["same_identity"]
        or summary.get("different_boundary_pairs") != label_counts["different_identity"]
        or summary.get("uncertain_boundary_pairs") != label_counts["uncertain"]
    ):
        raise ValueError("lineage audit summary does not match cases")
    return sorted(paired, key=lambda pair: int(pair[1]["review_order"]))


def _load_final_purity(
    manifest_paths: list[Path], manifests: list[dict], leaves: dict[str, dict]
) -> tuple[dict[str, str], list[dict]]:
    if len(manifests) < 2:
        raise ValueError("lineage replay requires purity-bound bisection manifests")
    labels: dict[str, str] = {}
    observation_counts: dict[str, int] = {}
    sources = []
    for index, manifest in enumerate(manifests[1:], 1):
        inputs = manifest.get("inputs")
        if not isinstance(inputs, dict):
            raise ValueError("bisection manifest has no inputs")
        source_path = _bound_path(inputs.get("source_manifest"), "source manifest")
        if source_path.resolve() != manifest_paths[index - 1].resolve():
            raise ValueError("bisection source-manifest chain mismatch")
        audit_path = _bound_path(inputs.get("purity_audit"), "purity audit")
        audit = load_json(audit_path)
        if (
            audit.get("advisory_only") is not True
            or audit.get("provisional_single_review") is not True
            or audit.get("gold_eligible") is not False
            or audit.get("production_change_allowed") is not False
            or audit.get("training_allowed") is not False
        ):
            raise ValueError("purity audit has unsafe review flags")
        tracks = audit.get("tracks")
        summary = audit.get("summary")
        if (
            not isinstance(tracks, list)
            or not isinstance(summary, dict)
            or summary.get("reviewed_raw_tracks") != len(tracks)
        ):
            raise ValueError("purity audit summary does not match tracks")
        counts = defaultdict(int)
        for track in tracks:
            key = str(track.get("tracklet_key", ""))
            label = track.get("label")
            observation_count = track.get("observation_count")
            if (
                not key
                or key in labels
                or label not in PURITY_LABELS
                or not isinstance(observation_count, int)
                or isinstance(observation_count, bool)
                or observation_count < 1
            ):
                raise ValueError(f"invalid or duplicate purity track: {key}")
            labels[key] = str(label)
            observation_counts[key] = observation_count
            counts[str(label)] += 1
        if (
            summary.get("pure_tracks") != counts["pure_track"]
            or summary.get("impure_tracks") != counts["impure_track"]
            or summary.get("uncertain_tracks") != counts["uncertain"]
        ):
            raise ValueError("purity audit label counts do not match summary")
        sources.append({"path": str(audit_path), "sha256": sha256_file(audit_path)})

    final_labels = {key: labels.get(key) for key in leaves}
    missing = sorted(key for key, label in final_labels.items() if label is None)
    if missing:
        raise ValueError(f"final leaves are missing purity decisions: {missing}")
    for key, leaf in leaves.items():
        if observation_counts[key] != int(leaf["observation_count"]):
            raise ValueError(f"final leaf purity observation count mismatch: {key}")
    return {key: str(label) for key, label in final_labels.items()}, sources


def _leaf_rows(
    leaves: dict[str, dict], grouped: dict[str, list[dict]]
) -> tuple[dict[str, list[dict]], dict[tuple[str, int], str]]:
    by_leaf = {}
    leaf_for_token = {}
    for leaf_key, leaf in sorted(leaves.items()):
        root_key = str(leaf["root_track_atom_id"])
        rows = [
            row
            for row in grouped.get(root_key, [])
            if int(leaf["first_frame"]) <= frame_of(row) <= int(leaf["last_frame"])
        ]
        if len(rows) != int(leaf["observation_count"]):
            raise ValueError(f"final leaf observation coverage mismatch: {leaf_key}")
        by_leaf[leaf_key] = rows
        for row in rows:
            token = (root_key, frame_of(row))
            if token in leaf_for_token:
                raise ValueError(
                    f"observation belongs to multiple final leaves: {token}"
                )
            leaf_for_token[token] = leaf_key
    expected = sum(len(rows) for rows in grouped.values())
    if len(leaf_for_token) != expected:
        raise ValueError("final leaves do not cover all root observations")
    return by_leaf, leaf_for_token


def _component_id(tokens: list[tuple[str, int]]) -> str:
    digest = hashlib.sha256(
        json.dumps(tokens, separators=(",", ":"), ensure_ascii=True).encode()
    ).hexdigest()
    return f"reviewed-component-{digest[:16]}"


def build_components(
    selection_path: Path, lineage_audit_path: Path, output: Path
) -> dict:
    selection = load_json(selection_path)
    if (
        selection.get("review_mode") != REVIEW_MODE
        or selection.get("advisory_only") is not True
        or selection.get("label_informed_selection") is not True
        or selection.get("held_out_evaluation") is not False
    ):
        raise ValueError("input is not a conservative lineage selection")
    inputs = selection.get("inputs")
    if not isinstance(inputs, dict):
        raise ValueError("lineage selection has no inputs")
    root_tracklets_path = _bound_path(inputs.get("root_tracklets"), "root tracklets")
    root_manifest_path = _bound_path(inputs.get("root_manifest"), "root manifest")
    manifest_meta = inputs.get("bisection_manifests")
    adjacent_meta = inputs.get("adjacent_audits")
    if not isinstance(manifest_meta, list) or not isinstance(adjacent_meta, list):
        raise ValueError("lineage selection has invalid bound input lists")
    manifest_paths = [_bound_path(meta, "bisection manifest") for meta in manifest_meta]
    adjacent_paths = [_bound_path(meta, "adjacent audit") for meta in adjacent_meta]

    root_manifest = load_json(root_manifest_path)
    if (
        not manifest_paths
        or manifest_paths[0].resolve() != root_manifest_path.resolve()
        or sha256_file(root_tracklets_path)
        not in root_manifest.get("outputs", {}).values()
    ):
        raise ValueError("root lineage inputs are not mutually bound")
    manifests = [load_json(path) for path in manifest_paths]
    leaves = _root_leaves(root_manifest, manifests)
    final_purity, purity_sources = _load_final_purity(manifest_paths, manifests, leaves)
    grouped = group_rows(load_rows(root_tracklets_path))
    by_leaf, leaf_for_token = _leaf_rows(leaves, grouped)

    adjacent_audits = []
    for path in adjacent_paths:
        adjacent_audit = load_json(path)
        _, private_rows, decisions = _load_review_archive(
            path, adjacent_audit, "terminal adjacent"
        )
        _validate_audit_archive_cases(
            adjacent_audit, private_rows, decisions, "terminal adjacent"
        )
        adjacent_audits.append(adjacent_audit)
    adjacent_cases = _validated_adjacent_cases(adjacent_audits, leaves)
    adjacent_by_leaf: dict[str, list[dict]] = defaultdict(list)
    for case in adjacent_cases:
        adjacent_by_leaf[str(case["tracklet_key"])].append(case)
    impure_leaves = {
        key for key, label in final_purity.items() if label == "impure_track"
    }
    if set(adjacent_by_leaf) != impure_leaves:
        raise ValueError(
            "terminal adjacent audits do not exactly cover final impure leaves"
        )

    dsu = DisjointSet()
    unknown_tokens: set[tuple[str, int]] = set()
    terminal_resolved = set()
    terminal_unresolved = set()
    terminal_review_ids: dict[tuple[str, int], set[str]] = defaultdict(set)
    for leaf_key, rows in sorted(by_leaf.items()):
        root_key = str(leaves[leaf_key]["root_track_atom_id"])
        tokens = [(root_key, frame_of(row)) for row in rows]
        label = final_purity[leaf_key]
        if label == "uncertain":
            unknown_tokens.update(tokens)
            continue
        if label == "pure_track":
            for token in tokens:
                dsu.add(token)
            for token in tokens[1:]:
                dsu.union(tokens[0], token)
            continue

        cases = sorted(
            adjacent_by_leaf[leaf_key],
            key=lambda case: (case["left_anchor"], case["right_anchor"]),
        )
        expected_pairs = list(zip(tokens, tokens[1:]))
        actual_pairs = [
            (
                (root_key, int(case["left_anchor"])),
                (root_key, int(case["right_anchor"])),
            )
            for case in cases
        ]
        if actual_pairs != expected_pairs:
            raise ValueError(f"terminal adjacent coverage mismatch: {leaf_key}")
        if any(case["label"] == "uncertain" for case in cases) or not any(
            case["label"] == "different_identity" for case in cases
        ):
            unknown_tokens.update(tokens)
            terminal_unresolved.add(leaf_key)
            continue
        terminal_resolved.add(leaf_key)
        for token in tokens:
            dsu.add(token)
        for case, (left, right) in zip(cases, expected_pairs):
            terminal_review_ids[left].add(str(case["review_id"]))
            terminal_review_ids[right].add(str(case["review_id"]))
            if case["label"] == "same_identity":
                dsu.union(left, right)

    lineage_pairs = _load_lineage_cases(lineage_audit_path, selection_path, selection)
    frame_token = {token: token for token in leaf_for_token}
    join_counts = defaultdict(int)
    applied_same = 0
    blocked_same = 0
    lineage_review_ids: dict[tuple[str, int], set[str]] = defaultdict(set)
    relation_tokens = []
    for event, case in lineage_pairs:
        root_key = str(event["tracklet_key"])
        left_frame, right_frame = _event_anchors(event)
        left = frame_token.get((root_key, left_frame))
        right = frame_token.get((root_key, right_frame))
        if left is None or right is None:
            raise ValueError(
                f"lineage event references missing root observations: {case['review_id']}"
            )
        label = str(case["label"])
        join_counts[label] += 1
        relation_tokens.append((left, right, label, str(case["review_id"])))
        if label != "same_identity":
            continue
        if left not in dsu.parent or right not in dsu.parent:
            blocked_same += 1
            continue
        dsu.union(left, right)
        lineage_review_ids[left].add(str(case["review_id"]))
        lineage_review_ids[right].add(str(case["review_id"]))
        applied_same += 1

    for left, right, label, review_id in relation_tokens:
        if (
            label != "same_identity"
            and left in dsu.parent
            and right in dsu.parent
            and dsu.find(left) == dsu.find(right)
        ):
            raise ValueError(
                f"lineage evidence creates a relation conflict: {review_id}"
            )

    tokens_by_component: dict[tuple[str, int], list[tuple[str, int]]] = defaultdict(
        list
    )
    for token in sorted(dsu.parent):
        tokens_by_component[dsu.find(token)].append(token)
    components = []
    component_for_token = {}
    for tokens in sorted(tokens_by_component.values(), key=lambda value: value[0]):
        roots = {token[0] for token in tokens}
        if len(roots) != 1:
            raise ValueError("identity component crosses root-track scope")
        component_id = _component_id(tokens)
        for token in tokens:
            component_for_token[token] = component_id
        leaf_keys = sorted({leaf_for_token[token] for token in tokens})
        source_tracks = {
            str(row.get("source_tracklet_key"))
            for token in tokens
            for row in grouped[token[0]]
            if frame_of(row) == token[1]
        }
        components.append(
            {
                "identity_component_id": component_id,
                "root_track_atom_id": tokens[0][0],
                "source_tracklet_keys": sorted(source_tracks),
                "leaf_track_atom_ids": leaf_keys,
                "frame_indices": [token[1] for token in tokens],
                "first_frame": min(token[1] for token in tokens),
                "last_frame": max(token[1] for token in tokens),
                "observation_count": len(tokens),
                "identity_eligible": False,
                "training_allowed": False,
                "provisional_single_review": True,
                "source_terminal_review_ids": sorted(
                    {
                        review_id
                        for token in tokens
                        for review_id in terminal_review_ids[token]
                    }
                ),
                "source_lineage_review_ids": sorted(
                    {
                        review_id
                        for token in tokens
                        for review_id in lineage_review_ids[token]
                    }
                ),
            }
        )

    output.mkdir(parents=True, exist_ok=True)
    rows_output = output / "component_tracklets.jsonl"
    materialized_rows = []
    root_summaries = []
    for root_key, rows in sorted(grouped.items()):
        assigned = 0
        unknown = 0
        component_ids = set()
        for row in rows:
            token = (root_key, frame_of(row))
            leaf_key = leaf_for_token[token]
            component_id = component_for_token.get(token)
            materialized = {
                **row,
                "source_root_track_atom_id": root_key,
                "source_leaf_track_atom_id": leaf_key,
                "identity_component_id": component_id,
                "identity_eligible": False,
                "training_allowed": False,
            }
            if component_id is None:
                materialized.update(
                    {
                        "track_atom_id": None,
                        "tracklet_key": None,
                        "identity_assignment_status": "unknown_transition",
                        "atom_state": "unknown_transition",
                    }
                )
                unknown += 1
            else:
                materialized.update(
                    {
                        "track_atom_id": component_id,
                        "tracklet_key": component_id,
                        "identity_assignment_status": "provisional_reviewed_component",
                        "atom_state": "reviewed_identity_component",
                    }
                )
                assigned += 1
                component_ids.add(component_id)
            materialized_rows.append(materialized)
        root_summaries.append(
            {
                "root_track_atom_id": root_key,
                "source_tracklet_keys": sorted(
                    {str(row.get("source_tracklet_key")) for row in rows}
                ),
                "observations": len(rows),
                "assigned_observations": assigned,
                "unknown_observations": unknown,
                "identity_components": len(component_ids),
            }
        )
    rows_output.write_text(
        "".join(
            json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n"
            for row in materialized_rows
        ),
        encoding="utf-8",
    )

    total = len(materialized_rows)
    assigned = len(component_for_token)
    report = {
        "schema_version": 1,
        "advisory_only": True,
        "provisional_single_review": True,
        "gold_eligible": False,
        "production_change_allowed": False,
        "identity_eligible": False,
        "training_allowed": False,
        "policy": (
            "only explicit same-identity evidence joins pure or terminal-resolved "
            "observations; different and uncertain disconnect; non-pure unresolved "
            "observations remain unknown"
        ),
        "summary": {
            "root_atoms": len(grouped),
            "final_leaf_segments": len(leaves),
            "pure_leaf_segments": sum(
                label == "pure_track" for label in final_purity.values()
            ),
            "uncertain_leaf_segments": sum(
                label == "uncertain" for label in final_purity.values()
            ),
            "terminal_resolved_impure_leaf_segments": len(terminal_resolved),
            "terminal_unresolved_impure_leaf_segments": len(terminal_unresolved),
            "reviewed_join_edges": len(lineage_pairs),
            "same_join_edges": join_counts["same_identity"],
            "different_join_edges": join_counts["different_identity"],
            "uncertain_join_edges": join_counts["uncertain"],
            "applied_same_join_edges": applied_same,
            "blocked_same_join_edges_due_to_unknown": blocked_same,
            "provisional_identity_components": len(components),
            "assigned_observations": assigned,
            "unknown_observations": total - assigned,
            "total_observations": total,
            "dropped_observations": 0,
            "additional_manual_review_scheduled": False,
        },
        "components": components,
        "roots": root_summaries,
        "final_leaf_purity": [
            {
                **leaves[key],
                "purity_label": final_purity[key],
                "terminal_status": (
                    "resolved_by_exhaustive_adjacent"
                    if key in terminal_resolved
                    else (
                        "unknown_after_terminal_review"
                        if key in terminal_unresolved
                        else "not_terminal_impure"
                    )
                ),
            }
            for key in sorted(leaves)
        ],
        "inputs": {
            "selection": {
                "path": str(selection_path),
                "sha256": sha256_file(selection_path),
            },
            "lineage_audit": {
                "path": str(lineage_audit_path),
                "sha256": sha256_file(lineage_audit_path),
            },
            "root_tracklets": {
                "path": str(root_tracklets_path),
                "sha256": sha256_file(root_tracklets_path),
            },
            "purity_audits": purity_sources,
            "terminal_adjacent_audits": [
                {"path": str(path), "sha256": sha256_file(path)}
                for path in adjacent_paths
            ],
        },
    }
    components_path = output / "identity_components.json"
    components_path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    manifest = {
        "schema_version": 1,
        "advisory_only": True,
        "provisional_single_review": True,
        "identity_eligible": False,
        "training_allowed": False,
        "summary": report["summary"],
        "outputs": {
            "identity_components.json": sha256_file(components_path),
            "component_tracklets.jsonl": sha256_file(rows_output),
        },
    }
    (output / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return manifest


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--selection", required=True, type=Path)
    parser.add_argument("--lineage-audit", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    manifest = build_components(args.selection, args.lineage_audit, args.output)
    print(json.dumps(manifest["summary"], sort_keys=True), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
