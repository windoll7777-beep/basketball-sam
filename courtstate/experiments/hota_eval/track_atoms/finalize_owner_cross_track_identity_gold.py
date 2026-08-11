"""Finalize checksum-bound owner-single-review cross-track development Gold.

The user explicitly approved one reviewer for this development benchmark.  A
blind consistency recheck is applied to the original decisions.  Same-frame
negatives are then recomputed with a spatial-separation gate so overlapping
duplicate detections are not mislabeled as different people.  Uncertain rows
and any still-contradictory same closure are excluded rather than guessed.
"""

from __future__ import annotations

import argparse
import collections
import hashlib
import json
import shutil
import sys
from pathlib import Path

from build_cross_track_consistency_recheck import find_consistency_conflicts
from build_cross_track_identity_review import (
    _component_groups,
    _component_meta,
    _hard_negatives,
)
from detect_track_atom_boundaries import sha256_file
from reconcile_simple_atom_review import load_jsonl, validate_inputs
from validate_cross_track_identity_review import _verify_all_outputs


def _write_json(path: Path, value: object) -> None:
    path.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    path.write_text(
        "".join(
            json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in rows
        ),
        encoding="utf-8",
    )


def _verified_rows(binding: dict, description: str) -> list[dict]:
    path_value = binding.get("path")
    expected = binding.get("sha256")
    if not isinstance(path_value, str) or not isinstance(expected, str):
        raise ValueError(f"{description} binding is invalid")
    path = Path(path_value)
    if not path.is_file() or sha256_file(path) != expected:
        raise ValueError(f"{description} checksum mismatch: {path}")
    return load_jsonl(path)


def recompute_spatial_hard_negatives(
    source_package: Path, source_manifest: dict
) -> list[dict]:
    input_binding_path = source_package / "input_binding.json"
    expected = source_manifest.get("outputs", {}).get("input_binding.json")
    if not isinstance(expected, str) or sha256_file(input_binding_path) != expected:
        raise ValueError("source input binding checksum mismatch")
    binding = json.loads(input_binding_path.read_text(encoding="utf-8"))
    games = binding.get("bindings", {}).get("games")
    if not isinstance(games, list) or not games:
        raise ValueError("source input binding has no games")
    hard_negatives = []
    for game_entry in games:
        game = str(game_entry.get("game", ""))
        if not game or "test10" in game.lower():
            raise ValueError(f"invalid or sealed game in source binding: {game}")
        rows = _verified_rows(
            game_entry.get("gold_outputs", {}).get("component_tracklets.jsonl", {}),
            f"{game} component observations",
        )
        components = _component_groups(rows, game)
        metas = {
            component_id: _component_meta(
                component_id,
                component_rows,
                (None, None, "not_used_for_spatial_hard_negative"),
            )
            for component_id, component_rows in components.items()
        }
        hard_negatives.extend(_hard_negatives(metas, game))
    hard_negatives.sort(
        key=lambda row: (
            row["game"], row["left_component_id"], row["right_component_id"]
        )
    )
    return hard_negatives


def apply_recheck_labels(
    original_decisions: list[dict],
    recheck_private: list[dict],
    recheck_decisions: list[dict],
) -> tuple[list[dict], list[dict]]:
    recheck_by_id = {row["review_id"]: row for row in recheck_decisions}
    original_ids = {row["review_id"] for row in original_decisions}
    updates = {}
    provenance = []
    for private in recheck_private:
        recheck_id = private["review_id"]
        if recheck_id not in recheck_by_id:
            raise ValueError(f"recheck decision is missing: {recheck_id}")
        original_id = private.get("original_review_id")
        if original_id not in original_ids or original_id in updates:
            raise ValueError(f"invalid duplicate original recheck ID: {original_id}")
        decision = recheck_by_id[recheck_id]
        updates[original_id] = decision["label"]
        provenance.append(
            {
                "original_label": private["original_label"],
                "original_review_id": original_id,
                "recheck_label": decision["label"],
                "recheck_review_id": recheck_id,
            }
        )
    final = [
        {**row, "label": updates.get(row["review_id"], row["label"])}
        for row in original_decisions
    ]
    return final, sorted(provenance, key=lambda row: row["original_review_id"])


class _UnionFind:
    def __init__(self) -> None:
        self.parent: dict[tuple[str, str], tuple[str, str]] = {}

    def find(self, value: tuple[str, str]) -> tuple[str, str]:
        self.parent.setdefault(value, value)
        if self.parent[value] != value:
            self.parent[value] = self.find(self.parent[value])
        return self.parent[value]

    def union(self, left: tuple[str, str], right: tuple[str, str]) -> None:
        left_root, right_root = self.find(left), self.find(right)
        if left_root != right_root:
            self.parent[right_root] = left_root


def _identity_groups(reviewed_relations: list[dict]) -> list[dict]:
    union_find = _UnionFind()
    for row in reviewed_relations:
        if row["evaluation_eligible"] and row["label"] == "same_identity":
            union_find.union(
                (row["game"], row["left_component_id"]),
                (row["game"], row["right_component_id"]),
            )
    groups: dict[tuple[str, str], set[str]] = collections.defaultdict(set)
    for node in union_find.parent:
        root = union_find.find(node)
        groups[root].add(node[1])
    result = []
    for (game, _), component_ids in sorted(groups.items()):
        if len(component_ids) < 2:
            continue
        ordered = sorted(component_ids)
        group_id = "owner-identity-" + hashlib.sha256(
            f"{game}|{'|'.join(ordered)}".encode()
        ).hexdigest()[:16]
        result.append(
            {
                "component_ids": ordered,
                "game": game,
                "identity_group_id": group_id,
                "review_tier": "owner_single_review",
            }
        )
    return result


def finalize_gold(
    *,
    source_package: Path,
    original_decisions_path: Path,
    recheck_package: Path,
    recheck_decisions_path: Path,
    output: Path,
) -> dict:
    if output.exists():
        raise FileExistsError(f"output already exists: {output}")
    source_manifest, _, source_private, original_decisions = validate_inputs(
        source_package, original_decisions_path, require_first_labels=False
    )
    _verify_all_outputs(source_package, source_manifest)
    if source_manifest.get("test10_opened") is not False:
        raise ValueError("source package does not preserve sealed test10")
    recheck_manifest, _, recheck_private, recheck_decisions = validate_inputs(
        recheck_package, recheck_decisions_path, require_first_labels=False
    )
    _verify_all_outputs(recheck_package, recheck_manifest)
    if recheck_manifest.get("source_binding_sha256") != source_manifest.get(
        "binding_sha256"
    ):
        raise ValueError("recheck/source candidate bindings disagree")
    if {row["reviewer"] for row in original_decisions} != {
        source_manifest.get("reviewer")
    }:
        raise ValueError("original decision reviewer does not match source package")
    if {row["reviewer"] for row in recheck_decisions} != {
        recheck_manifest.get("reviewer")
    }:
        raise ValueError("recheck decision reviewer does not match package")

    final_decisions, recheck_provenance = apply_recheck_labels(
        original_decisions, recheck_private, recheck_decisions
    )
    robust_hard_negatives = recompute_spatial_hard_negatives(
        source_package, source_manifest
    )
    initial_consistency = find_consistency_conflicts(
        source_private, final_decisions, robust_hard_negatives
    )
    unresolved_same_ids = set(initial_consistency["recheck_review_ids"])
    consistency_decisions = [
        {
            **row,
            "label": (
                "uncertain"
                if row["review_id"] in unresolved_same_ids
                else row["label"]
            ),
        }
        for row in final_decisions
    ]
    final_consistency = find_consistency_conflicts(
        source_private, consistency_decisions, robust_hard_negatives
    )
    if final_consistency["conflicting_closures"] != 0:
        raise ValueError("consistency exclusions did not resolve every conflict")

    decisions_by_id = {row["review_id"]: row for row in final_decisions}
    rechecked_ids = {
        row["original_review_id"] for row in recheck_provenance
    }
    reviewed_relations = []
    excluded_pairs = []
    for private in sorted(source_private, key=lambda row: row["review_order"]):
        review_id = private["review_id"]
        label = decisions_by_id[review_id]["label"]
        exclusion_reason = None
        if review_id in unresolved_same_ids:
            exclusion_reason = "unresolved_transitive_spatial_conflict"
        elif label == "uncertain":
            exclusion_reason = "owner_uncertain"
        relation = {
            "evaluation_eligible": exclusion_reason is None,
            "exclusion_reason": exclusion_reason,
            "game": private["game"],
            "label": label,
            "left_component_id": private["left_component_id"],
            "left_raw_track_key": private["left_raw_track_key"],
            "owner_rechecked": review_id in rechecked_ids,
            "review_id": review_id,
            "review_tier": "owner_single_review",
            "right_component_id": private["right_component_id"],
            "right_raw_track_key": private["right_raw_track_key"],
        }
        reviewed_relations.append(relation)
        if exclusion_reason is not None:
            excluded_pairs.append(relation)

    connector_gold = [
        {
            **row,
            "evaluation_allowed": True,
            "gold_source": "explicit_owner_single_review",
            "training_allowed": False,
        }
        for row in reviewed_relations
        if row["evaluation_eligible"]
    ]
    connector_gold.extend(
        {
            **row,
            "evaluation_allowed": True,
            "evaluation_eligible": True,
            "gold_source": "spatial_same_frame_logic_from_component_gold",
            "review_tier": "logical_derivation_from_dual_review_components",
            "training_allowed": False,
        }
        for row in robust_hard_negatives
    )
    connector_gold.sort(
        key=lambda row: (
            row["game"],
            row["label"],
            row["left_component_id"],
            row["right_component_id"],
        )
    )
    identity_groups = _identity_groups(reviewed_relations)
    eligible_labels = collections.Counter(
        row["label"] for row in reviewed_relations if row["evaluation_eligible"]
    )
    final_labels = collections.Counter(row["label"] for row in reviewed_relations)
    per_game: dict[str, collections.Counter] = collections.defaultdict(
        collections.Counter
    )
    for row in reviewed_relations:
        if row["evaluation_eligible"]:
            per_game[row["game"]][row["label"]] += 1
    summary = {
        "connector_gold_pairs": len(connector_gold),
        "derived_spatial_same_frame_different_pairs": len(robust_hard_negatives),
        "eligible_owner_reviewed_labels": dict(sorted(eligible_labels.items())),
        "excluded_owner_reviewed_pairs": len(excluded_pairs),
        "final_owner_labels_before_consistency_exclusion": dict(
            sorted(final_labels.items())
        ),
        "identity_groups": len(identity_groups),
        "owner_reviewed_pairs": len(reviewed_relations),
        "per_game_eligible_owner_labels": {
            game: dict(sorted(labels.items()))
            for game, labels in sorted(per_game.items())
        },
        "remaining_consistency_conflicts": 0,
        "unresolved_conflict_same_edges_excluded": len(unresolved_same_ids),
    }

    output.mkdir(parents=True)
    copied_original = output / "owner_review_decisions.jsonl"
    copied_recheck = output / "owner_consistency_recheck_decisions.jsonl"
    shutil.copyfile(original_decisions_path, copied_original)
    shutil.copyfile(recheck_decisions_path, copied_recheck)
    reviewed_path = output / "reviewed_relations.jsonl"
    gold_path = output / "connector_gold_pairs.jsonl"
    excluded_path = output / "excluded_pairs.jsonl"
    groups_path = output / "identity_groups.json"
    audit_path = output / "consistency_audit.json"
    _write_jsonl(reviewed_path, reviewed_relations)
    _write_jsonl(gold_path, connector_gold)
    _write_jsonl(excluded_path, excluded_pairs)
    _write_json(groups_path, {"groups": identity_groups, "schema_version": 1})
    _write_json(
        audit_path,
        {
            "after_owner_recheck": initial_consistency,
            "after_conservative_exclusion": final_consistency,
            "recheck_provenance": recheck_provenance,
            "schema_version": 1,
        },
    )
    outputs = {
        path.name: sha256_file(path)
        for path in (
            copied_original,
            copied_recheck,
            reviewed_path,
            gold_path,
            excluded_path,
            groups_path,
            audit_path,
        )
    }
    output_manifest = {
        "advisory_only": False,
        "competition": "CBA",
        "development_gold_eligible": True,
        "evaluation_allowed": True,
        "global_candidate_universe_complete": False,
        "independent_dual_review": False,
        "inputs": {
            "original_decisions": {
                "path": str(original_decisions_path),
                "sha256": sha256_file(original_decisions_path),
            },
            "recheck_decisions": {
                "path": str(recheck_decisions_path),
                "sha256": sha256_file(recheck_decisions_path),
            },
            "recheck_manifest": {
                "path": str(recheck_package / "manifest.json"),
                "sha256": sha256_file(recheck_package / "manifest.json"),
            },
            "source_manifest": {
                "path": str(source_package / "manifest.json"),
                "sha256": sha256_file(source_package / "manifest.json"),
            },
        },
        "outputs": outputs,
        "production_change_allowed": False,
        "review_tier": "owner_single_review",
        "schema_version": 1,
        "scope": "frozen_feature_evidenced_cross_raw_candidate_universe",
        "source_binding_sha256": source_manifest["binding_sha256"],
        "summary": summary,
        "test10_opened": False,
        "training_allowed": False,
    }
    _write_json(output / "manifest.json", output_manifest)
    return output_manifest


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-package", required=True, type=Path)
    parser.add_argument("--original-decisions", required=True, type=Path)
    parser.add_argument("--recheck-package", required=True, type=Path)
    parser.add_argument("--recheck-decisions", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        manifest = finalize_gold(
            source_package=args.source_package,
            original_decisions_path=args.original_decisions,
            recheck_package=args.recheck_package,
            recheck_decisions_path=args.recheck_decisions,
            output=args.output,
        )
    except (
        FileExistsError,
        FileNotFoundError,
        KeyError,
        TypeError,
        ValueError,
        json.JSONDecodeError,
    ) as exc:
        print(str(exc), file=sys.stderr)
        return 2
    print(json.dumps(manifest["summary"], sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
