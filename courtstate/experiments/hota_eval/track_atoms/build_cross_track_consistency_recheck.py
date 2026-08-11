"""Build a blind owner recheck for internally contradictory identity closures.

With one reviewer, ``same_identity`` edges are transitively closed.  A closure
is contradictory if it contains either a reviewed ``different_identity`` edge
or a same-frame hard negative derived from component Gold.  This builder puts
only the original same edges from contradictory closures into a fresh blind
queue.  It does not expose the previous answer or the conflict that selected
the case.
"""

from __future__ import annotations

import argparse
import collections
import hashlib
import json
import os
import sys
from pathlib import Path

from build_cross_track_identity_review import TEMPLATE_PATH, _render_html
from detect_track_atom_boundaries import sha256_file
from reconcile_simple_atom_review import load_jsonl, validate_inputs


class _UnionFind:
    def __init__(self) -> None:
        self.parent: dict[tuple[str, str], tuple[str, str]] = {}

    def find(self, value: tuple[str, str]) -> tuple[str, str]:
        self.parent.setdefault(value, value)
        if self.parent[value] != value:
            self.parent[value] = self.find(self.parent[value])
        return self.parent[value]

    def union(self, left: tuple[str, str], right: tuple[str, str]) -> None:
        left_root = self.find(left)
        right_root = self.find(right)
        if left_root != right_root:
            self.parent[right_root] = left_root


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


def _node(row: dict, side: str) -> tuple[str, str]:
    return str(row["game"]), str(row[f"{side}_component_id"])


def find_consistency_conflicts(
    private_rows: list[dict], decisions: list[dict], hard_negatives: list[dict]
) -> dict:
    private_by_id = {row["review_id"]: row for row in private_rows}
    decisions_by_id = {row["review_id"]: row for row in decisions}
    if set(private_by_id) != set(decisions_by_id):
        raise ValueError("private rows and decisions do not cover the same review IDs")
    union_find = _UnionFind()
    same_edges = []
    reviewed_negatives = []
    for review_id, decision in decisions_by_id.items():
        private = private_by_id[review_id]
        left, right = _node(private, "left"), _node(private, "right")
        if decision["label"] == "same_identity":
            union_find.union(left, right)
            same_edges.append((review_id, left, right))
        elif decision["label"] == "different_identity":
            reviewed_negatives.append(
                {
                    "kind": "reviewed_different_identity",
                    "left": left,
                    "review_id": review_id,
                    "right": right,
                }
            )

    negatives = list(reviewed_negatives)
    for row in hard_negatives:
        negatives.append(
            {
                "kind": "derived_same_frame_hard_negative",
                "left": _node(row, "left"),
                "review_id": None,
                "right": _node(row, "right"),
            }
        )

    conflicts = []
    conflicting_roots = set()
    for negative in negatives:
        left_root = union_find.find(negative["left"])
        right_root = union_find.find(negative["right"])
        if left_root != right_root:
            continue
        conflicting_roots.add(left_root)
        conflicts.append(
            {
                "kind": negative["kind"],
                "left_component_id": negative["left"][1],
                "negative_review_id": negative["review_id"],
                "right_component_id": negative["right"][1],
                "game": negative["left"][0],
            }
        )

    selected_review_ids = sorted(
        review_id
        for review_id, left, _ in same_edges
        if union_find.find(left) in conflicting_roots
    )
    group_sizes: collections.Counter[int] = collections.Counter()
    for root in conflicting_roots:
        nodes = {node for node in union_find.parent if union_find.find(node) == root}
        group_sizes[len(nodes)] += 1
    return {
        "conflicted_closure_size_histogram": {
            str(size): count for size, count in sorted(group_sizes.items())
        },
        "conflicting_closures": len(conflicting_roots),
        "conflicts": sorted(
            conflicts,
            key=lambda row: (
                row["game"],
                row["kind"],
                row["left_component_id"],
                row["right_component_id"],
            ),
        ),
        "recheck_review_ids": selected_review_ids,
    }


def build_recheck_package(
    *,
    source_package: Path,
    decisions_path: Path,
    output: Path,
    reviewer: str,
) -> dict:
    if output.exists():
        raise FileExistsError(f"output already exists: {output}")
    reviewer = reviewer.strip()
    if not reviewer:
        raise ValueError("reviewer is required")
    manifest, public_rows, private_rows, decisions = validate_inputs(
        source_package, decisions_path, require_first_labels=False
    )
    if manifest.get("purpose") != "blind real cross-raw identity continuation review":
        raise ValueError("unexpected source review purpose")
    hard_negative_path = source_package / "derived_hard_negatives.jsonl"
    expected_hard_negative_sha = manifest.get("outputs", {}).get(
        "derived_hard_negatives.jsonl"
    )
    if (
        not isinstance(expected_hard_negative_sha, str)
        or not hard_negative_path.is_file()
        or sha256_file(hard_negative_path) != expected_hard_negative_sha
    ):
        raise ValueError("source hard-negative binding is invalid")
    hard_negatives = load_jsonl(hard_negative_path)
    audit = find_consistency_conflicts(private_rows, decisions, hard_negatives)
    selected_ids = set(audit["recheck_review_ids"])
    if not selected_ids:
        raise ValueError("owner review has no internal consistency conflicts")

    source_public = {row["review_id"]: row for row in public_rows}
    source_private = {row["review_id"]: row for row in private_rows}
    binding_payload = {
        "conflict_policy": (
            "recheck every same edge in a transitive closure containing a reviewed "
            "or same-frame negative; previous labels remain private"
        ),
        "decisions_sha256": sha256_file(decisions_path),
        "recheck_source_ids": sorted(selected_ids),
        "schema_version": 1,
        "source_binding_sha256": manifest["binding_sha256"],
        "source_manifest_sha256": sha256_file(source_package / "manifest.json"),
        "template_sha256": sha256_file(TEMPLATE_PATH),
        "test10_opened": False,
    }
    binding = hashlib.sha256(
        json.dumps(binding_payload, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()
    ordered_source_ids = sorted(
        selected_ids,
        key=lambda review_id: hashlib.sha256(
            f"{binding}\x1f{review_id}".encode()
        ).hexdigest(),
    )

    output.mkdir(parents=True)
    review_items = []
    recheck_private = []
    for review_order, source_review_id in enumerate(ordered_source_ids, 1):
        recheck_id = "consistency-" + hashlib.sha256(
            f"{binding}\x1f{source_review_id}".encode()
        ).hexdigest()[:16]
        public_evidence = []
        private_evidence = []
        for evidence in source_public[source_review_id]["evidence"]:
            source = source_package / evidence["path"]
            if not source.is_file():
                raise FileNotFoundError(f"source review crop is missing: {source}")
            relative = Path("crops") / recheck_id / Path(evidence["path"]).name
            target = output / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            os.link(source, target)
            public_evidence.append(
                {
                    "order": evidence["order"],
                    "path": relative.as_posix(),
                    "side": evidence["side"],
                }
            )
            private_evidence.append(
                {
                    **evidence,
                    "recheck_path": relative.as_posix(),
                    "sha256": sha256_file(target),
                }
            )
        review_items.append(
            {
                "evidence": public_evidence,
                "review_id": recheck_id,
                "review_order": review_order,
            }
        )
        recheck_private.append(
            {
                "evidence": private_evidence,
                "original_label": next(
                    row["label"]
                    for row in decisions
                    if row["review_id"] == source_review_id
                ),
                "original_review_id": source_review_id,
                "original_review_order": source_private[source_review_id][
                    "review_order"
                ],
                "review_id": recheck_id,
                "review_order": review_order,
                "source_pair": source_private[source_review_id],
            }
        )

    review_items_path = output / "review_items.json"
    private_path = output / "private_manifest.jsonl"
    audit_path = output / "private_consistency_audit.json"
    binding_path = output / "input_binding.json"
    html_path = output / "index.html"
    _write_json(review_items_path, review_items)
    _write_jsonl(private_path, recheck_private)
    _write_json(audit_path, audit)
    _write_json(binding_path, binding_payload)
    html_path.write_text(
        _render_html(review_items, binding, reviewer), encoding="utf-8"
    )
    output_manifest = {
        "advisory_only": True,
        "binding_sha256": binding,
        "conflicting_closures": audit["conflicting_closures"],
        "gold_eligible": False,
        "labels": ["same_identity", "different_identity", "uncertain"],
        "outputs": {
            "index.html": sha256_file(html_path),
            "input_binding.json": sha256_file(binding_path),
            "private_consistency_audit.json": sha256_file(audit_path),
            "private_manifest.jsonl": sha256_file(private_path),
            "review_items.json": sha256_file(review_items_path),
        },
        "production_change_allowed": False,
        "purpose": "blind owner recheck of transitive cross-track identity conflicts",
        "review_cases": len(review_items),
        "reviewer": reviewer,
        "schema_version": 1,
        "source_binding_sha256": manifest["binding_sha256"],
        "test10_opened": False,
        "training_allowed": False,
    }
    _write_json(output / "manifest.json", output_manifest)
    return output_manifest


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-package", required=True, type=Path)
    parser.add_argument("--decisions", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--reviewer", required=True)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        manifest = build_recheck_package(
            source_package=args.source_package,
            decisions_path=args.decisions,
            output=args.output,
            reviewer=args.reviewer,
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
    print(
        json.dumps(
            {
                "conflicting_closures": manifest["conflicting_closures"],
                "review_cases": manifest["review_cases"],
            },
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
