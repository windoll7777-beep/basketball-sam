"""Replay the frozen Gold label ledger into dual-reviewed identity components.

Labels come only from ``gold-labels-v1`` (dual-review + adjudication), never
from single-review audits.  Pure leaves/tracks form components, same-labelled
join edges union only when both ends are safe, impure leaves keep provisional
terminal fragments only when the exhaustive adjacent-pair contract holds, and
everything else stays ``unknown_transition``.  The whole frozen window is
accounted for: assigned + unknown = total observations, dropped = 0.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

from build_temporal_identity_benchmark import write_json, write_jsonl
from detect_track_atom_boundaries import load_jsonl, sha256_file

PURE = "pure_track"
IMPURE = "impure_track"
SAME = "same_identity"
REVIEW_TIER = "independent_dual_review"


def _stable_id(*parts: object) -> str:
    digest = hashlib.sha256("|".join(str(part) for part in parts).encode()).hexdigest()
    return f"gold-component-{digest[:16]}"


def _read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _private_rows(packages: Path, name: str) -> list[dict]:
    return load_jsonl(packages / name / "private_manifest.jsonl")


class _UnionFind:
    def __init__(self) -> None:
        self.parent: dict[str, str] = {}

    def find(self, key: str) -> str:
        self.parent.setdefault(key, key)
        root = key
        while self.parent[root] != root:
            root = self.parent[root]
        while self.parent[key] != root:
            self.parent[key], key = root, self.parent[key]
        return root

    def union(self, left: str, right: str) -> None:
        left_root = self.find(left)
        right_root = self.find(right)
        if left_root != right_root:
            self.parent[right_root] = left_root


def replay_gold_components(
    *,
    gold_labels: Path,
    component_result: Path | None,
    tracklets: Path,
    review_packages: Path,
    localized_manifest: Path | None,
    output: Path,
    frame_start: int | None = None,
    frame_end: int | None = None,
) -> dict:
    if output.exists():
        raise FileExistsError(f"output already exists: {output}")

    labels = {
        row["review_id"]: row for row in load_jsonl(gold_labels / "gold_labels.jsonl")
    }
    if not labels:
        raise ValueError("gold label ledger is empty")

    def final_label(review_id: str) -> str:
        row = labels.get(review_id)
        if row is None:
            raise ValueError(f"no gold label for {review_id}")
        return row["final_label"]

    leaf_purity: dict[str, str] = {}
    for package in sorted(review_packages.glob("review-atom-purity-v*")):
        if not (package / "private_manifest.jsonl").is_file():
            continue
        for row in load_jsonl(package / "private_manifest.jsonl"):
            leaf_purity[row["tracklet_key"]] = final_label(row["review_id"])
    track_purity: dict[str, str] = {}
    for row in _private_rows(review_packages, "review-whole-track-v1"):
        track_purity[row["tracklet_key"]] = final_label(row["review_id"])
    edge_labels: list[tuple[str, str, str]] = []
    lineage_packages = sorted(
        review_packages.glob("review-lineage-followup-pkg-v*")
    )
    lineage_package = lineage_packages[-1] if lineage_packages else None
    for row in (
        load_jsonl(lineage_package / "private_manifest.jsonl")
        if lineage_package is not None
        and (lineage_package / "private_manifest.jsonl").is_file()
        else []
    ):
        event = row["source_event"]
        edge_labels.append(
            (
                event["left_leaf_track_atom_id"],
                event["right_leaf_track_atom_id"],
                final_label(row["review_id"]),
            )
        )
    terminal_pairs: dict[str, list[tuple[int, int, str]]] = {}
    for terminal_package in sorted(
        review_packages.glob("review-terminal-adjacent-pkg-v*")
    ):
        if not (terminal_package / "private_manifest.jsonl").is_file():
            continue
        for row in load_jsonl(terminal_package / "private_manifest.jsonl"):
            terminal_pairs.setdefault(row["tracklet_key"], []).append(
                (
                    int(row["left_anchor"]),
                    int(row["right_anchor"]),
                    final_label(row["review_id"]),
                )
            )
    if localized_manifest is not None:
        localized = _read_json(localized_manifest)
        localized_atoms = {
            atom["track_atom_id"]: atom for atom in localized["atoms"]
        }
        localized_purity: dict[str, str] = {}
        localized_packages = sorted(
            list(review_packages.glob("review-localized-atom-purity-v*"))
            + list(review_packages.glob("review-purity-reconfirm-v*"))
        )
        for localized_package in localized_packages:
            if not (localized_package / "private_manifest.jsonl").is_file():
                continue
            for row in load_jsonl(localized_package / "private_manifest.jsonl"):
                localized_purity[row["tracklet_key"]] = final_label(row["review_id"])
        window = localized["frame_window"]
        window_start, window_end = int(window["start"]), int(window["end"])
    else:
        if frame_start is None or frame_end is None:
            raise ValueError(
                "frame-start/frame-end are required without a localized manifest"
            )
        localized_atoms = {}
        localized_purity = {}
        window_start, window_end = frame_start, frame_end

    if component_result is not None:
        provisional_rows = load_jsonl(
            component_result / "component_tracklets.jsonl"
        )
        root_tracks = sorted(
            {str(row["source_tracklet_key"]) for row in provisional_rows}
        )
        if len(root_tracks) < 1:
            raise ValueError("provisional component result is empty")
    else:
        provisional_rows = []
        root_tracks = []
    localized_tracks = sorted(
        {str(atom["source_tracklet_key"]) for atom in localized_atoms.values()}
    )

    # --- 4 个 lineage root:终版纯度 + 终版边重放 ---
    leaf_root: dict[str, str] = {}
    for row in provisional_rows:
        leaf_root[str(row["source_leaf_track_atom_id"])] = str(
            row["source_root_track_atom_id"]
        )
    safe_leaves: set[str] = set()
    fragment_leaves: set[str] = set()
    unknown_leaves: set[str] = set()
    for leaf in sorted(leaf_root):
        purity = leaf_purity.get(leaf)
        if purity is None:
            raise ValueError(f"leaf lacks gold purity: {leaf}")
        if purity == PURE:
            safe_leaves.add(leaf)
        elif purity == IMPURE:
            pairs = terminal_pairs.get(leaf)
            if (
                pairs
                and any(label == "different_identity" for _, _, label in pairs)
                and all(label != "uncertain" for _, _, label in pairs)
            ):
                fragment_leaves.add(leaf)
            else:
                unknown_leaves.add(leaf)
        else:
            unknown_leaves.add(leaf)
    unions = _UnionFind()
    for left, right, label in edge_labels:
        if label != SAME:
            continue
        if left in safe_leaves and right in safe_leaves:
            if leaf_root[left] != leaf_root[right]:
                raise ValueError("same join crosses root scope")
            unions.union(left, right)

    leaf_component: dict[str, str] = {}
    for leaf in sorted(safe_leaves):
        members = sorted(
            candidate
            for candidate in safe_leaves
            if unions.find(candidate) == unions.find(leaf)
        )
        leaf_component[leaf] = _stable_id("lineage", *members)
    fragment_runs: dict[str, list[tuple[str, list[int]]]] = {}
    for leaf in sorted(fragment_leaves):
        leaf_rows = sorted(
            (row for row in provisional_rows if str(row["source_leaf_track_atom_id"]) == leaf),
            key=lambda row: int(row["frame_idx"]),
        )
        pairs = sorted(terminal_pairs[leaf])
        if len(leaf_rows) != len(pairs) + 1:
            raise ValueError(f"terminal pair coverage mismatch: {leaf}")
        runs: list[tuple[str, list[int]]] = []
        current = [int(leaf_rows[0]["frame_idx"])]
        for index, (left, right, label) in enumerate(pairs):
            if (
                left != int(leaf_rows[index]["frame_idx"])
                or right != int(leaf_rows[index + 1]["frame_idx"])
            ):
                raise ValueError(f"terminal pair anchors mismatch: {leaf}")
            if label == "different_identity":
                runs.append(("split", current))
                current = [int(leaf_rows[index + 1]["frame_idx"])]
            elif label == "same_identity":
                current.append(int(leaf_rows[index + 1]["frame_idx"]))
            else:
                raise ValueError(f"terminal pair has unsafe label: {leaf}")
        runs.append(("split", current))
        if len(runs) < 2:
            raise ValueError(f"terminal-split leaf lacks fragments: {leaf}")
        fragment_runs[leaf] = [
            (_stable_id("terminal", leaf, *frames), frames) for _, frames in runs
        ]

    out_rows: list[dict] = []
    component_members: dict[str, dict] = {}

    def assign(row: dict, component_id: str, source: str) -> None:
        updated = {
            **row,
            "atom_state": "gold_component",
            "identity_assignment_status": "gold_reviewed_component",
            "identity_component_id": component_id,
            "identity_eligible": False,
            "review_tier": REVIEW_TIER,
            "track_atom_id": component_id,
            "tracklet_key": component_id,
            "training_allowed": False,
        }
        out_rows.append(updated)
        member = component_members.setdefault(
            component_id,
            {
                "frames": [],
                "source": source,
                "source_tracklet_keys": set(),
                "unit_ids": set(),
            },
        )
        member["frames"].append(int(row["frame_idx"]))
        member["source_tracklet_keys"].add(str(row["source_tracklet_key"]))
        member["unit_ids"].add(str(row["source_leaf_track_atom_id"]))

    def to_unknown(row: dict) -> None:
        out_rows.append(
            {
                **row,
                "atom_state": "unknown_transition",
                "identity_assignment_status": "unknown_transition",
                "identity_component_id": None,
                "identity_eligible": False,
                "track_atom_id": None,
                "tracklet_key": None,
                "training_allowed": False,
            }
        )

    for row in provisional_rows:
        leaf = str(row["source_leaf_track_atom_id"])
        if leaf in safe_leaves:
            assign(row, leaf_component[leaf], "lineage")
        elif leaf in fragment_leaves:
            frame_idx = int(row["frame_idx"])
            run_id = next(
                (run[0] for run in fragment_runs[leaf] if frame_idx in run[1]),
                None,
            )
            if run_id is None:
                raise ValueError(f"terminal fragment lacks frame: {leaf} {frame_idx}")
            assign(row, run_id, "terminal_fragment")
        else:
            to_unknown(row)

    # --- 生产 tracklets:纯轨迹组件 / localized 组件 / 其余 unknown ---
    production_rows = [
        row
        for row in load_jsonl(tracklets)
        if window_start <= int(row["frame_idx"]) <= window_end
    ]
    root_and_localized = set(root_tracks) | set(localized_tracks)
    seen_pure_tracks: set[str] = set()
    for row in production_rows:
        key = f"{row['shot_id']}:{row['tracklet_id']}"
        if key in root_and_localized:
            continue  # root 行已由 provisional 重放覆盖
        purity = track_purity.get(key)
        normalized = {
            "atom_state": None,
            "cls": row.get("cls"),
            "court_x": row.get("court_x"),
            "court_y": row.get("court_y"),
            "frame_idx": int(row["frame_idx"]),
            "identity_assignment_status": None,
            "identity_component_id": None,
            "identity_eligible": False,
            "obj_id": int(row["tracklet_id"]),
            "score": row.get("score"),
            "shot_id": int(row["shot_id"]),
            "source_leaf_track_atom_id": key,
            "source_root_track_atom_id": key,
            "source_tracklet_key": key,
            "team_id": row.get("team_id"),
            "track_atom_id": None,
            "tracklet_id": int(row["tracklet_id"]),
            "tracklet_key": None,
            "training_allowed": False,
            "x1": row.get("x1"),
            "x2": row.get("x2"),
            "y1": row.get("y1"),
            "y2": row.get("y2"),
        }
        if purity == PURE:
            component_id = _stable_id("whole-track", key)
            seen_pure_tracks.add(key)
            assign(normalized, component_id, "whole_track_pure")
        else:
            if purity is None:
                normalized["atom_state"] = "unknown_transition"
            to_unknown(normalized)

    # --- localized 1:35:Gold pure atom 各自成组件 ---
    atom_ranges = {
        atom_id: (int(atom["first_frame"]), int(atom["last_frame"]))
        for atom_id, atom in localized_atoms.items()
    }
    localized_components: dict[str, str] = {}
    for atom_id in sorted(atom_ranges):
        purity = localized_purity.get(atom_id)
        if purity is None:
            raise ValueError(f"localized atom lacks gold purity: {atom_id}")
        if purity == PURE:
            localized_components[atom_id] = _stable_id("localized", atom_id)
    for row in production_rows:
        key = f"{row['shot_id']}:{row['tracklet_id']}"
        if key not in localized_tracks:
            continue
        frame_idx = int(row["frame_idx"])
        matched = None
        candidates = [
            (atom_id, atom)
            for atom_id, atom in localized_atoms.items()
            if str(atom["source_tracklet_key"]) == key
        ]
        candidates.sort(
            key=lambda item: atom_ranges[item[0]][1] - atom_ranges[item[0]][0]
        )
        for atom_id, atom in candidates:
            first, last = atom_ranges[atom_id]
            if first <= frame_idx <= last:
                matched = atom_id
                break
        if matched is None or matched not in localized_components:
            continue  # 不在 Gold pure atom 覆盖内的观察由 root/localized unknown 处理
        normalized = {
            "atom_state": None,
            "cls": row.get("cls"),
            "court_x": row.get("court_x"),
            "court_y": row.get("court_y"),
            "frame_idx": frame_idx,
            "identity_assignment_status": None,
            "identity_component_id": None,
            "identity_eligible": False,
            "obj_id": int(row["tracklet_id"]),
            "score": row.get("score"),
            "shot_id": int(row["shot_id"]),
            "source_leaf_track_atom_id": matched,
            "source_root_track_atom_id": key,
            "source_tracklet_key": key,
            "team_id": row.get("team_id"),
            "track_atom_id": None,
            "tracklet_id": int(row["tracklet_id"]),
            "tracklet_key": None,
            "training_allowed": False,
            "x1": row.get("x1"),
            "x2": row.get("x2"),
            "y1": row.get("y1"),
            "y2": row.get("y2"),
        }
        assign(normalized, localized_components[matched], "localized_pure")

    # localized 覆盖外的观察 → unknown(含 root/localized track 的未覆盖帧)
    covered = {
        (int(row["shot_id"]), int(row["tracklet_id"]), int(row["frame_idx"]))
        for row in out_rows
    }
    for row in production_rows:
        token = (int(row["shot_id"]), int(row["tracklet_id"]), int(row["frame_idx"]))
        if token in covered:
            continue
        to_unknown(
            {
                "atom_state": "unknown_transition",
                "cls": row.get("cls"),
                "court_x": row.get("court_x"),
                "court_y": row.get("court_y"),
                "frame_idx": int(row["frame_idx"]),
                "identity_assignment_status": "unknown_transition",
                "identity_component_id": None,
                "identity_eligible": False,
                "obj_id": int(row["tracklet_id"]),
                "score": row.get("score"),
                "shot_id": int(row["shot_id"]),
                "source_leaf_track_atom_id": None,
                "source_root_track_atom_id": f"{row['shot_id']}:{row['tracklet_id']}",
                "source_tracklet_key": f"{row['shot_id']}:{row['tracklet_id']}",
                "team_id": row.get("team_id"),
                "track_atom_id": None,
                "tracklet_id": int(row["tracklet_id"]),
                "tracklet_key": None,
                "training_allowed": False,
                "x1": row.get("x1"),
                "x2": row.get("x2"),
                "y1": row.get("y1"),
                "y2": row.get("y2"),
            }
        )
        covered.add(token)

    total = len(production_rows)
    assigned = sum(1 for row in out_rows if row["identity_component_id"])
    unknown = total - assigned
    if len(out_rows) != total:
        raise ValueError(
            f"observation coverage mismatch: wrote {len(out_rows)} of {total}"
        )

    components = []
    for component_id, member in sorted(component_members.items()):
        frames = sorted(member["frames"])
        if len(member["source_tracklet_keys"]) != 1:
            raise ValueError(f"component crosses raw track: {component_id}")
        components.append(
            {
                "first_frame": frames[0],
                "frame_indices": frames,
                "gold_eligible": True,
                "identity_component_id": component_id,
                "identity_eligible": False,
                "last_frame": frames[-1],
                "observation_count": len(frames),
                "provisional_single_review": False,
                "review_tier": REVIEW_TIER,
                "source": member["source"],
                "source_tracklet_keys": sorted(member["source_tracklet_keys"]),
                "training_allowed": False,
                "unit_ids": sorted(member["unit_ids"]),
            }
        )

    summary = {
        "assigned_observations": assigned,
        "dropped_observations": 0,
        "gold_identity_components": len(components),
        "held_uncertain_observations": unknown,
        "lineage_root_tracks": len(root_tracks),
        "localized_pure_components": len(localized_components),
        "total_observations": total,
        "unknown_observations": unknown,
        "whole_track_pure_components": len(seen_pure_tracks),
    }
    if assigned + unknown != total:
        raise ValueError("observation conservation failed")

    output.mkdir(parents=True)
    rows_path = output / "component_tracklets.jsonl"
    write_jsonl(rows_path, out_rows)
    report = {
        "advisory_only": True,
        "components": components,
        "gold_eligible": True,
        "identity_eligible": False,
        "production_change_allowed": False,
        "provisional_single_review": False,
        "review_tier": REVIEW_TIER,
        "schema_version": 1,
        "summary": summary,
        "training_allowed": False,
    }
    report_path = output / "identity_components.json"
    write_json(report_path, report)
    manifest = {
        "advisory_only": True,
        "inputs": {
            "component_result": (
                {
                    "path": str(component_result / "component_tracklets.jsonl"),
                    "sha256": sha256_file(
                        component_result / "component_tracklets.jsonl"
                    ),
                }
                if component_result is not None
                else None
            ),
            "gold_labels": {
                "path": str(gold_labels / "gold_labels.jsonl"),
                "sha256": sha256_file(gold_labels / "gold_labels.jsonl"),
            },
            "localized_manifest": (
                {
                    "path": str(localized_manifest),
                    "sha256": sha256_file(localized_manifest),
                }
                if localized_manifest is not None
                else None
            ),
            "tracklets": {"path": str(tracklets), "sha256": sha256_file(tracklets)},
        },
        "outputs": {
            "component_tracklets.jsonl": sha256_file(rows_path),
            "identity_components.json": sha256_file(report_path),
        },
        "provisional_single_review": False,
        "review_tier": REVIEW_TIER,
        "schema_version": 1,
        "summary": summary,
        "training_allowed": False,
    }
    write_json(output / "manifest.json", manifest)
    return manifest


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gold-labels", required=True, type=Path)
    parser.add_argument("--component-result", type=Path, default=None)
    parser.add_argument("--tracklets", required=True, type=Path)
    parser.add_argument("--review-packages", required=True, type=Path)
    parser.add_argument("--localized-manifest", type=Path, default=None)
    parser.add_argument("--frame-start", type=int, default=None)
    parser.add_argument("--frame-end", type=int, default=None)
    parser.add_argument("--output", required=True, type=Path)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        manifest = replay_gold_components(
            gold_labels=args.gold_labels,
            component_result=args.component_result,
            tracklets=args.tracklets,
            review_packages=args.review_packages,
            localized_manifest=args.localized_manifest,
            output=args.output,
            frame_start=args.frame_start,
            frame_end=args.frame_end,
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
