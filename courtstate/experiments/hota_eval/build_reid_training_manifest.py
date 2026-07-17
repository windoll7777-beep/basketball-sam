"""Build a deterministic, identity-disjoint ReID training manifest.

Trusted identity labels may create training identities. Evaluation labels never
create identities: their ``different`` edges are safety constraints and their
``same`` edges remain held-out evaluation evidence.
"""
from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import subprocess
import sys
from collections import defaultdict
from pathlib import Path


SCHEMA_VERSION = 1
SPLITS = ("train", "validation", "test")


class UnionFind:
    def __init__(self, keys: set[str]) -> None:
        self.parent = {key: key for key in keys}

    def find(self, key: str) -> str:
        root = key
        while self.parent[root] != root:
            root = self.parent[root]
        while self.parent[key] != key:
            key, self.parent[key] = self.parent[key], root
        return root

    def union(self, left: str, right: str) -> None:
        left_root, right_root = self.find(left), self.find(right)
        if left_root == right_root:
            return
        low, high = sorted((left_root, right_root))
        self.parent[high] = low


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--clean-samples", required=True, type=Path)
    parser.add_argument("--dataset-root", required=True, type=Path)
    parser.add_argument("--identity-labels", action="append", default=[], type=Path)
    parser.add_argument("--evaluation-labels", action="append", default=[], type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--seed", type=int, default=198)
    parser.add_argument("--train-ratio", type=float, default=0.70)
    parser.add_argument("--validation-ratio", type=float, default=0.15)
    parser.add_argument("--test-ratio", type=float, default=0.15)
    parser.add_argument("--max-hard-negatives-per-frame", type=int, default=64)
    parser.add_argument("--data-license", default="internal-evaluation-only")
    parser.add_argument("--source-git-commit")
    return parser.parse_args()


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def tracklet_key(row: dict) -> str:
    return f"{int(row['shot_id'])}:{int(row['source_tracklet_id'])}"


def label_keys(row: dict) -> tuple[str, str]:
    left = row.get("left_tracklet_key")
    right = row.get("right_tracklet_key")
    if left and right:
        return str(left), str(right)
    pair_id = str(row["pair_id"])
    parts = pair_id.split("__", 1)
    if len(parts) != 2 or not all(parts):
        raise ValueError(f"invalid pair_id: {pair_id}")
    return parts[0], parts[1]


def valid_player_label(row: dict) -> str | None:
    if row.get("validity") not in (None, "player_pair"):
        return None
    label = row.get("label")
    return str(label).lower() if label in ("same", "different", "uncertain") else None


def stable_identity_id(keys: list[str]) -> str:
    payload = "|".join(sorted(keys)).encode()
    return f"identity-{hashlib.sha256(payload).hexdigest()[:12]}"


def stable_order_key(seed: int, identity_id: str) -> str:
    return hashlib.sha256(f"{seed}:{identity_id}".encode()).hexdigest()


def anchor_bundle_key(seed: int, pair_ids: tuple[str, str]) -> str:
    return hashlib.sha256(f"{seed}:{'|'.join(pair_ids)}".encode()).hexdigest()


def choose_split_anchors(
    identities: list[dict],
    evaluation_edges: list[dict],
    seed: int,
    targets: dict[str, float],
) -> dict[str, dict]:
    identity_by_id = {row["identity_id"]: row for row in identities}
    by_label = {
        label: [row for row in evaluation_edges if row["label"] == label]
        for label in ("same", "different")
    }
    bundles = []
    for same_edge, different_edge in itertools.product(by_label["same"], by_label["different"]):
        identity_ids = sorted(set(same_edge["identity_ids"] + different_edge["identity_ids"]))
        if any(identity_id not in identity_by_id for identity_id in identity_ids):
            continue
        pair_ids = tuple(sorted((same_edge["pair_id"], different_edge["pair_id"])))
        bundles.append(
            {
                "identity_ids": identity_ids,
                "pair_ids": list(pair_ids),
                "sample_count": sum(identity_by_id[identity_id]["sample_count"] for identity_id in identity_ids),
                "stable_key": anchor_bundle_key(seed, pair_ids),
            }
        )
    bundles.sort(key=lambda row: (row["stable_key"], row["pair_ids"]))
    candidates = []
    for validation in bundles:
        validation_ids = set(validation["identity_ids"])
        for test in bundles:
            test_ids = set(test["identity_ids"])
            if validation_ids & test_ids or len(validation_ids | test_ids) >= len(identities):
                continue
            balance_error = (
                abs(validation["sample_count"] - targets["validation"]) / targets["validation"]
                + abs(test["sample_count"] - targets["test"]) / targets["test"]
            )
            candidates.append(
                (
                    validation["sample_count"] + test["sample_count"],
                    len(validation_ids | test_ids),
                    balance_error,
                    validation["stable_key"],
                    test["stable_key"],
                    validation,
                    test,
                )
            )
    if not candidates:
        return {}
    _, _, _, _, _, validation, test = min(candidates)
    return {"validation": validation, "test": test}


def assigned_edge_gain(
    identity_id: str,
    split: str,
    evaluation_edges: list[dict],
    assigned_splits: dict[str, str],
) -> int:
    gain = 0
    for edge in evaluation_edges:
        if identity_id not in edge["identity_ids"]:
            continue
        other_ids = [candidate for candidate in edge["identity_ids"] if candidate != identity_id]
        if other_ids and all(assigned_splits.get(candidate) == split for candidate in other_ids):
            gain += 1
    return gain


def assign_splits(
    identities: list[dict],
    seed: int,
    ratios: dict[str, float],
    evaluation_edges: list[dict] | None = None,
) -> dict[str, dict]:
    total_ratio = sum(ratios.values())
    if abs(total_ratio - 1.0) > 1e-9 or any(value <= 0 for value in ratios.values()):
        raise ValueError(f"split ratios must be positive and sum to 1, got {ratios}")
    evaluation_edges = evaluation_edges or []
    edge_degree = {
        row["identity_id"]: sum(row["identity_id"] in edge["identity_ids"] for edge in evaluation_edges)
        for row in identities
    }
    ordered = sorted(
        identities,
        key=lambda row: (
            -edge_degree[row["identity_id"]],
            -row["sample_count"],
            stable_order_key(seed, row["identity_id"]),
        ),
    )
    total_samples = sum(row["sample_count"] for row in ordered)
    targets = {split: ratios[split] * total_samples for split in SPLITS}
    assigned = {split: 0 for split in SPLITS}
    anchors = choose_split_anchors(identities, evaluation_edges, seed, targets)
    anchored_ids = set()
    assigned_splits = {}
    identity_by_id = {row["identity_id"]: row for row in identities}
    for split, anchor in anchors.items():
        for identity_id in anchor["identity_ids"]:
            row = identity_by_id[identity_id]
            row["split"] = split
            assigned[split] += row["sample_count"]
            anchored_ids.add(identity_id)
            assigned_splits[identity_id] = split
    for row in (row for row in ordered if row["identity_id"] not in anchored_ids):
        split = min(
            SPLITS,
            key=lambda candidate: (
                max(0.0, assigned[candidate] + row["sample_count"] - targets[candidate]) / targets[candidate],
                -assigned_edge_gain(
                    row["identity_id"], candidate, evaluation_edges, assigned_splits
                ),
                (assigned[candidate] + row["sample_count"]) / targets[candidate],
                SPLITS.index(candidate),
            ),
        )
        row["split"] = split
        assigned[split] += row["sample_count"]
        assigned_splits[row["identity_id"]] = split

    if len(ordered) >= len(SPLITS):
        counts = {split: sum(row["split"] == split for row in ordered) for split in SPLITS}
        for empty_split in (split for split in SPLITS if counts[split] == 0):
            donor = max(SPLITS, key=lambda split: counts[split])
            candidates = [row for row in ordered if row["split"] == donor]
            moved = min(candidates, key=lambda row: (row["sample_count"], row["identity_id"]))
            moved["split"] = empty_split
            counts[donor] -= 1
            counts[empty_split] += 1
    return anchors


def deduplicate_labels(sources: list[tuple[str, Path, list[dict]]]) -> tuple[list[dict], list[dict]]:
    by_pair: dict[str, dict] = {}
    superseded = []
    for role, path, rows in sources:
        for row in rows:
            label = valid_player_label(row)
            if label is None:
                continue
            left, right = label_keys(row)
            pair_id = "__".join(sorted((left, right)))
            normalized = {
                "pair_id": pair_id,
                "left_tracklet_key": left,
                "right_tracklet_key": right,
                "label": label,
                "source_role": role,
                "source_path": str(path),
            }
            previous = by_pair.get(pair_id)
            if previous and previous["label"] != label:
                if previous["source_role"] == role:
                    raise ValueError(f"conflicting {role} labels for {pair_id}: {previous['label']} vs {label}")
                identity_row = previous if previous["source_role"] == "identity" else normalized
                evaluation_row = normalized if previous["source_role"] == "identity" else previous
                superseded.append(
                    {
                        "pair_id": pair_id,
                        "kept_label": identity_row["label"],
                        "kept_source": identity_row["source_path"],
                        "superseded_label": evaluation_row["label"],
                        "superseded_source": evaluation_row["source_path"],
                    }
                )
                by_pair[pair_id] = identity_row
                continue
            if previous is None or role == "identity":
                by_pair[pair_id] = normalized
    return sorted(by_pair.values(), key=lambda row: row["pair_id"]), sorted(superseded, key=lambda row: row["pair_id"])


def build_manifest(
    clean_samples: list[dict],
    identity_labels: list[tuple[Path, list[dict]]],
    evaluation_labels: list[tuple[Path, list[dict]]],
    dataset_root: Path,
    seed: int,
    ratios: dict[str, float],
    max_hard_negatives_per_frame: int,
) -> tuple[list[dict], list[dict], list[dict], list[dict], dict]:
    samples_by_tracklet: dict[str, list[dict]] = defaultdict(list)
    for sample in clean_samples:
        if not sample.get("appearance_update_allowed", True):
            continue
        samples_by_tracklet[tracklet_key(sample)].append(sample)
    keys = set(samples_by_tracklet)
    union = UnionFind(keys)

    sources = (
        [("identity", path, rows) for path, rows in identity_labels]
        + [("evaluation", path, rows) for path, rows in evaluation_labels]
    )
    labels, superseded_labels = deduplicate_labels(sources)
    for label in labels:
        if label["source_role"] != "identity" or label["label"] != "same":
            continue
        left, right = label["left_tracklet_key"], label["right_tracklet_key"]
        if left in keys and right in keys:
            union.union(left, right)

    component_keys: dict[str, list[str]] = defaultdict(list)
    for key in sorted(keys):
        component_keys[union.find(key)].append(key)

    different_edges = {
        frozenset((row["left_tracklet_key"], row["right_tracklet_key"]))
        for row in labels
        if row["label"] == "different"
    }
    identities: list[dict] = []
    rejected: list[dict] = []
    tracklet_to_identity: dict[str, str] = {}
    for members in component_keys.values():
        member_set = set(members)
        component_samples = [sample for key in members for sample in samples_by_tracklet[key]]
        teams = sorted({str(sample["team_id"]) for sample in component_samples if sample.get("team_id") is not None})
        shots = sorted({int(sample["shot_id"]) for sample in component_samples})
        reasons = []
        conflicting_edges = sorted("__".join(sorted(edge)) for edge in different_edges if edge <= member_set)
        if conflicting_edges:
            reasons.append(f"different_edge={','.join(conflicting_edges)}")
        if len(teams) > 1:
            reasons.append(f"team_conflict={','.join(teams)}")
        frame_tracklets: dict[int, set[str]] = defaultdict(set)
        for sample in component_samples:
            frame_tracklets[int(sample["frame_idx"])].add(tracklet_key(sample))
        overlap_frames = sorted(frame for frame, frame_keys in frame_tracklets.items() if len(frame_keys) > 1)
        if overlap_frames:
            reasons.append("same_frame_conflict=" + ",".join(map(str, overlap_frames[:20])))
        identity_id = stable_identity_id(members)
        row = {
            "identity_id": identity_id,
            "tracklet_keys": sorted(members),
            "teams": teams,
            "shots": shots,
            "sample_count": len(component_samples),
            "trainable": len(component_samples) >= 2,
        }
        if reasons:
            rejected.append(row | {"rejection_reasons": reasons})
            continue
        identities.append(row)
        for key in members:
            tracklet_to_identity[key] = identity_id

    evaluation_edges = []
    for row in labels:
        if row["source_role"] != "evaluation" or row["label"] not in ("same", "different"):
            continue
        left_id = tracklet_to_identity.get(row["left_tracklet_key"])
        right_id = tracklet_to_identity.get(row["right_tracklet_key"])
        if left_id is None or right_id is None:
            continue
        evaluation_edges.append(
            {
                "pair_id": row["pair_id"],
                "label": row["label"],
                "identity_ids": sorted(set((left_id, right_id))),
            }
        )
    split_anchors = assign_splits(identities, seed, ratios, evaluation_edges)
    identity_by_id = {row["identity_id"]: row for row in identities}

    samples: list[dict] = []
    for key, source_rows in sorted(samples_by_tracklet.items()):
        identity_id = tracklet_to_identity.get(key)
        if identity_id is None:
            continue
        identity = identity_by_id[identity_id]
        for row in sorted(source_rows, key=lambda sample: (int(sample["frame_idx"]), str(sample["sample_id"]))):
            samples.append(
                row
                | {
                    "tracklet_key": key,
                    "identity_id": identity_id,
                    "split": identity["split"],
                    "image_path": str(dataset_root / row["masked_crop_path"]),
                }
            )

    samples_by_frame_team: dict[tuple[int, str], list[dict]] = defaultdict(list)
    for sample in samples:
        if sample["split"] == "train" and sample.get("team_id") is not None:
            samples_by_frame_team[(int(sample["frame_idx"]), str(sample["team_id"]))].append(sample)
    hard_negatives = []
    for (frame_idx, team_id), frame_rows in sorted(samples_by_frame_team.items()):
        candidates = []
        for left, right in itertools.combinations(sorted(frame_rows, key=lambda row: row["sample_id"]), 2):
            if left["identity_id"] != right["identity_id"]:
                candidates.append(
                    {
                        "left_sample_id": left["sample_id"],
                        "right_sample_id": right["sample_id"],
                        "left_identity_id": left["identity_id"],
                        "right_identity_id": right["identity_id"],
                        "frame_idx": frame_idx,
                        "team_id": team_id,
                        "reason": "same_frame_same_team",
                    }
                )
        hard_negatives.extend(candidates[:max_hard_negatives_per_frame])

    evaluation_pairs = []
    for row in labels:
        left_id = tracklet_to_identity.get(row["left_tracklet_key"])
        right_id = tracklet_to_identity.get(row["right_tracklet_key"])
        if left_id is None or right_id is None:
            pair_split, status = None, "missing_clean_identity"
        else:
            left_split = identity_by_id[left_id]["split"]
            right_split = identity_by_id[right_id]["split"]
            pair_split = left_split if left_split == right_split else None
            status = "eligible" if pair_split else "cross_split"
        evaluation_pairs.append(
            row
            | {
                "left_identity_id": left_id,
                "right_identity_id": right_id,
                "split": pair_split,
                "status": status,
            }
        )

    audit = {
        "input_clean_samples": len(clean_samples),
        "accepted_samples": len(samples),
        "accepted_identities": len(identities),
        "rejected_identities": len(rejected),
        "trusted_same_edges": sum(row["source_role"] == "identity" and row["label"] == "same" for row in labels),
        "different_edges": sum(row["label"] == "different" for row in labels),
        "evaluation_pairs": len(evaluation_pairs),
        "eligible_evaluation_pairs": sum(row["status"] == "eligible" for row in evaluation_pairs),
        "cross_split_evaluation_pairs": sum(row["status"] == "cross_split" for row in evaluation_pairs),
        "superseded_label_conflicts": len(superseded_labels),
        "hard_negatives": len(hard_negatives),
        "splits": {
            split: {
                "identities": sum(row["split"] == split for row in identities),
                "samples": sum(row["split"] == split for row in samples),
            }
            for split in SPLITS
        },
    }
    return identities, samples, hard_negatives, evaluation_pairs, {
        "audit": audit,
        "split_strategy": "identity-disjoint-evaluation-stratified-v2",
        "split_anchors": split_anchors,
        "rejected_identities": rejected,
        "superseded_labels": superseded_labels,
    }


def write_jsonl(path: Path, rows: list[dict]) -> None:
    with path.open("w") as target:
        for row in rows:
            target.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")


def git_commit() -> str | None:
    result = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=False)
    return result.stdout.strip() if result.returncode == 0 else None


def main() -> int:
    args = parse_args()
    if args.max_hard_negatives_per_frame < 1:
        raise ValueError("--max-hard-negatives-per-frame must be positive")
    target_files = ("identities.jsonl", "samples.jsonl", "hard_negatives.jsonl", "evaluation_pairs.jsonl", "manifest.json")
    if args.output.exists() and any((args.output / name).exists() for name in target_files):
        raise FileExistsError(f"refusing to overwrite existing manifest: {args.output}")
    clean_samples = read_jsonl(args.clean_samples)
    identity_labels = [(path, read_jsonl(path)) for path in args.identity_labels]
    evaluation_labels = [(path, read_jsonl(path)) for path in args.evaluation_labels]
    ratios = {"train": args.train_ratio, "validation": args.validation_ratio, "test": args.test_ratio}
    identities, samples, hard_negatives, evaluation_pairs, details = build_manifest(
        clean_samples,
        identity_labels,
        evaluation_labels,
        args.dataset_root,
        args.seed,
        ratios,
        args.max_hard_negatives_per_frame,
    )
    args.output.mkdir(parents=True, exist_ok=True)
    write_jsonl(args.output / "identities.jsonl", identities)
    write_jsonl(args.output / "samples.jsonl", samples)
    write_jsonl(args.output / "hard_negatives.jsonl", hard_negatives)
    write_jsonl(args.output / "evaluation_pairs.jsonl", evaluation_pairs)
    manifest = {
        "schema_version": SCHEMA_VERSION,
        "git_commit": args.source_git_commit or git_commit(),
        "seed": args.seed,
        "split_ratios": ratios,
        "data_license": args.data_license,
        "dataset_root": str(args.dataset_root),
        "clean_samples": str(args.clean_samples),
        "clean_samples_sha256": sha256(args.clean_samples),
        "identity_labels": [{"path": str(path), "sha256": sha256(path)} for path in args.identity_labels],
        "evaluation_labels": [{"path": str(path), "sha256": sha256(path)} for path in args.evaluation_labels],
        "max_hard_negatives_per_frame": args.max_hard_negatives_per_frame,
        **details,
    }
    (args.output / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True) + "\n")
    print(json.dumps(manifest["audit"], ensure_ascii=False, sort_keys=True), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
