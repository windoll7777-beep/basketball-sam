"""Conservatively cluster tracklets into game-level player identities."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from eval_basketball_attributes import similarity as attribute_similarity
from eval_tracklet_prototypes import similarity as kpr_similarity


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def overlaps(left: dict, right: dict) -> bool:
    return left["shot_id"] == right["shot_id"] and left["start_frame"] <= right["end_frame"] and right["start_frame"] <= left["end_frame"]


def pair_keys(row: dict) -> tuple[str, str]:
    if row.get("left_tracklet_key") and row.get("right_tracklet_key"):
        return row["left_tracklet_key"], row["right_tracklet_key"]
    left, right = row["pair_id"].split("__", 1)
    return left, right


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--summaries", required=True, type=Path)
    parser.add_argument("--base-association", required=True, type=Path)
    parser.add_argument("--kpr", required=True, type=Path)
    parser.add_argument("--attributes", required=True, type=Path)
    parser.add_argument("--pairs", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--qa-output", type=Path)
    parser.add_argument("--kpr-threshold", type=float, default=0.7710066437721252)
    parser.add_argument("--attribute-threshold", type=float, default=0.5726411321670715)
    parser.add_argument("--margin", type=float, default=0.03)
    args = parser.parse_args()
    summaries = {row["tracklet_key"]: row for row in read_jsonl(args.summaries)}
    base = {row["tracklet_key"]: row for row in read_jsonl(args.base_association)}
    kpr = {row["tracklet_key"]: row for row in read_jsonl(args.kpr)}
    attributes = {row["tracklet_key"]: row for row in read_jsonl(args.attributes)}
    reviewed_pairs = read_jsonl(args.pairs)
    forbidden_pairs = {
        frozenset(pair_keys(row))
        for row in reviewed_pairs
        if row.get("validity") == "exclude" or row.get("label") == "different"
    }
    confirmed_same = [
        pair_keys(row)
        for row in reviewed_pairs
        if row.get("validity") == "player_pair"
        and row.get("label") == "same"
        and "game-level identity clustering" in row.get("notes", "")
    ]
    keys = sorted(summaries, key=lambda key: (summaries[key]["start_frame"], key))
    parent = {key: key for key in keys}

    def find(key: str) -> str:
        while parent[key] != key:
            parent[key] = parent[parent[key]]
            key = parent[key]
        return key

    def union(left: str, right: str) -> None:
        left_root, right_root = find(left), find(right)
        if left_root != right_root:
            parent[left_root] = right_root

    def group_members(key: str) -> list[str]:
        root = find(key)
        return [candidate for candidate in keys if find(candidate) == root]

    def can_union(left: str, right: str) -> bool:
        if find(left) == find(right):
            return True
        left_group, right_group = group_members(left), group_members(right)
        teams = {summaries[key].get("team_id") for key in left_group + right_group if summaries[key].get("team_id")}
        return len(teams) <= 1 and not any(overlaps(summaries[a], summaries[b]) for a in left_group for b in right_group)

    by_base_id: dict[int, list[str]] = {}
    for key, row in base.items():
        by_base_id.setdefault(int(row["global_id"]), []).append(key)
    for group in by_base_id.values():
        for key in group[1:]:
            union(group[0], key)
    rejected_confirmed = []
    for left_key, right_key in confirmed_same:
        if left_key in summaries and right_key in summaries and can_union(left_key, right_key):
            union(left_key, right_key)
        elif left_key in summaries and right_key in summaries:
            rejected_confirmed.append({"left": left_key, "right": right_key, "reason": "group_overlap_or_team_conflict"})

    candidates: dict[str, list[tuple[float, str, dict]]] = {key: [] for key in keys}
    candidate_edges = []
    for index, left_key in enumerate(keys):
        if left_key not in kpr or left_key not in attributes:
            continue
        left = summaries[left_key]
        for right_key in keys[index + 1 :]:
            if right_key not in kpr or right_key not in attributes:
                continue
            if frozenset((left_key, right_key)) in forbidden_pairs:
                continue
            right = summaries[right_key]
            if find(left_key) == find(right_key) or left["shot_id"] == right["shot_id"] or left.get("team_id") != right.get("team_id") or overlaps(left, right):
                continue
            kpr_score = kpr_similarity(kpr[left_key], kpr[right_key], "medoid")
            attribute_score = attribute_similarity(attributes[left_key], attributes[right_key])
            if kpr_score is None or attribute_score is None:
                continue
            if kpr_score < args.kpr_threshold or attribute_score < args.attribute_threshold:
                continue
            score = min(kpr_score, attribute_score)
            evidence = {"kpr_score": kpr_score, "attribute_score": attribute_score, "score": score}
            candidates[left_key].append((score, right_key, evidence))
            candidates[right_key].append((score, left_key, evidence))
            candidate_edges.append({"left": left_key, "right": right_key, **evidence})

    accepted = []
    for left_key in keys:
        ranked = sorted(candidates[left_key], reverse=True)
        if not ranked:
            continue
        score, right_key, evidence = ranked[0]
        second_score = ranked[1][0] if len(ranked) > 1 else None
        right_ranked = sorted(candidates[right_key], reverse=True)
        if not right_ranked or right_ranked[0][1] != left_key:
            continue
        right_second = right_ranked[1][0] if len(right_ranked) > 1 else None
        if second_score is not None and score - second_score < args.margin:
            continue
        if right_second is not None and score - right_second < args.margin:
            continue
        if not can_union(left_key, right_key):
            continue
        if find(left_key) != find(right_key):
            union(left_key, right_key)
            accepted.append({"left": left_key, "right": right_key, **evidence})

    groups: dict[str, list[str]] = {}
    for key in keys:
        groups.setdefault(find(key), []).append(key)
    ordered = sorted(groups.values(), key=lambda group: min(summaries[key]["start_frame"] for key in group))
    identity_by_key = {key: identity_id for identity_id, group in enumerate(ordered, 1) for key in group}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w") as target:
        for key in keys:
            target.write(json.dumps({
                "tracklet_key": key,
                "identity_id": identity_by_key[key],
                "team_id": summaries[key].get("team_id"),
                "start_frame": summaries[key]["start_frame"],
                "end_frame": summaries[key]["end_frame"],
            }, ensure_ascii=False, sort_keys=True) + "\n")
    if args.qa_output is not None:
        accepted_pairs = {frozenset((row["left"], row["right"])) for row in accepted}
        args.qa_output.parent.mkdir(parents=True, exist_ok=True)
        with args.qa_output.open("w") as target:
            for row in sorted(candidate_edges, key=lambda item: (-item["score"], item["left"], item["right"])):
                row["status"] = "accepted" if frozenset((row["left"], row["right"])) in accepted_pairs else "uncertain"
                target.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
    print(json.dumps({"tracklets": len(keys), "identities": len(ordered), "confirmed_same": len(confirmed_same), "rejected_confirmed": rejected_confirmed, "forbidden_pairs": len(forbidden_pairs), "cross_shot_merges": len(accepted), "accepted_edges": accepted}, ensure_ascii=False), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
