"""Assemble a temporal identity-pair ledger from gold review labels.

The simultaneous-component benchmark only contains *simultaneous* hard
negatives (two players visible in the same frame).  Production merge risk is
the opposite case: two non-overlapping track segments (a player leaves, another
enters).  Gold dual-review labels for exactly those pairs already exist, spread
across review families (candidate / impure-boundary / lineage-followup /
terminal-adjacent / zone-adjacent).  This script resolves each label to the two
concrete track segments it refers to.

Resolution: every review package stores a ``private_manifest.jsonl`` row per
review_id with ``tracklet_key`` + ``event_kind`` + anchors.  Tracklet keys are
raw (``<shot>:<id>`` → production-tracklets.jsonl), ``integrity-root-*`` or
``purity-segment-*`` (→ components-gold-v1/component_tracklets.jsonl via
source_root_track_atom_id / source_leaf_track_atom_id).  Segments are split at
the anchors: left = frames <= left_anchor, right = frames >= right_anchor.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

REPO = Path(__file__).resolve().parents[4]
OUTPUTS = REPO / "outputs"

GOLD_DIRS = {
    "test3": "gold-cba-test3-500",
    "test4": "gold-cba-test4-shot4",
    "test5": "gold-cba-test5",
    "test6": "gold-cba-test6",
    "test7": "gold-cba-test7",
    "test8": "gold-cba-test8",
    "test9": "gold-cba-test9",
}
IDENTITY_LABELS = {"same_identity", "different_identity"}
RAW_KEY = re.compile(r"^\d+:\d+$")


def _load_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    with open(path) as fh:
        return [json.loads(line) for line in fh if line.strip()]


def load_review_bindings(game_dir: Path) -> dict[str, dict]:
    """review_id -> binding from every review package of the game."""
    bindings: dict[str, dict] = {}
    for manifest in sorted(game_dir.glob("review-packages/*/private_manifest.jsonl")):
        for row in _load_jsonl(manifest):
            rid = row.get("review_id")
            if rid and rid not in bindings:
                bindings[rid] = {
                    "tracklet_key": row.get("tracklet_key"),
                    "event_kind": row.get("event_kind"),
                    "left_anchor": row.get("left_anchor"),
                    "right_anchor": row.get("right_anchor"),
                    "package": manifest.parent.name,
                }
    return bindings


def load_observations(game_dir: Path) -> dict[str, list[dict]]:
    """tracklet_key -> per-frame observations with boxes."""

    def _box(row: dict) -> dict:
        return {"frame_idx": row["frame_idx"], "x1": row["x1"], "y1": row["y1"],
                "x2": row["x2"], "y2": row["y2"], "score": row.get("score", 1.0)}

    obs: dict[str, list[dict]] = {}
    for row in _load_jsonl(game_dir / "production-tracklets.jsonl"):
        key = f"{row['shot_id']}:{row['tracklet_id']}"
        obs.setdefault(key, []).append(_box(row))
    # most games: components-gold-v1/; test3 vintage: lineage-components-gold-v1/
    component_rows = _load_jsonl(game_dir / "components-gold-v1" / "component_tracklets.jsonl")
    component_rows += _load_jsonl(game_dir / "lineage-components-gold-v1" / "component_tracklets.jsonl")
    for row in component_rows:
        for field in ("source_root_track_atom_id", "source_leaf_track_atom_id"):
            key = row.get(field)
            if key:
                obs.setdefault(key, []).append(_box(row))
    for rows in obs.values():
        rows.sort(key=lambda r: r["frame_idx"])
    return obs


def split_side(frames: list[dict], side: str, left_anchor: int | None, right_anchor: int | None) -> list[dict]:
    if side == "left":
        cut = left_anchor if left_anchor is not None else (right_anchor - 1 if right_anchor is not None else None)
        return [r for r in frames if cut is None or r["frame_idx"] <= cut]
    cut = right_anchor if right_anchor is not None else (left_anchor + 1 if left_anchor is not None else None)
    return [r for r in frames if cut is None or r["frame_idx"] >= cut]


def resolve_pair(binding: dict, observations: dict[str, list[dict]]) -> tuple[list[dict], list[dict], str | None]:
    key = binding["tracklet_key"]
    if not key:
        return [], [], "binding 缺 tracklet_key"
    frames = observations.get(key)
    if not frames:
        return [], [], f"找不到 {key} 的观测"
    if binding["event_kind"] not in ("contiguous_boundary", "gap_boundary"):
        return [], [], f"未知 event_kind={binding['event_kind']}"
    left = split_side(frames, "left", binding["left_anchor"], binding["right_anchor"])
    right = split_side(frames, "right", binding["left_anchor"], binding["right_anchor"])
    if not left or not right:
        return [], [], f"锚点切分后一侧为空 (left={len(left)} right={len(right)})"
    return left, right, None


def _segment(rows: list[dict]) -> dict:
    return {"first_frame": rows[0]["frame_idx"], "last_frame": rows[-1]["frame_idx"],
            "observation_count": len(rows), "observations": rows}


def build_game_ledger(game_dir: Path, game: str) -> tuple[list[dict], list[dict]]:
    bindings = load_review_bindings(game_dir)
    observations = load_observations(game_dir)
    ledger, unresolved = [], []
    for row in _load_jsonl(game_dir / "gold-labels-v1" / "gold_labels.jsonl"):
        if not (row.get("gold_eligible") and row.get("final_label") in IDENTITY_LABELS):
            continue
        rid = row["review_id"]
        binding = bindings.get(rid)
        if binding is None:
            unresolved.append({"game": game, "review_id": rid, "family": row["family"],
                               "reason": "review_id 无包绑定"})
            continue
        left, right, err = resolve_pair(binding, observations)
        if err:
            unresolved.append({"game": game, "review_id": rid, "family": row["family"],
                               "reason": err, "tracklet_key": binding["tracklet_key"]})
            continue
        ledger.append({
            "game": game,
            "review_id": rid,
            "family": row["family"],
            "label": row["final_label"],
            "tracklet_key": binding["tracklet_key"],
            "event_kind": binding["event_kind"],
            "left_anchor": binding["left_anchor"],
            "right_anchor": binding["right_anchor"],
            "left": _segment(left),
            "right": _segment(right),
        })
    return ledger, unresolved


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out-dir", type=Path, default=OUTPUTS / "feature-fit" / "temporal-pairs-v1")
    ap.add_argument("--games", default=",".join(GOLD_DIRS), type=lambda s: s.split(","))
    args = ap.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    all_ledger, all_unresolved = [], []
    for game in args.games:
        ledger, unresolved = build_game_ledger(OUTPUTS / GOLD_DIRS[game], game)
        all_ledger += ledger
        all_unresolved += unresolved
        same = sum(1 for r in ledger if r["label"] == "same_identity")
        print(f"{game}: resolved={len(ledger)} (same={same} diff={len(ledger)-same}) unresolved={len(unresolved)}")

    for name, rows in (("temporal-pairs-ledger.jsonl", all_ledger),
                       ("temporal-pairs-unresolved.jsonl", all_unresolved)):
        with (args.out_dir / name).open("w", encoding="utf-8") as fh:
            for row in rows:
                fh.write(json.dumps(row, ensure_ascii=False) + "\n")
    same = sum(1 for r in all_ledger if r["label"] == "same_identity")
    print(json.dumps({"total": len(all_ledger), "same": same,
                      "diff": len(all_ledger) - same, "unresolved": len(all_unresolved)}))


if __name__ == "__main__":
    main()
