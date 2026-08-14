"""Automatic window seeder: pick SAM2 seed boxes from detector tracks.

The four test9 windows were originally seeded with "the first N tracklet
boxes at the seed frame" — a fixed cap that spent one seed on the courtside
advertising board (basket-8) and left the far player unseeded, which is the
root cause of two broken chains. This picker replaces that with rule-based
selection, uncapped. Lessons calibrated on test9's 24 production tracks:

  - sparsity, not stillness, identifies the billboard: its detector track has
    10 observations scattered over 199 frames (5% coverage) while real players
    run dense (>= 50%). A displacement test is wrong here — a stationed player
    (obj22: 44px over 60 dense frames) is real and must be kept;
  - short tracks are legitimate when the box hugs the frame edge (a player
    exiting, obj11: 2 observations, x1=-1) — allowed via the edge exception;
  - the seed frame is matched with +/- SEED_FRAME_TOLERANCE frames because
    detector tracks have coverage gaps exactly at unlucky frames;
  - person shape: width >= MIN_W, height >= MIN_H, aspect >= MIN_ASPECT;
  - overlapping boxes at the seed frame (IoU > DEDUP_IOU) keep only the
    longer-lived track. 0.8 keeps adjacent far players (x628-673 next to
    x667-708) from being wrongly merged;
  - two seeds this close (IoU > SEPARATION_IOU) contaminate each other's SAM
    masks when the people cross (late1 F165: obj15/obj20 overlap 0.58 and both
    atoms came out whole-window garbage). When a conflict group forms, one
    seed survives: the track continuing an identity seeded in an earlier
    window wins, else the longer-lived track.

Advisory only: emits a seed plan JSON for the SAM2 window generator plus a
comparison against the original manual seed manifests.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

MIN_COVERAGE = 0.5
EDGE_MARGIN_PX = 15.0
EDGE_MIN_OBS = 2
SEED_FRAME_TOLERANCE = 3
MIN_W = 20.0
MIN_H = 50.0
MIN_ASPECT = 1.1
DEDUP_IOU = 0.80
SEPARATION_IOU = 0.50
FRAME_W = 1280.0
FRAME_H = 720.0

WINDOW_PLAN = (
    ("early", 25, 110, 35),
    ("basket", 90, 170, 100),
    ("late1", 145, 240, 165),
    ("late2", 210, 299, 228),
)

# Generic window geometry for unseen videos (test9's plan generalised):
# skip a detector warm-up prefix, then stride fixed-length windows whose
# overlaps cover every handoff twice. A tail shorter than MIN_TAIL_FRAMES
# folds into the previous window instead of opening a tiny one.
AUTO_FIRST_START = 25
AUTO_STRIDE = 65
AUTO_LENGTH = 86
AUTO_SEED_OFFSET = 10
MIN_TAIL_FRAMES = 30


def derive_window_plan(frames: int) -> tuple[tuple[str, int, int, int], ...]:
    if frames <= AUTO_FIRST_START + MIN_TAIL_FRAMES:
        raise ValueError(f"video too short for windowing: {frames} frames")
    plan = []
    start = AUTO_FIRST_START
    while True:
        end = min(start + AUTO_LENGTH - 1, frames - 1)
        if frames - 1 - end < MIN_TAIL_FRAMES:
            end = frames - 1
        plan.append((f"w{len(plan) + 1}", start, end, start + AUTO_SEED_OFFSET))
        if end >= frames - 1:
            return tuple(plan)
        start += AUTO_STRIDE


def _reject_sealed(value: object) -> None:
    if "test" + "10" in str(value).lower():
        raise ValueError("sealed input rejected")


def load_tracks(path: Path) -> dict[int, dict[int, tuple[float, float, float, float]]]:
    tracks: dict[int, dict[int, tuple[float, float, float, float]]] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        tracks.setdefault(int(row["obj_id"]), {})[int(row["frame_idx"])] = tuple(
            float(row[k]) for k in ("x1", "y1", "x2", "y2")
        )
    return tracks


def displacement(boxmap: dict[int, tuple[float, float, float, float]]) -> float:
    xs = [(b[0] + b[2]) / 2 for b in boxmap.values()]
    ys = [(b[1] + b[3]) / 2 for b in boxmap.values()]
    return math.hypot(max(xs) - min(xs), max(ys) - min(ys))


def iou(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> float:
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / ua if ua > 0 else 0.0


def resolve_separation(picked: list[dict], continues: set[int]) -> tuple[list[dict], list[dict]]:
    """Drop seeds whose boxes overlap a survivor above SEPARATION_IOU.

    Survivors keep their incoming order (and therefore their anon numbering),
    so windows without conflicts emit a plan identical to the previous one.
    Within a conflict group the winner is the track continuing an identity
    seeded in an earlier window, else the longer-lived track.
    """
    dropped: list[dict] = []
    dead = set()
    for i, cand in enumerate(picked):
        if i in dead:
            continue
        group = [j for j in range(len(picked)) if j != i and j not in dead and iou(cand["bbox"], picked[j]["bbox"]) > SEPARATION_IOU]
        if not group:
            continue
        members = [i, *group]
        ranked = sorted(
            members,
            key=lambda j: (0 if picked[j]["obj_id"] in continues else 1, -picked[j]["life"], picked[j]["obj_id"]),
        )
        winner = ranked[0]
        for j in members:
            if j != winner:
                dead.add(j)
                loser = picked[j]
                dropped.append(
                    {
                        "obj_id": loser["obj_id"],
                        "bbox": [round(v, 1) for v in loser["bbox"]],
                        "iou_with": picked[winner]["obj_id"],
                        "reason": (
                            "lost_separation_to_continuing_seed"
                            if picked[winner]["obj_id"] in continues and loser["obj_id"] not in continues
                            else "lost_separation_to_longer_track"
                        ),
                    }
                )
    return [row for i, row in enumerate(picked) if i not in dead], dropped


def pick_seeds(tracks: dict[int, dict[int, tuple[float, float, float, float]]], seed_frame: int) -> list[dict]:
    survivors = []
    for obj_id, boxmap in tracks.items():
        box = boxmap.get(seed_frame)
        if box is None:
            near = [f for f in range(seed_frame - SEED_FRAME_TOLERANCE, seed_frame + SEED_FRAME_TOLERANCE + 1) if f in boxmap]
            if not near:
                continue
            box = boxmap[min(near, key=lambda f: abs(f - seed_frame))]
        span = max(boxmap) - min(boxmap) + 1
        coverage = len(boxmap) / span
        x1, y1, x2, y2 = box
        on_edge = x1 <= EDGE_MARGIN_PX or x2 >= FRAME_W - EDGE_MARGIN_PX or y2 >= FRAME_H - EDGE_MARGIN_PX
        if coverage < MIN_COVERAGE and not (on_edge and len(boxmap) >= EDGE_MIN_OBS):
            continue
        w, h = x2 - x1, y2 - y1
        if w < MIN_W or h < MIN_H or h / max(w, 1e-6) < MIN_ASPECT:
            continue
        survivors.append({"obj_id": obj_id, "bbox": [x1, y1, x2, y2], "life": len(boxmap)})
    survivors.sort(key=lambda row: (-row["life"], row["obj_id"]))
    picked: list[dict] = []
    for cand in survivors:
        if any(iou(cand["bbox"], row["bbox"]) > DEDUP_IOU for row in picked):
            continue
        picked.append(cand)
    for i, row in enumerate(picked, 1):
        row["anon_id"] = i
    return picked


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tracks", type=Path, default=Path("outputs/test9-anchor-safe-v1/tracks.jsonl"))
    parser.add_argument(
        "--frames",
        type=int,
        default=None,
        help="total video frames; derives the window plan instead of the calibrated test9 plan",
    )
    parser.add_argument(
        "--manual-dirs",
        type=Path,
        nargs="*",
        default=None,
        help="optional manual window dirs for comparison, in window order",
    )
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args(argv)
    _reject_sealed(vars(args))
    if args.output.exists():
        raise ValueError("output already exists")
    tracks = load_tracks(args.tracks)
    window_plan = derive_window_plan(args.frames) if args.frames else WINDOW_PLAN

    plan = {}
    comparison = {}
    seeded_objs: set[int] = set()
    for index, (wid, start, end, seed_frame) in enumerate(window_plan):
        manual_dir = (
            args.manual_dirs[index]
            if args.manual_dirs and index < len(args.manual_dirs)
            else None
        )
        picked = pick_seeds(tracks, seed_frame)
        picked, separation_dropped = resolve_separation(picked, seeded_objs)
        seeded_objs.update(row["obj_id"] for row in picked)
        plan[wid] = {
            "start": start,
            "end": end,
            "seed_frame": seed_frame,
            "seeds": [
                {"anon_id": row["anon_id"], "bbox": [round(v, 1) for v in row["bbox"]], "obj_id": row["obj_id"]}
                for row in picked
            ],
            "separation_dropped": separation_dropped,
        }
        if manual_dir is None:
            continue
        manual = json.loads((manual_dir / "manifest.json").read_text(encoding="utf-8"))
        manual_boxes = [seed["bbox"] for seed in manual["seeds"]]
        # Greedy one-to-one matching so counts stay truthful when auto and
        # manual disagree about adjacent people.
        pairs = []
        for mi, m in enumerate(manual_boxes):
            for pi, p in enumerate(picked):
                pairs.append((iou(m, p["bbox"]), mi, pi))
        pairs.sort(reverse=True)
        matched_m, matched_p = set(), set()
        for overlap, mi, pi in pairs:
            if overlap > 0.5 and mi not in matched_m and pi not in matched_p:
                matched_m.add(mi)
                matched_p.add(pi)
        dropped = [m for mi, m in enumerate(manual_boxes) if mi not in matched_m]
        added = [p for pi, p in enumerate(picked) if pi not in matched_p]
        comparison[wid] = {
            "manual_count": len(manual_boxes),
            "auto_count": len(picked),
            "manual_kept": len(matched_m),
            "manual_dropped": [{"bbox": [round(v) for v in m]} for m in dropped],
            "auto_added": [
                {"bbox": [round(v) for v in p["bbox"]], "obj_id": p["obj_id"], "life": p["life"]} for p in added
            ],
        }

    args.output.mkdir(parents=True)
    (args.output / "seed_plan.json").write_text(json.dumps(plan, indent=2) + "\n", encoding="utf-8")
    (args.output / "comparison.json").write_text(
        json.dumps({"advisory_only": True, "identity_assignment_allowed": False, "comparison": comparison}, indent=2) + "\n",
        encoding="utf-8",
    )
    if comparison:
        print(
            json.dumps(
                {
                    wid: {
                        "manual": comparison[wid]["manual_count"],
                        "auto": comparison[wid]["auto_count"],
                        "dropped": comparison[wid]["manual_dropped"],
                        "added": comparison[wid]["auto_added"],
                    }
                    for wid in plan
                },
                indent=2,
            )
        )
    else:
        print(
            json.dumps(
                {
                    wid: {
                        "start": plan[wid]["start"],
                        "end": plan[wid]["end"],
                        "seed_frame": plan[wid]["seed_frame"],
                        "auto": len(plan[wid]["seeds"]),
                        "separation_dropped": plan[wid]["separation_dropped"],
                    }
                    for wid in plan
                },
                indent=2,
            )
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
