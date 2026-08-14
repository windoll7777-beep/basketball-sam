"""Automatic gap-link scorer: turns this session's manual forensics into code.

Given the SAM window atoms and the production detector tracks, this diagnostic
reproduces — without any human input — the decisions that v19-v21 hardcoded:

  1. non-player exclusion: an atom whose mask barely moves across its whole
     window is not a player (the basket-8 advertising board: ~30px drift over
     80 frames);
  2. cross-window reconnect scoring: every orphan left atom (no successor at
     its window's handoff) is scored against every orphan right atom (no
     predecessor) that starts later, using
       - endpoint distance (last mask center vs first mask center),
       - detector-track bridging: a ByteTrack track hugging the left atom's
         tail (co-visible frames, or starting within 25 frames of its end)
         and the right atom's head,
       - size similarity (mask heights);
  3. verdicts: auto_accept (bridge verified or very close endpoints),
     review (plausible but under-verified — the human queue that replaced
     OWNER_CONFIRMED_LINKS), reject.

On test9 inputs this must rank the three owner-confirmed pairs at the top and
send basket-2<->late2-1 (the hardest case: detector died at the turn) to
review, matching the manual outcome. Advisory only; writes no links.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

TRACK_ATOMS = Path(__file__).resolve().parent
if str(TRACK_ATOMS) not in sys.path:
    sys.path.insert(0, str(TRACK_ATOMS))

from run_hold_v18_video import load_window_atoms
from run_hold_v21_video import load_detector_tracks

STATIC_DISPLACEMENT_PX = 60.0
STATIC_MIN_OBS = 40
BRIDGE_MAX_TRACK_DISTANCE_PX = 60.0
BRIDGE_MAX_START_LAG_FRAMES = 25
ENDPOINT_ACCEPT_PX = 80.0
ENDPOINT_REVIEW_PX = 120.0
SIZE_MAX_DIFF_RATIO = 0.40


def atom_centers_and_heights(
    archives: dict[str, np.lib.npyio.NpzFile], meta: dict[str, dict[str, object]], wid: str, atom_num: int
) -> list[tuple[int, tuple[float, float], float]]:
    m = meta[wid]
    start = int(m["start"])
    end = int(m["end"])
    z = archives[wid]
    out = []
    for local in range(end - start + 1):
        key = f"f{local}_a{atom_num}"
        if key not in z.files:
            continue
        ys, xs = np.where(z[key])
        if len(xs):
            out.append((start + local, (float(xs.mean()), float(ys.mean())), float(ys.max() - ys.min() + 1)))
    return out


def displacement(centers: list[tuple[float, float]]) -> float:
    if not centers:
        return 0.0
    xs = [c[0] for c in centers]
    ys = [c[1] for c in centers]
    return math.hypot(max(xs) - min(xs), max(ys) - min(ys))


def mean_track_distance(
    obs: list[tuple[int, tuple[float, float], float]],
    track: dict[int, tuple[int, int, int, int]],
) -> tuple[float, int]:
    """Mean center distance over co-visible frames."""
    ds = []
    for f, (cx, cy), _h in obs:
        if f in track:
            x1, y1, x2, y2 = track[f]
            ds.append(math.hypot(cx - (x1 + x2) / 2, cy - (y1 + y2) / 2))
    return (float(np.mean(ds)), len(ds)) if ds else (math.inf, 0)


def track_max_hop(
    track: dict[int, tuple[int, int, int, int]],
    f0: int,
    f1: int,
) -> float:
    """Largest center jump between consecutive present frames of the track
    inside [f0, f1]. A ByteTrack id that hops between people fails here, no
    matter how well its endpoints happen to line up."""
    fs = sorted(f for f in track if f0 <= f <= f1)
    worst = 0.0
    for a, b in zip(fs, fs[1:]):
        (ax1, ay1, ax2, ay2), (bx1, by1, bx2, by2) = track[a], track[b]
        worst = max(
            worst,
            math.hypot((ax1 + ax2) / 2 - (bx1 + bx2) / 2, (ay1 + ay2) / 2 - (by1 + by2) / 2),
        )
    return worst


def bridge_distance(
    left_tail: list[tuple[int, tuple[float, float], float]],
    right_head: list[tuple[int, tuple[float, float], float]],
    left_last_frame: int,
    track: dict[int, tuple[int, int, int, int]],
) -> tuple[float, int]:
    """Worst side of the best track connection; track may start after the left
    atom ends (within BRIDGE_MAX_START_LAG_FRAMES) instead of overlapping it."""
    a_right, n_right = mean_track_distance(right_head, track)
    a_left, n_left = mean_track_distance(left_tail, track)
    if n_left == 0:
        starts = [f for f in track if f > left_last_frame]
        if starts:
            start = min(starts)
            if start - left_last_frame <= BRIDGE_MAX_START_LAG_FRAMES:
                x1, y1, x2, y2 = track[start]
                cx, cy = left_tail[-1][1]
                a_left = math.hypot(cx - (x1 + x2) / 2, cy - (y1 + y2) / 2)
                n_left = 1
    if n_left == 0 or n_right == 0:
        return math.inf, 0
    return max(a_left, a_right), min(n_left, n_right)


def score_link_candidates(
    atoms: dict[str, list[tuple[int, tuple[float, float], float]]],
    tracks: dict[int, dict[int, tuple[int, int, int, int]]],
    linked_left: set[str],
    linked_right: set[str],
    non_players: set[str],
) -> list[dict]:
    """Score every orphan left atom against every later-starting orphan right atom.

    Shared by the CLI report and the automatic stitch pipeline; returns the
    candidate list sorted best-first with auto_accept/review/reject verdicts.
    """
    left_orphans = [a for a in sorted(atoms) if a not in linked_left and a not in non_players]
    right_orphans = [a for a in sorted(atoms) if a not in linked_right and a not in non_players]
    candidates = []
    for left in left_orphans:
        lobs = atoms[left]
        if not lobs:
            continue
        left_last = lobs[-1][0]
        left_tail = lobs[-5:]
        left_h = float(np.median([h for _, _, h in lobs[-10:]]))
        for right in right_orphans:
            robs = atoms[right]
            if not robs or robs[0][0] <= left_last:
                continue
            right_head = robs[:5]
            right_h = float(np.median([h for _, _, h in robs[:10]]))
            d_end = math.hypot(
                left_tail[-1][1][0] - right_head[0][1][0], left_tail[-1][1][1] - right_head[0][1][1]
            )
            gap = robs[0][0] - left_last
            size_ratio = abs(left_h - right_h) / max(left_h, right_h)
            best_bridge, best_obj = math.inf, None
            for obj_id, track in tracks.items():
                if track_max_hop(track, left_last, robs[0][0]) > BRIDGE_MAX_TRACK_DISTANCE_PX:
                    continue
                dist, n = bridge_distance(left_tail, right_head, left_last, track)
                if dist < best_bridge:
                    best_bridge, best_obj = dist, obj_id
            if size_ratio > SIZE_MAX_DIFF_RATIO:
                verdict = "reject"
                reason = f"size_ratio={size_ratio:.2f}"
            elif best_bridge <= BRIDGE_MAX_TRACK_DISTANCE_PX:
                verdict = "auto_accept"
                reason = f"bridge obj{best_obj} max_side={best_bridge:.0f}px"
            elif d_end <= ENDPOINT_ACCEPT_PX:
                verdict = "auto_accept"
                reason = f"endpoint={d_end:.0f}px (no bridge)"
            elif d_end <= ENDPOINT_REVIEW_PX:
                verdict = "review"
                reason = f"endpoint={d_end:.0f}px, bridge={best_bridge:.0f}px (inf = none)"
            else:
                verdict = "reject"
                reason = f"endpoint={d_end:.0f}px"
            candidates.append(
                {
                    "left": left,
                    "right": right,
                    "gap_frames": gap,
                    "endpoint_px": round(d_end),
                    "size_ratio": round(size_ratio, 2),
                    "bridge": f"obj{best_obj}" if math.isfinite(best_bridge) else None,
                    "bridge_max_side_px": round(best_bridge) if math.isfinite(best_bridge) else None,
                    "verdict": verdict,
                    "reason": reason,
                }
            )
    order = {"auto_accept": 0, "review": 1, "reject": 2}
    candidates.sort(key=lambda c: (order[c["verdict"]], c["endpoint_px"]))
    return candidates


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--early", type=Path, default=Path("outputs/test9-same-anchor-boxonly-v2/early")
    )
    parser.add_argument(
        "--basket", type=Path, default=Path("outputs/test9-same-anchor-boxonly-v2/basket")
    )
    parser.add_argument(
        "--late1", type=Path, default=Path("outputs/test9-late-anchor-boxonly-v3/late1")
    )
    parser.add_argument(
        "--late2", type=Path, default=Path("outputs/test9-late-anchor-boxonly-v3/late2")
    )
    parser.add_argument(
        "--tracks", type=Path, default=Path("outputs/test9-anchor-safe-v1/tracks.jsonl")
    )
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args(argv)
    for value in vars(args).values():
        if "test" + "10" in str(value).lower():
            raise ValueError("sealed input rejected")

    specs = (
        ("early", args.early),
        ("basket", args.basket),
        ("late1", args.late1),
        ("late2", args.late2),
    )
    windows, meta, archives = {}, {}, {}
    for wid, directory in specs:
        window, m, z = load_window_atoms(directory)
        windows[wid], meta[wid], archives[wid] = window, m, z
    tracks = load_detector_tracks(args.tracks)

    atoms: dict[str, list[tuple[int, tuple[float, float], float]]] = {}
    for wid, m in meta.items():
        for seed in m["seeds"]:
            atom_num = int(seed["anon_id"])
            atoms[f"{wid}-{atom_num}"] = atom_centers_and_heights(archives, meta, wid, atom_num)

    non_players = []
    for atom_id, obs in sorted(atoms.items()):
        if len(obs) >= STATIC_MIN_OBS and displacement([c for _, c, _ in obs]) < STATIC_DISPLACEMENT_PX:
            non_players.append({"atom": atom_id, "displacement_px": round(displacement([c for _, c, _ in obs]), 1)})

    from anonymous_atom_window_pipeline import audit_atom_window_pipeline

    result = audit_atom_window_pipeline(list(windows.values()))
    linked_right, linked_left = set(), set()
    for edge in result.window_links:
        for link in edge.links:
            if link.status == "linked":
                if link.left_atom_id:
                    linked_left.add(link.left_atom_id.split(":r")[0].split(":s")[0])
                if link.right_atom_id:
                    linked_right.add(link.right_atom_id.split(":r")[0].split(":s")[0])
    non_player_atoms = {row["atom"] for row in non_players}
    candidates = score_link_candidates(atoms, tracks, linked_left, linked_right, non_player_atoms)
    left_orphans = [a for a in sorted(atoms) if a not in linked_left and a not in non_player_atoms]
    right_orphans = [a for a in sorted(atoms) if a not in linked_right and a not in non_player_atoms]
    payload = {
        "advisory_only": True,
        "identity_assignment_allowed": False,
        "non_players": non_players,
        "counts": {
            "left_orphans": left_orphans,
            "right_orphans": right_orphans,
            "auto_accept": sum(1 for c in candidates if c["verdict"] == "auto_accept"),
            "review": sum(1 for c in candidates if c["verdict"] == "review"),
        },
        "candidates": candidates,
        "thresholds": {
            "static_displacement_px": STATIC_DISPLACEMENT_PX,
            "bridge_max_track_distance_px": BRIDGE_MAX_TRACK_DISTANCE_PX,
            "bridge_max_start_lag_frames": BRIDGE_MAX_START_LAG_FRAMES,
            "endpoint_accept_px": ENDPOINT_ACCEPT_PX,
            "endpoint_review_px": ENDPOINT_REVIEW_PX,
            "size_max_diff_ratio": SIZE_MAX_DIFF_RATIO,
        },
    }
    text = json.dumps(payload, indent=2, sort_keys=False)
    if args.output:
        Path(args.output).mkdir(parents=True, exist_ok=True)
        (Path(args.output) / "auto_link_report.json").write_text(text + "\n", encoding="utf-8")
    print(
        json.dumps(
            {
                "non_players": non_players,
                "left_orphans": left_orphans,
                "right_orphans": right_orphans,
                "accepted": [(c["left"], c["right"], c["reason"]) for c in candidates if c["verdict"] == "auto_accept"],
                "review": [(c["left"], c["right"], c["reason"]) for c in candidates if c["verdict"] == "review"],
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
