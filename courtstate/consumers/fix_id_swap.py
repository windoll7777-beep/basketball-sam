"""Post-hoc cross-team id-switch fixer.

team_cluster gives every detection a team label per frame. When a tracker id
hops onto a player of the *other* team (a cross-team swap), that id's per-frame
team flips. This fixer computes each id's dominant team (plurality) and snaps
stray frames back to it — so an id no longer flickers across teams. Conservative:
no id reassignment, no new ids, only the team label is corrected.

Env:
  FIX_IN   input tracks_team.jsonl (with team field)
  FIX_OUT  output tracks_fixed.jsonl
"""
from __future__ import annotations

import json
import os
from collections import Counter, defaultdict
from pathlib import Path

IN = Path(os.environ.get("FIX_IN", "/tmp/team_full3/tracks_team.jsonl"))
OUT = Path(os.environ.get("FIX_OUT", "/tmp/team_full3/tracks_fixed.jsonl"))


def id_dominant_team(rows: list[dict]) -> str:
    """Plurality team over the id's history (its true team — a player doesn't
    switch teams mid-game, so majority vote washes out swap-frame noise)."""
    teams = [r["team"] for r in rows if r.get("team")]
    return Counter(teams).most_common(1)[0][0] if teams else ""


def main() -> None:
    by_id: dict[int, list[dict]] = defaultdict(list)
    with IN.open() as f:
        for line in f:
            r = json.loads(line)
            by_id[r["obj_id"]].append(r)

    dominant = {oid: id_dominant_team(rs) for oid, rs in by_id.items()}

    fixed: list[dict] = []
    stray_before = 0
    for oid, rows in by_id.items():
        dom = dominant[oid]
        for r in rows:
            if r.get("cls") == "player" and r.get("team") and r["team"] != dom:
                stray_before += 1
                r = dict(r)
                r["team"] = dom  # snap stray frame back to the id's dominant team
            fixed.append(r)

    fixed.sort(key=lambda r: (r["frame_idx"], r["obj_id"]))
    with OUT.open("w") as f:
        for r in fixed:
            f.write(json.dumps(r) + "\n")
    # stray_after = 0 by construction (all snapped)
    print(f"ids={len(by_id)} stray-frames(before)={stray_before} (after)=0 "
          f"-> {OUT}", flush=True)


if __name__ == "__main__":
    main()
