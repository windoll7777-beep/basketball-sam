"""Constraint checker for number-anchored identities.

Violations counted:
  V1 identity members overlap in time (pairwise frame ranges intersect)
  V2 (team, number) assigned to more than one identity
  V3 a tracklet missing from or duplicated across identities
  V4 one identity contains tracklets from multiple teams

Exit 0 only when clean; exit 1 when any hard-constraint violation exists.
"""
from __future__ import annotations

import argparse
import itertools
import json
from collections import Counter
from pathlib import Path


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--identities", required=True, type=Path)
    ap.add_argument("--tracks-global", required=True, type=Path)
    ap.add_argument("--overrides", type=Path, default=None,
                    help="overrides JSON; allow_overlap_merges entries waive V1 for those pairs")
    args = ap.parse_args()

    identities = json.loads(args.identities.read_text())
    tracks = {json.loads(l)["tracklet_key"]: json.loads(l)
              for l in args.tracks_global.read_text().splitlines() if l.strip()}

    waived: set[tuple[str, str]] = set()
    if args.overrides:
        ov = json.loads(args.overrides.read_text())
        for w in ov.get("allow_overlap_merges", []):
            for a, b in itertools.combinations(sorted(w["tracklets"]), 2):
                waived.add((a, b))

    violations: list[dict] = []
    waived_hits: list[dict] = []

    counts = Counter(k for e in identities for k in e["members"])
    for key in tracks:
        if counts.get(key, 0) != 1:
            violations.append({"kind": "V3_tracklet_membership", "tracklet_key": key,
                               "count": counts.get(key, 0)})

    for e in identities:
        missing = [k for k in e["members"] if k not in tracks]
        for key in missing:
            violations.append({"kind": "V3_unknown_tracklet", "tracklet_key": key,
                               "gid": e["gid"]})
        metas = [tracks[k] for k in e["members"] if k in tracks]
        teams = sorted({m["team_id"] for m in metas})
        if len(teams) > 1 or (teams and teams[0] != e["team"]):
            violations.append({"kind": "V4_team_inconsistent", "gid": e["gid"],
                               "identity_team": e["team"], "member_teams": teams})
        for a, b in itertools.combinations(metas, 2):
            if not (a["end_frame"] < b["start_frame"] or b["end_frame"] < a["start_frame"]):
                pair = tuple(sorted((a["tracklet_key"], b["tracklet_key"])))
                entry = {"kind": "V1_time_overlap", "gid": e["gid"], "pair": list(pair)}
                (waived_hits if pair in waived else violations).append(entry)

    seen_numbers: dict[tuple[str, int], list[int]] = {}
    for e in identities:
        if e["number"] is not None:
            seen_numbers.setdefault((e["team"], e["number"]), []).append(e["gid"])
    for (team, num), gids in sorted(seen_numbers.items()):
        if len(gids) > 1:
            violations.append({"kind": "V2_number_not_unique", "team": team, "number": num, "gids": gids})

    print(json.dumps({"violations": len(violations), "waived_overlaps": waived_hits,
                      "details": violations}, ensure_ascii=False, indent=1))
    return 1 if violations else 0


if __name__ == "__main__":
    raise SystemExit(main())
