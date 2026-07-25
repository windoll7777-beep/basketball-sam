"""Build global player identities for cba-test1: motion baseline + number-anchor merges.

Inputs:
  --tracks-global   baseline tracks_global.jsonl (motion-only, one row per tracklet)
  --numbers         cross-validated tracklet-number assignments (assign-cross.json,
                    including votes_gemini/votes_glm for evidence weighting)
  --overrides       JSON {"numbers": {tracklet_key: null|int}, "allow_overlap_merges":
                    [{tracklets, number, reason}]} — human/agent adjudications against
                    machine numbers (frozen GT evidence, ghost-box confirmations)
  --out-dir         output directory

Outputs:
  identities.json               gid, team, label, number, members, frame_ranges
  patch-log.jsonl               append-only merge ops (design.md schema)
  conflicts.json                contested numbers / blocked merges / waivers
  corrected_tracks_global.jsonl baseline replayed with patch-log

Rules:
  - within a (team, number) group, resolve time overlaps greedily by vote evidence
    (most cross-validated votes first); rejected claimants lose the number -> undecided
  - apply merge candidates in evidence order; SKIP any merge that would make an
    identity contain >1 distinct number or time-overlapping members (baseline
    motion links count as members too) -> recorded as merge_blocked_inconsistent
  - allow_overlap_merges bypass the overlap check only (documented ghost boxes)
  - label = "<team><number>" when exactly one distinct number in identity, else "<team>u<gid>"
"""
from __future__ import annotations

import argparse
import itertools
import json
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path


def load_jsonl(path: Path) -> list[dict]:
    return [json.loads(l) for l in path.read_text().splitlines() if l.strip()]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tracks-global", required=True, type=Path)
    ap.add_argument("--numbers", required=True, type=Path)
    ap.add_argument("--overrides", type=Path, default=None)
    ap.add_argument("--out-dir", required=True, type=Path)
    args = ap.parse_args()
    out = args.out_dir
    out.mkdir(parents=True, exist_ok=True)

    tracks = load_jsonl(args.tracks_global)
    numbers_raw = json.loads(args.numbers.read_text())
    overrides = json.loads(args.overrides.read_text()) if args.overrides else {}
    number_overrides = overrides.get("numbers", overrides)  # tolerate flat {key: value} form
    waivers = overrides.get("allow_overlap_merges", []) if isinstance(overrides, dict) else []

    by_key = {t["tracklet_key"]: t for t in tracks}
    number_of: dict[str, int | None] = {}
    evidence: dict[str, int] = {}
    contested: dict[str, str] = {}
    for key, assign in numbers_raw.items():
        number_of[key] = assign.get("number")
        num = assign.get("number")
        votes = (assign.get("votes_gemini") or []) + (assign.get("votes_glm") or [])
        evidence[key] = sum(1 for v in votes if v == num) if num is not None else 0
    for key, value in number_overrides.items():
        number_of[key] = value
        if value is None:
            contested[key] = "override: machine number contradicted (see overrides notes)"

    def overlaps(a: dict, b: dict) -> bool:
        return not (a["end_frame"] < b["start_frame"] or b["end_frame"] < a["start_frame"])

    # group numbered tracklets by (team, number)
    groups: dict[tuple[str, int], list[str]] = defaultdict(list)
    for key, num in number_of.items():
        if num is not None and key in by_key:
            groups[(by_key[key]["team_id"], num)].append(key)

    conflicts: list[dict] = []
    now = datetime.now(timezone.utc).isoformat()

    # resolve overlaps within each group, greedily by evidence
    candidates: list[dict] = []
    for (team, num), keys in sorted(groups.items()):
        keys = sorted(keys, key=lambda k: (-evidence[k], k))
        accepted: list[str] = []
        for key in keys:
            if any(overlaps(by_key[key], by_key[other]) for other in accepted):
                contested[key] = f"number {team}{num}: lost overlap contest to {accepted}"
                number_of[key] = None
                conflicts.append({"kind": "overlap_contest_lost", "team": team, "number": num,
                                  "rejected": key, "kept": accepted})
            else:
                accepted.append(key)
        if len(accepted) >= 2:
            candidates.append({"team": team, "number": num, "tracklets": sorted(accepted),
                               "evidence": sum(evidence[k] for k in accepted)})

    # union-find over baseline gids
    parent: dict[int, int] = {}

    def find(x: int) -> int:
        parent.setdefault(x, x)
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def members_of(gid: int) -> list[str]:
        root = find(gid)
        return [t["tracklet_key"] for t in tracks if find(t["global_id"]) == root]

    patches: list[dict] = []
    # waived ghost-box merges first (documented); number is trusted, overlap allowed
    for w in waivers:
        keys = sorted(w["tracklets"])
        gid = min(by_key[k]["global_id"] for k in keys)
        for k in keys:
            parent[find(by_key[k]["global_id"])] = find(gid)
        patches.append({"op": "merge", "tracklets": [keys], "global_id": gid,
                        "operator": "number-anchor-waiver", "timestamp": now,
                        "reason": w["reason"]})
        conflicts.append({"kind": "overlap_merge_waived", "tracklets": keys, "reason": w["reason"]})

    # then evidence-ordered candidates, guarded by identity consistency
    for cand in sorted(candidates, key=lambda c: -c["evidence"]):
        keys = cand["tracklets"]
        involved = sorted({k for key in keys for k in members_of(by_key[key]["global_id"])})
        distinct_numbers = sorted({number_of[k] for k in involved if number_of.get(k) is not None})
        overlap_pairs = [(a["tracklet_key"], b["tracklet_key"]) for a, b in
                         itertools.combinations((by_key[k] for k in involved), 2) if overlaps(a, b)]
        if len(distinct_numbers) > 1 or overlap_pairs:
            conflicts.append({"kind": "merge_blocked_inconsistent", "candidate": cand,
                              "distinct_numbers": distinct_numbers, "overlap_pairs": overlap_pairs,
                              "involved": involved})
            continue
        gid = min(by_key[k]["global_id"] for k in keys)
        for k in keys:
            parent[find(by_key[k]["global_id"])] = find(gid)
        patches.append({"op": "merge", "tracklets": [keys], "global_id": gid,
                        "operator": "number-anchor-cross-vlm", "timestamp": now,
                        "reason": f"cross-validated number {cand['team']}{cand['number']} (evidence={cand['evidence']})"})

    # build identities
    grouped: dict[int, list[dict]] = defaultdict(list)
    for t in tracks:
        grouped[find(t["global_id"])].append(t)

    identities = []
    for old_gid in sorted(grouped):
        members = sorted(grouped[old_gid], key=lambda t: t["start_frame"])
        team = members[0]["team_id"]
        distinct = sorted({number_of[m["tracklet_key"]] for m in members if number_of.get(m["tracklet_key"]) is not None})
        number = distinct[0] if len(distinct) == 1 else None
        if len(distinct) > 1:
            conflicts.append({"kind": "number_conflict_within_identity",
                              "members": [m["tracklet_key"] for m in members], "numbers": distinct})
        identities.append({"old_gid": old_gid, "team": team, "number": number, "members_meta": members})

    identities.sort(key=lambda e: min(m["start_frame"] for m in e["members_meta"]))
    for new_gid, e in enumerate(identities, 1):
        e["gid"] = new_gid
    old_to_new = {e["old_gid"]: e["gid"] for e in identities}

    seen_numbers: dict[tuple[str, int], list[int]] = defaultdict(list)
    out_identities = []
    for e in identities:
        label = f"{e['team']}{e['number']}" if e["number"] is not None else f"{e['team']}u{e['gid']:02d}"
        if e["number"] is not None:
            seen_numbers[(e["team"], e["number"])].append(e["gid"])
        out_identities.append({
            "gid": e["gid"], "team": e["team"], "number": e["number"], "label": label,
            "members": [m["tracklet_key"] for m in e["members_meta"]],
            "frame_ranges": [[m["start_frame"], m["end_frame"]] for m in e["members_meta"]],
        })
    for (team, num), gids in sorted(seen_numbers.items()):
        if len(gids) > 1:
            conflicts.append({"kind": "number_not_unique", "team": team, "number": num, "gids": gids})
            # delayed decision: a (team, number) claimed by unmergeable identities is
            # contested everywhere -> all of them go undecided, none keeps the label
            for e in out_identities:
                if e["gid"] in gids and e["number"] == num and e["team"] == team:
                    e["number"] = None
                    e["label"] = f"{e['team']}u{e['gid']:02d}"

    corrected = []
    for t in tracks:
        row = dict(t)
        row["global_id"] = old_to_new[find(t["global_id"])]
        corrected.append(row)

    for key, reason in sorted(contested.items()):
        conflicts.append({"kind": "contested_number", "tracklet_key": key, "reason": reason})

    (out / "identities.json").write_text(json.dumps(out_identities, ensure_ascii=False, indent=1) + "\n")
    (out / "patch-log.jsonl").write_text("".join(json.dumps(p, ensure_ascii=False) + "\n" for p in patches))
    (out / "conflicts.json").write_text(json.dumps(conflicts, ensure_ascii=False, indent=1) + "\n")
    (out / "corrected_tracks_global.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in corrected))
    labeled = sum(1 for e in out_identities if e["number"] is not None)
    print(json.dumps({"identities": len(out_identities), "labeled": labeled,
                      "merges": len(patches), "conflicts": len(conflicts)}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
