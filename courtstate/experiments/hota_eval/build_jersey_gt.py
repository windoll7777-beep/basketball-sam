"""聚合网页点框选号结果，生成稳定 obj_id -> jersey_number 映射。

Env:
    JERSEY_IN        input jersey_labels.csv/json
    JERSEY_OUT       output json path
    JERSEY_SELFTEST=1  run built-in assert self-check
"""
from __future__ import annotations

import csv
import json
import os
import sys
from collections import Counter, defaultdict
from pathlib import Path

IN = Path(os.environ.get("JERSEY_IN", "/tmp/hota_annot/jersey_labels.csv"))
OUT = Path(os.environ.get("JERSEY_OUT", "/tmp/hota_annot/jersey_map.json"))
ROSTER = Path(os.environ.get("JERSEY_ROSTER", str(IN.parent / "roster.json")))
SELFTEST = os.environ.get("JERSEY_SELFTEST", "0") in {"1", "true", "True"}


def load_roster(path: Path) -> dict[str, list[int]]:
    if not path.exists():
        return {}
    payload = json.loads(path.read_text())
    return {str(team): [int(n) for n in nums] for team, nums in payload.items()}


def load_labels(path: Path) -> list[dict[str, int | str]]:
    if path.suffix.lower() == ".json":
        payload = json.loads(path.read_text())
        return list(payload.get("labels", []))
    with path.open(newline="") as f:
        reader = csv.DictReader(f)
        rows = []
        for row in reader:
            rows.append(
                {
                    "frame_idx": int(row["frame_idx"]),
                    "clip_frame": int(row.get("clip_frame") or 0),
                    "obj_id": int(row["obj_id"]),
                    "team": row.get("team") or "",
                    "label": row.get("label") or f"P{row['obj_id']}",
                    "jersey_number": int(row["jersey_number"]),
                }
            )
        return rows


def build_mapping(labels: list[dict[str, int | str]], roster: dict[str, list[int]]) -> dict[str, object]:
    votes: dict[int, Counter[int]] = defaultdict(Counter)
    for row in labels:
        votes[int(row["obj_id"])][int(row["jersey_number"])] += 1

    mapping = {}
    off_roster: list[str] = []
    for obj_id, counter in sorted(votes.items()):
        top = counter.most_common()
        best_num, best_count = top[0]
        runner_up = top[1][1] if len(top) > 1 else 0
        total = sum(counter.values())
        team = next((str(row.get("team", "")) for row in labels if int(row["obj_id"]) == obj_id), "")
        allowed = roster.get(team, []) if roster else []
        in_roster = (best_num in allowed) if allowed else True
        if not in_roster:
            off_roster.append(f"P{obj_id}={team}#{best_num}")
        mapping[str(obj_id)] = {
            "label": f"P{obj_id}",
            "team": team,
            "jersey_number": best_num,
            "in_roster": in_roster,
            "votes": dict(sorted(counter.items())),
            "total_votes": total,
            "confidence": round(best_count / total, 3),
            "ambiguous": best_count == runner_up,
        }

    return {
        "labels": len(labels),
        "players": len(mapping),
        "roster_loaded": bool(roster),
        "off_roster": off_roster,
        "mapping": mapping,
    }


def _self_check() -> None:
    labels = [
        {"frame_idx": 1, "clip_frame": 0, "obj_id": 12, "team": "A", "label": "P12", "jersey_number": 7},
        {"frame_idx": 2, "clip_frame": 1, "obj_id": 12, "team": "A", "label": "P12", "jersey_number": 7},
        {"frame_idx": 3, "clip_frame": 2, "obj_id": 12, "team": "A", "label": "P12", "jersey_number": 8},
        {"frame_idx": 4, "clip_frame": 3, "obj_id": 20, "team": "B", "label": "P20", "jersey_number": 11},
    ]
    out = build_mapping(labels, {})
    assert out["labels"] == 4
    assert out["players"] == 2
    assert out["mapping"]["12"]["jersey_number"] == 7
    assert out["mapping"]["12"]["confidence"] == 0.667
    assert out["mapping"]["12"]["ambiguous"] is False
    assert out["mapping"]["12"]["in_roster"] is True

    roster = {"A": [7], "B": [99]}
    out2 = build_mapping(labels, roster)
    assert out2["mapping"]["12"]["in_roster"] is True
    assert out2["mapping"]["20"]["in_roster"] is False
    assert "P20=B#11" in out2["off_roster"]

    tied = build_mapping(
        [
            {"frame_idx": 1, "clip_frame": 0, "obj_id": 99, "team": "A", "label": "P99", "jersey_number": 3},
            {"frame_idx": 2, "clip_frame": 1, "obj_id": 99, "team": "A", "label": "P99", "jersey_number": 8},
        ],
        {},
    )
    assert tied["mapping"]["99"]["ambiguous"] is True
    assert tied["mapping"]["99"]["confidence"] == 0.5


def main() -> int:
    if SELFTEST:
        _self_check()
        print("self-check passed", flush=True)
        return 0
    if not IN.exists():
        print(f"input not found: {IN}", file=sys.stderr, flush=True)
        return 1
    labels = load_labels(IN)
    roster = load_roster(ROSTER)
    result = build_mapping(labels, roster)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(result, ensure_ascii=False, indent=2))
    print(
        f"labels={result['labels']} players={result['players']} roster_loaded={result['roster_loaded']} off_roster={len(result['off_roster'])} -> {OUT}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
