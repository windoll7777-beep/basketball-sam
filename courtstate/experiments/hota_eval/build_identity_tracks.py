"""Build per-frame identity tracks for overlay rendering.

Joins tracklets.normalized.jsonl (per-frame boxes) with identities.json:
every box row gets gid + display label ("A22" confirmed / "Au37" undecided).

Output rows: frame_idx, x1, y1, x2, y2, cls, team, gid, label, tracklet_key.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tracklets", required=True, type=Path, help="tracklets.normalized.jsonl")
    ap.add_argument("--identities", required=True, type=Path)
    ap.add_argument("--output", required=True, type=Path)
    args = ap.parse_args()

    identities = json.loads(args.identities.read_text())
    label_of: dict[str, tuple[int, str]] = {}
    for e in identities:
        for key in e["members"]:
            label_of[key] = (e["gid"], e["label"])

    written = missing = 0
    with args.output.open("w") as out:
        for line in args.tracklets.read_text().splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            key = f"{row.get('shot_id', 0)}:{row.get('tracklet_id', row.get('obj_id'))}"
            gid, label = label_of.get(key, (None, None))
            if gid is None:
                missing += 1
                continue
            out.write(json.dumps({
                "frame_idx": row["video_frame_idx"], "x1": row["x1"], "y1": row["y1"],
                "x2": row["x2"], "y2": row["y2"], "cls": row.get("cls", "player"),
                "team": row.get("team", ""), "gid": gid, "label": label,
                "tracklet_key": key,
            }, ensure_ascii=False) + "\n")
            written += 1
    print(json.dumps({"rows": written, "missing": missing}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
