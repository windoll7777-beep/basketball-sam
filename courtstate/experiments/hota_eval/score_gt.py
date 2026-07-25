"""Score identity assignments on the frozen CBA blind-review GT.

Pair decision: same iff both tracklets belong to the same identity (gid).
Evaluable = decisive human label (same/different) AND both tracklets present.
Two rows: baseline (raw tracks_global) vs corrected (number-anchored).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path


def load_jsonl(path: Path) -> list[dict]:
    return [json.loads(l) for l in path.read_text().splitlines() if l.strip()]


def score(gt: list[dict], gid_of: dict[str, int]) -> dict:
    tp = fp = fn = tn = skip = 0
    fp_pairs = []
    for r in gt:
        if r["gt_label"] not in ("same", "different"):
            continue
        l, rr = r["left_tracklet_key"], r["right_tracklet_key"]
        if l not in gid_of or rr not in gid_of:
            skip += 1
            continue
        same = gid_of[l] == gid_of[rr]
        if same and r["gt_label"] == "same":
            tp += 1
        elif same:
            fp += 1
            fp_pairs.append([l, rr])
        elif r["gt_label"] == "same":
            fn += 1
        else:
            tn += 1
    p = tp / (tp + fp) if tp + fp else 1.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * p * rec / (p + rec) if p and rec else 0.0
    return {"TP": tp, "FP": fp, "FN": fn, "TN": tn, "skipped": skip,
            "precision": round(p, 3), "recall": round(rec, 3), "f1": round(f1, 3),
            "fp_pairs": fp_pairs}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--gt", required=True, type=Path)
    ap.add_argument("--baseline", required=True, type=Path, help="raw tracks_global.jsonl")
    ap.add_argument("--corrected", required=True, type=Path, help="corrected_tracks_global.jsonl")
    args = ap.parse_args()

    gt = load_jsonl(args.gt)
    baseline = {r["tracklet_key"]: r["global_id"] for r in load_jsonl(args.baseline)}
    corrected = {r["tracklet_key"]: r["global_id"] for r in load_jsonl(args.corrected)}

    result = {"baseline_motion_only": score(gt, baseline),
              "number_anchored": score(gt, corrected)}
    print(json.dumps(result, ensure_ascii=False, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
