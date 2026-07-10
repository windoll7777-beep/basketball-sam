"""清 GT 中的非球员 track。

从 gt/gt.txt 删除指定 obj_id 的所有行（裁判/教练/观众/空框噪声）。
tracks (predictions) 不动 — tracker 真实输出保留，让指标反映其缺陷。
保留原文件为 .raw 备份。

Env:
  GT_ROOT  默认 /tmp/cba_tracking_cycle/gt/v1
"""
from __future__ import annotations

import os
import shutil
import sys
from pathlib import Path

ROOT = Path(os.environ.get("GT_ROOT", "/tmp/cba_tracking_cycle/gt/v1"))

# 每 clip 要清的非球员 obj_id
DROP = {
    "clip1": {284, 315, 98},
    "clip2": {38, 244, 286},
    "clip3": {191, 305, 221},
}


def main() -> int:
    total_before = total_after = 0
    for clip, drop_ids in DROP.items():
        gt = ROOT / clip / "gt" / "gt.txt"
        if not gt.exists():
            print(f"  [skip] {clip}: {gt} not found")
            continue
        raw = gt.with_suffix(".txt.raw")
        if not raw.exists():
            shutil.copy2(gt, raw)
        lines = raw.read_text().splitlines()
        kept = []
        dropped_counts: dict[int, int] = {}
        for ln in lines:
            p = ln.split(",")
            if len(p) > 1:
                oid = int(p[1])
                if oid in drop_ids:
                    dropped_counts[oid] = dropped_counts.get(oid, 0) + 1
                    continue
            kept.append(ln)
        gt.write_text("\n".join(kept) + "\n")
        print(f"=== {clip} ===")
        for oid in sorted(drop_ids):
            print(f"  dropped id={oid}: {dropped_counts.get(oid, 0)} lines (not present)")
        print(f"  {len(lines)} -> {len(kept)} lines  (raw backup: {raw.name})")
        total_before += len(lines)
        total_after += len(kept)
    print(f"\nTOTAL {total_before} -> {total_after} (removed {total_before - total_after})")
    print("tracks (predictions) 未动 — 原样保留")
    return 0


if __name__ == "__main__":
    sys.exit(main())
