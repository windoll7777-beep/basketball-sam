"""创建两版 GT identity 修正版用于对比。

基于已清非球员的 /tmp/cba_tracking_cycle/gt/v1：
- v1_cleanmerge：只应用干净归并
- v1_noisymerge：clean + noisy 归并

只修改 GT obj_id；tracker predictions 不动。
"""
from __future__ import annotations

import os
import shutil
import sys
from pathlib import Path

SRC = Path(os.environ.get("GT_SRC", "/tmp/cba_tracking_cycle/gt/v1"))
BASE = Path(os.environ.get("GT_BASE", "/tmp/cba_tracking_cycle/gt"))
CLIPS = ["clip1", "clip2", "clip3"]

CLEAN_MERGES = {
    "clip2": {49: 243, 55: 270, 50: 47},
    "clip3": {219: 204, 356: 215},
}

NOISY_MERGES = {
    "clip2": {275: 274},
    "clip3": {353: 182, 220: 210, 227: 223, 228: 223},
}


def copy_base(dst: Path) -> None:
    if dst.exists():
        shutil.rmtree(dst)
    shutil.copytree(SRC, dst)


def rewrite_ids(gt_path: Path, mapping: dict[int, int]) -> int:
    changed = 0
    out = []
    for line in gt_path.read_text().splitlines():
        parts = line.split(",")
        if len(parts) > 1:
            obj_id = int(parts[1])
            if obj_id in mapping:
                parts[1] = str(mapping[obj_id])
                changed += 1
        out.append(",".join(parts))
    gt_path.write_text("\n".join(out) + "\n")
    return changed


def rebuild_combined(root: Path) -> int:
    out = []
    offset = 0
    for clip in CLIPS:
        gt_path = root / clip / "gt" / "gt.txt"
        clip_frames = []
        for line in gt_path.read_text().splitlines():
            parts = line.split(",")
            if len(parts) < 2:
                continue
            frame = int(parts[0])
            clip_frames.append(frame)
            parts[0] = str(frame + offset)
            out.append(",".join(parts))
        offset += max(clip_frames, default=0)
    combined = root / "combined" / "gt" / "gt.txt"
    combined.parent.mkdir(parents=True, exist_ok=True)
    combined.write_text("\n".join(out) + "\n")
    return len(out)


def merged_mapping(extra: dict[str, dict[int, int]] | None = None) -> dict[str, dict[int, int]]:
    mapping = {clip: dict(CLEAN_MERGES.get(clip, {})) for clip in CLIPS}
    if extra:
        for clip, values in extra.items():
            mapping.setdefault(clip, {}).update(values)
    return mapping


def apply_variant(name: str, extra: dict[str, dict[int, int]] | None = None) -> None:
    dst = BASE / name
    copy_base(dst)
    mapping = merged_mapping(extra)
    print(f"=== {name} ===", flush=True)
    for clip in CLIPS:
        clip_mapping = mapping.get(clip, {})
        if not clip_mapping:
            continue
        changed = rewrite_ids(dst / clip / "gt" / "gt.txt", clip_mapping)
        print(f"  {clip}: {clip_mapping} changed_lines={changed}", flush=True)
    lines = rebuild_combined(dst)
    print(f"  combined lines={lines}", flush=True)


def main() -> int:
    apply_variant("v1_cleanmerge")
    apply_variant("v1_noisymerge", NOISY_MERGES)
    return 0


if __name__ == "__main__":
    sys.exit(main())
