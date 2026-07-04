"""路 B 后置约束：不重跑 tracker，对 tracks_team.jsonl 做规则过滤。

三条约束：
1. team 时序强制单队 —— 每个 obj_id 全程投票取多数队，强制平滑（干掉"分队错"）。
2. 位移突变切断 —— 相邻帧中心距离 > MAX_STEP 像素，视为串号，把后段切到新 obj_id。
3. 短命 track 过滤 —— 总出现帧数 < MIN_LEN 的 obj_id 整条删掉。

只处理 cls=player，其他类原样透传。

Env:
    SMOOTH_IN       input tracks_team.jsonl
    SMOOTH_OUT      output tracks_smooth.jsonl
    MAX_STEP        相邻帧最大允许位移（像素），default 120
    MIN_LEN         最短 track 长度，default 5
    SMOOTH_SELFTEST=1  run built-in assert self-check
"""
from __future__ import annotations

import json
import os
import sys
from collections import Counter, defaultdict
from pathlib import Path

IN = Path(os.environ.get("SMOOTH_IN", "/tmp/team_cba_hota/tracks_team.jsonl"))
OUT = Path(os.environ.get("SMOOTH_OUT", "/tmp/team_cba_hota/tracks_smooth.jsonl"))
MAX_STEP = float(os.environ.get("MAX_STEP", "120"))
MIN_LEN = int(os.environ.get("MIN_LEN", "5"))
SELFTEST = os.environ.get("SMOOTH_SELFTEST", "0") in {"1", "true", "True"}


def load_rows(path: Path) -> list[dict]:
    with path.open() as f:
        return [json.loads(line) for line in f if line.strip()]


def group_by_id(rows: list[dict]) -> dict[int, list[dict]]:
    by: dict[int, list[dict]] = defaultdict(list)
    for row in rows:
        if row.get("cls") != "player":
            continue
        by[int(row["obj_id"])].append(row)
    for oid in by:
        by[oid].sort(key=lambda r: int(r["frame_idx"]))
    return by


def majority_team(rows: list[dict]) -> str:
    teams = [str(r.get("team", "")) for r in rows if str(r.get("team", "")) in {"A", "B"}]
    if not teams:
        return ""
    return Counter(teams).most_common(1)[0][0]


def force_team(rows: list[dict]) -> tuple[list[dict], int]:
    team = majority_team(rows)
    changed = 0
    out = []
    for r in rows:
        if str(r.get("team", "")) != team and team:
            changed += 1
        out.append({**r, "team": team})
    return out, changed


def split_by_jump(rows: list[dict], max_step: float) -> list[list[dict]]:
    """同一 obj_id 内，相邻帧位移超 max_step 就切断成多段。"""
    segments: list[list[dict]] = []
    cur: list[dict] = []
    prev_cx = prev_cy = None
    prev_frame = None
    for r in rows:
        cx = float(r.get("cx", (int(r["x1"]) + int(r["x2"])) / 2.0))
        cy = float(r.get("cy", (int(r["y1"]) + int(r["y2"])) / 2.0))
        frame = int(r["frame_idx"])
        if cur and prev_cx is not None and prev_frame is not None:
            dist = ((cx - prev_cx) ** 2 + (cy - prev_cy) ** 2) ** 0.5
            gap = frame - prev_frame
            # 归一化到逐帧位移：距离 / 帧间隔
            per_frame = dist / max(1, gap)
            if per_frame > max_step:
                segments.append(cur)
                cur = []
        cur.append(r)
        prev_cx, prev_cy, prev_frame = cx, cy, frame
    if cur:
        segments.append(cur)
    return segments


def smooth(rows: list[dict], max_step: float, min_len: int) -> tuple[list[dict], dict[str, int]]:
    by_id = group_by_id(rows)
    non_player = [r for r in rows if r.get("cls") != "player"]

    next_new_id = max(by_id, default=0) + 1
    out_rows: list[dict] = []
    stats = {
        "input_ids": len(by_id),
        "segments_after_split": 0,
        "dropped_short": 0,
        "team_overridden": 0,
    }

    for oid in sorted(by_id):
        forced, changed = force_team(by_id[oid])
        stats["team_overridden"] += changed
        segments = split_by_jump(forced, max_step)
        stats["segments_after_split"] += len(segments)
        # 第一段保留原 id，后续段给新 id（切断=串号后的部分独立成新 track）
        for idx, seg in enumerate(segments):
            if len(seg) < min_len:
                stats["dropped_short"] += 1
                continue
            assign_id = oid if idx == 0 else next_new_id
            next_new_id += 1 if idx > 0 else 0
            team = majority_team(seg)
            for r in seg:
                out_rows.append({**r, "obj_id": assign_id, "team": team})

    out_rows.extend(non_player)
    out_rows.sort(key=lambda r: (int(r["frame_idx"]), int(r["obj_id"])))
    return out_rows, stats


def _self_check() -> None:
    rows = [
        {"frame_idx": 0, "obj_id": 1, "cls": "player", "cx": 0, "cy": 0, "x1": 0, "y1": 0, "x2": 10, "y2": 10, "team": "A"},
        {"frame_idx": 1, "obj_id": 1, "cls": "player", "cx": 5, "cy": 0, "x1": 0, "y1": 0, "x2": 10, "y2": 10, "team": "B"},
        {"frame_idx": 2, "obj_id": 1, "cls": "player", "cx": 10, "cy": 0, "x1": 0, "y1": 0, "x2": 10, "y2": 10, "team": "A"},
        # 串号：id=1 第 3 帧瞬移到 500
        {"frame_idx": 3, "obj_id": 1, "cls": "player", "cx": 500, "cy": 0, "x1": 0, "y1": 0, "x2": 10, "y2": 10, "team": "A"},
        {"frame_idx": 4, "obj_id": 1, "cls": "player", "cx": 505, "cy": 0, "x1": 0, "y1": 0, "x2": 10, "y2": 10, "team": "A"},
    ]
    out, stats = smooth(rows, max_step=50, min_len=2)
    # team 投票 A 占多数，全部强制 A
    assert all(r["team"] == "A" for r in out if r["obj_id"] == 1 or r["obj_id"] != 1)
    # 位移切断：id=1 应只剩前 3 帧（0,1,2），后 2 帧成新 id
    id1 = [r for r in out if r["obj_id"] == 1]
    assert len(id1) == 3
    new_ids = {r["obj_id"] for r in out if r["obj_id"] != 1}
    assert len(new_ids) == 1
    new_seg = [r for r in out if r["obj_id"] in new_ids]
    assert len(new_seg) == 2
    assert stats["team_overridden"] >= 1


def main() -> int:
    if SELFTEST:
        _self_check()
        print("self-check passed", flush=True)
        return 0
    if not IN.exists():
        print(f"in not found: {IN}", file=sys.stderr, flush=True)
        return 1
    rows = load_rows(IN)
    out_rows, stats = smooth(rows, MAX_STEP, MIN_LEN)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with OUT.open("w") as f:
        for r in out_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(
        f"in_rows={len(rows)} out_rows={len(out_rows)} ids_in={stats['input_ids']} "
        f"segments={stats['segments_after_split']} dropped_short={stats['dropped_short']} team_overridden={stats['team_overridden']} -> {OUT}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
