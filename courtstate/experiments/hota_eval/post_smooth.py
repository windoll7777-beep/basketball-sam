"""路 B 后置约束：不重跑 tracker，对 tracks_team.jsonl 做规则过滤。

三条约束：
1. 人工确认碎片合并 —— 显式 keep_id:merge_id，只允许同 shot、无同帧冲突、同队。
2. team 时序强制单队 —— 每个 obj_id 全程投票取多数队，强制平滑（干掉"分队错"）。
3. 位移突变切断 —— 相邻帧中心距离 > MAX_STEP 像素，视为串号，把后段切到新 obj_id。
4. 短命 track 过滤 —— 总出现帧数 < MIN_LEN 的 obj_id 整条删掉。

只处理 cls=player，其他类原样透传。

Env:
    SMOOTH_IN       input tracks_team.jsonl
    SMOOTH_OUT      output tracks_smooth.jsonl
    MAX_STEP        相邻帧最大允许位移（像素），default 120
    MIN_LEN         最短 track 长度，default 5
    SMOOTH_MERGE_PAIRS 人工确认合并，格式 keep_id:merge_id,...
    MAX_INTERPOLATE_GAP 最多插值的内部缺失帧数，default 0
    MAX_TRACK_GAP   允许的最大内部缺失帧数，超过则切段，default 0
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
MERGE_PAIRS = os.environ.get("SMOOTH_MERGE_PAIRS", "")
MAX_INTERPOLATE_GAP = int(os.environ.get("MAX_INTERPOLATE_GAP", "0"))
MAX_TRACK_GAP = int(os.environ.get("MAX_TRACK_GAP", "0"))
SELFTEST = os.environ.get("SMOOTH_SELFTEST", "0") in {"1", "true", "True"}


def load_rows(path: Path) -> list[dict]:
    with path.open() as f:
        return [json.loads(line) for line in f if line.strip()]

def parse_merge_pairs(value: str) -> list[tuple[int, int]]:
    if not value.strip():
        return []
    pairs: list[tuple[int, int]] = []
    used: set[int] = set()
    for item in value.split(","):
        parts = item.strip().split(":")
        if len(parts) != 2:
            raise ValueError(f"invalid SMOOTH_MERGE_PAIRS item: {item!r}")
        keep_id, merge_id = (int(part) for part in parts)
        if keep_id <= 0 or merge_id <= 0 or keep_id == merge_id:
            raise ValueError(f"invalid merge pair: {keep_id}:{merge_id}")
        if keep_id in used or merge_id in used:
            raise ValueError(f"ID appears in multiple merge pairs: {keep_id}:{merge_id}")
        used.update((keep_id, merge_id))
        pairs.append((keep_id, merge_id))
    return pairs

def apply_manual_merges(rows: list[dict], pairs: list[tuple[int, int]]) -> tuple[list[dict], int]:
    if not pairs:
        return rows, 0
    by_id = group_by_id(rows)
    remap: dict[int, int] = {}
    for keep_id, merge_id in pairs:
        if keep_id not in by_id or merge_id not in by_id:
            raise ValueError(f"merge IDs not found: {keep_id}:{merge_id}")
        keep_rows = by_id[keep_id]
        merge_rows = by_id[merge_id]
        keep_frames = {int(row["frame_idx"]) for row in keep_rows}
        merge_frames = {int(row["frame_idx"]) for row in merge_rows}
        overlap = sorted(keep_frames & merge_frames)
        if overlap:
            raise ValueError(f"merge IDs overlap in frames {overlap}: {keep_id}:{merge_id}")
        keep_shots = {int(row["shot_id"]) for row in keep_rows if row.get("shot_id") is not None}
        merge_shots = {int(row["shot_id"]) for row in merge_rows if row.get("shot_id") is not None}
        if keep_shots and merge_shots and keep_shots != merge_shots:
            raise ValueError(f"merge IDs belong to different shots: {keep_id}:{merge_id}")
        keep_team = majority_team(keep_rows)
        merge_team = majority_team(merge_rows)
        if keep_team and merge_team and keep_team != merge_team:
            raise ValueError(f"merge IDs have conflicting teams: {keep_id}:{merge_id}")
        remap[merge_id] = keep_id
    merged = [
        {**row, "obj_id": remap.get(int(row["obj_id"]), int(row["obj_id"]))}
        if row.get("cls") == "player"
        else row
        for row in rows
    ]
    return merged, len(remap)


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


def split_by_jump(
    rows: list[dict],
    max_step: float,
    max_track_gap: int = 0,
) -> tuple[list[list[dict]], int]:
    """同一 obj_id 内，位移过大或时间断档过长就切断成多段。"""
    if max_track_gap < 0:
        raise ValueError(f"MAX_TRACK_GAP must be >= 0: {max_track_gap}")
    segments: list[list[dict]] = []
    cur: list[dict] = []
    prev_cx = prev_cy = None
    prev_frame = None
    temporal_gap_splits = 0
    for r in rows:
        cx = float(r.get("cx", (int(r["x1"]) + int(r["x2"])) / 2.0))
        cy = float(r.get("cy", (int(r["y1"]) + int(r["y2"])) / 2.0))
        frame = int(r["frame_idx"])
        if cur and prev_cx is not None and prev_frame is not None:
            dist = ((cx - prev_cx) ** 2 + (cy - prev_cy) ** 2) ** 0.5
            gap = frame - prev_frame
            # 归一化到逐帧位移：距离 / 帧间隔
            per_frame = dist / max(1, gap)
            missing_frames = gap - 1
            temporal_split = max_track_gap > 0 and missing_frames > max_track_gap
            if temporal_split:
                temporal_gap_splits += 1
            if per_frame > max_step or temporal_split:
                segments.append(cur)
                cur = []
        cur.append(r)
        prev_cx, prev_cy, prev_frame = cx, cy, frame
    if cur:
        segments.append(cur)
    return segments, temporal_gap_splits

def interpolate_short_gaps(rows: list[dict], max_gap: int) -> tuple[list[dict], int]:
    if max_gap < 0:
        raise ValueError(f"MAX_INTERPOLATE_GAP must be >= 0: {max_gap}")
    if max_gap == 0 or len(rows) < 2:
        return rows, 0
    out: list[dict] = []
    interpolated = 0
    for current, following in zip(rows, rows[1:]):
        out.append(current)
        current_frame = int(current["frame_idx"])
        following_frame = int(following["frame_idx"])
        missing = following_frame - current_frame - 1
        if missing < 1 or missing > max_gap:
            continue
        for offset in range(1, missing + 1):
            ratio = offset / (missing + 1)
            row = dict(current)
            row["frame_idx"] = current_frame + offset
            for field in ("x1", "y1", "x2", "y2"):
                row[field] = int(round(float(current[field]) + (float(following[field]) - float(current[field])) * ratio))
            row["score"] = min(float(current.get("score", 1.0)), float(following.get("score", 1.0)))
            row["interpolated"] = True
            row["interpolation_prev_tracklet_id"] = current.get("tracklet_id")
            row["interpolation_next_tracklet_id"] = following.get("tracklet_id")
            if "cx" in row:
                row["cx"] = (row["x1"] + row["x2"]) / 2.0
            if "cy" in row:
                row["cy"] = (row["y1"] + row["y2"]) / 2.0
            if "area" in row:
                row["area"] = max(0, row["x2"] - row["x1"]) * max(0, row["y2"] - row["y1"])
            out.append(row)
            interpolated += 1
    out.append(rows[-1])
    return out, interpolated


def smooth(
    rows: list[dict],
    max_step: float,
    min_len: int,
    merge_pairs: list[tuple[int, int]] | None = None,
    max_interpolate_gap: int = 0,
    max_track_gap: int = 0,
) -> tuple[list[dict], dict[str, int]]:
    rows, merged_ids = apply_manual_merges(rows, merge_pairs or [])
    by_id = group_by_id(rows)
    non_player = [r for r in rows if r.get("cls") != "player"]

    next_new_id = max(by_id, default=0) + 1
    out_rows: list[dict] = []
    stats = {
        "input_ids": len(by_id),
        "segments_after_split": 0,
        "dropped_short": 0,
        "team_overridden": 0,
        "manual_merged_ids": merged_ids,
        "interpolated_rows": 0,
        "temporal_gap_splits": 0,
    }

    for oid in sorted(by_id):
        forced, changed = force_team(by_id[oid])
        stats["team_overridden"] += changed
        segments, temporal_gap_splits = split_by_jump(forced, max_step, max_track_gap)
        stats["temporal_gap_splits"] += temporal_gap_splits
        stats["segments_after_split"] += len(segments)
        # 第一段保留原 id，后续段给新 id（切断=串号后的部分独立成新 track）
        for idx, seg in enumerate(segments):
            if len(seg) < min_len:
                stats["dropped_short"] += 1
                continue
            expanded, interpolated = interpolate_short_gaps(seg, max_interpolate_gap)
            stats["interpolated_rows"] += interpolated
            assign_id = oid if idx == 0 else next_new_id
            next_new_id += 1 if idx > 0 else 0
            team = majority_team(seg)
            for r in expanded:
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
    merge_rows = [
        {"frame_idx": 0, "shot_id": 1, "obj_id": 1, "cls": "player", "x1": 0, "y1": 0, "x2": 10, "y2": 10, "team": "A"},
        {"frame_idx": 2, "shot_id": 1, "obj_id": 2, "cls": "player", "x1": 2, "y1": 0, "x2": 12, "y2": 10, "team": "A"},
    ]
    merged, merge_stats = smooth(merge_rows, max_step=50, min_len=1, merge_pairs=[(1, 2)])
    assert {r["obj_id"] for r in merged} == {1}
    assert merge_stats["manual_merged_ids"] == 1
    try:
        smooth(
            merge_rows + [{**merge_rows[1], "frame_idx": 0}],
            max_step=50,
            min_len=1,
            merge_pairs=[(1, 2)],
        )
    except ValueError:
        pass
    else:
        raise AssertionError("overlapping merge was accepted")
    gap_rows = [
        {"frame_idx": 0, "obj_id": 3, "cls": "player", "x1": 0, "y1": 0, "x2": 10, "y2": 10, "score": 0.9, "team": "A", "tracklet_id": 3},
        {"frame_idx": 3, "obj_id": 3, "cls": "player", "x1": 6, "y1": 3, "x2": 16, "y2": 13, "score": 0.8, "team": "A", "tracklet_id": 3},
    ]
    interpolated_rows, interpolation_stats = smooth(
        gap_rows,
        max_step=50,
        min_len=2,
        max_interpolate_gap=2,
    )
    assert [r["frame_idx"] for r in interpolated_rows] == [0, 1, 2, 3]
    assert [r["x1"] for r in interpolated_rows] == [0, 2, 4, 6]
    assert sum(bool(r.get("interpolated")) for r in interpolated_rows) == 2
    assert interpolation_stats["interpolated_rows"] == 2
    unchanged_rows, unchanged_stats = smooth(gap_rows, max_step=50, min_len=2)
    assert [r["frame_idx"] for r in unchanged_rows] == [0, 3]
    assert unchanged_stats["interpolated_rows"] == 0
    temporal_rows = [
        {"frame_idx": 0, "obj_id": 4, "cls": "player", "x1": 0, "y1": 0, "x2": 10, "y2": 10, "score": 0.9, "team": "A"},
        {"frame_idx": 1, "obj_id": 4, "cls": "player", "x1": 1, "y1": 0, "x2": 11, "y2": 10, "score": 0.9, "team": "A"},
        {"frame_idx": 15, "obj_id": 4, "cls": "player", "x1": 2, "y1": 0, "x2": 12, "y2": 10, "score": 0.9, "team": "A"},
        {"frame_idx": 16, "obj_id": 4, "cls": "player", "x1": 3, "y1": 0, "x2": 13, "y2": 10, "score": 0.9, "team": "A"},
    ]
    split_rows, split_stats = smooth(temporal_rows, max_step=50, min_len=2, max_track_gap=12)
    assert len({r["obj_id"] for r in split_rows}) == 2
    assert split_stats["temporal_gap_splits"] == 1
    unsplit_rows, unsplit_stats = smooth(temporal_rows, max_step=50, min_len=2)
    assert len({r["obj_id"] for r in unsplit_rows}) == 1
    assert unsplit_stats["temporal_gap_splits"] == 0


def main() -> int:
    if SELFTEST:
        _self_check()
        print("self-check passed", flush=True)
        return 0
    if not IN.exists():
        print(f"in not found: {IN}", file=sys.stderr, flush=True)
        return 1
    rows = load_rows(IN)
    merge_pairs = parse_merge_pairs(MERGE_PAIRS)
    out_rows, stats = smooth(
        rows,
        MAX_STEP,
        MIN_LEN,
        merge_pairs,
        MAX_INTERPOLATE_GAP,
        MAX_TRACK_GAP,
    )
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with OUT.open("w") as f:
        for r in out_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(
        f"in_rows={len(rows)} out_rows={len(out_rows)} ids_in={stats['input_ids']} "
        f"manual_merged_ids={stats['manual_merged_ids']} segments={stats['segments_after_split']} "
        f"temporal_gap_splits={stats['temporal_gap_splits']} interpolated_rows={stats['interpolated_rows']} "
        f"dropped_short={stats['dropped_short']} "
        f"team_overridden={stats['team_overridden']} -> {OUT}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
