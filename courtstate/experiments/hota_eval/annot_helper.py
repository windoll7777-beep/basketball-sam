"""Phase 2 — 生成 player GT 草稿 + 修正模板 + review 视频。

默认自动挑一个更干净的连续窗口，减少人工修正量。
支持直接吃 team_cluster 产出的 team-aware tracks.jsonl，网页里可显示红/蓝两队。

Env:
    ANNOT_TRACKS       input tracks.jsonl or tracks_team.jsonl
    ANNOT_VIDEO        input video
    ANNOT_MAX_FRAMES   window size, default 300
    ANNOT_START_FRAME  optional explicit start frame; set 时跳过自动选窗
    ANNOT_OUT_DIR      output dir, writes gt_draft.txt/corrections.csv/review.mp4/window_report.json/tracks_window.json
    ANNOT_SELFTEST=1   run built-in assert self-check
"""
from __future__ import annotations

import csv
import json
import os
import sys
from collections import defaultdict
from pathlib import Path

import cv2

TRACKS = Path(os.environ.get("ANNOT_TRACKS", "runs/cba2_occ_rec2/tracks.jsonl"))
VIDEO = Path(os.environ.get("ANNOT_VIDEO", "input_video/cba_test1.mov"))
MAX_FRAMES = int(os.environ.get("ANNOT_MAX_FRAMES", "300"))
START_FRAME_ENV = os.environ.get("ANNOT_START_FRAME", "").strip()
OUT_DIR = Path(os.environ.get("ANNOT_OUT_DIR", "/tmp/hota_annot"))
SELFTEST = os.environ.get("ANNOT_SELFTEST", "0") in {"1", "true", "True"}
# 多短段模式：ANNOT_MULTI=N 选 N 个互不重叠的短段，每段独立产物（clipN_ 前缀）
MULTI = int(os.environ.get("ANNOT_MULTI", "1"))
MULTI_GAP = int(os.environ.get("ANNOT_MULTI_GAP", str(MAX_FRAMES)))

PLAYER_PALETTE = [
    (0, 255, 0),
    (255, 0, 0),
    (0, 165, 255),
    (255, 0, 255),
    (0, 255, 255),
    (255, 255, 0),
    (0, 128, 255),
    (203, 192, 255),
    (180, 105, 255),
    (128, 0, 128),
]


def color_for(obj_id: int, team: str = "") -> tuple[int, int, int]:
    if team == "A":
        return (0, 0, 255)
    if team == "B":
        return (255, 128, 0)
    return PLAYER_PALETTE[obj_id % len(PLAYER_PALETTE)]


def label_for(obj_id: int, team: str = "") -> str:
    return f"{team}{obj_id}" if team else f"P{obj_id}"


def load_players(path: Path) -> dict[int, list[dict[str, int | str]]]:
    by_frame: dict[int, list[dict[str, int | str]]] = defaultdict(list)
    with path.open() as f:
        for line in f:
            row = json.loads(line)
            if row.get("cls") != "player":
                continue
            frame_idx = int(row["frame_idx"])
            by_frame[frame_idx].append(
                {
                    "frame_idx": frame_idx,
                    "obj_id": int(row["obj_id"]),
                    "x1": int(row["x1"]),
                    "y1": int(row["y1"]),
                    "x2": int(row["x2"]),
                    "y2": int(row["y2"]),
                    "team": str(row.get("team", "")),
                }
            )
    return by_frame


def frame_ids(by_frame: dict[int, list[dict[str, int | str]]], frame_idx: int) -> set[int]:
    return {int(row["obj_id"]) for row in by_frame.get(frame_idx, [])}


def count_short_lived_ids(
    by_frame: dict[int, list[dict[str, int | str]]],
    start_frame: int,
    end_frame: int,
) -> int:
    counts: dict[int, int] = defaultdict(int)
    for frame_idx in range(start_frame, end_frame + 1):
        for obj_id in frame_ids(by_frame, frame_idx):
            counts[obj_id] += 1
    return sum(1 for seen in counts.values() if seen <= 3)


def _pairwise_min_distance(rows: list[dict[str, int | str]]) -> float:
    """帧内所有框中心两两最小距离的均值。人群密集时小。"""
    centers = [box_center(r) for r in rows]
    if len(centers) < 2:
        return 9999.0
    dists: list[float] = []
    for i in range(len(centers)):
        for j in range(i + 1, len(centers)):
            dx = centers[i][0] - centers[j][0]
            dy = centers[i][1] - centers[j][1]
            dists.append((dx * dx + dy * dy) ** 0.5)
    dists.sort()
    # 取最小的三分之一均值（关注最挤的那团），避开远处散落的人拉高均值
    k = max(1, len(dists) // 3)
    return sum(dists[:k]) / k


def score_window(
    by_frame: dict[int, list[dict[str, int | str]]],
    start_frame: int,
    window_size: int,
) -> dict[str, int | float]:
    end_frame = start_frame + window_size - 1
    counts: list[int] = []
    transitions = 0
    density_penalty = 0.0
    sampled = 0
    for frame_idx in range(start_frame, end_frame + 1):
        rows = by_frame.get(frame_idx, [])
        curr_ids = {int(r["obj_id"]) for r in rows}
        counts.append(len(curr_ids))
        if frame_idx > start_frame:
            prev_ids = frame_ids(by_frame, frame_idx - 1)
            transitions += len(curr_ids.symmetric_difference(prev_ids))
        # 每 5 帧采样一次密度（省算力），密集就重罚
        if sampled % 5 == 0 and rows:
            min_dist = _pairwise_min_distance(rows)
            if min_dist < 60:  # 框中心很近 = 挤在一起
                density_penalty += (60 - min_dist) * 8
        sampled += 1
    non_empty = sum(1 for count in counts if count > 0)
    if non_empty == 0:
        return {
            "start_frame": start_frame,
            "end_frame": end_frame,
            "score": -10**9,
            "non_empty_frames": 0,
            "mean_count": 0.0,
            "count_range": 0,
            "transitions": transitions,
            "short_lived_ids": 0,
            "density_penalty": round(density_penalty, 1),
        }

    count_range = max(counts) - min(counts)
    short_lived_ids = count_short_lived_ids(by_frame, start_frame, end_frame)
    mean_count = sum(counts) / len(counts)
    empty_frames = window_size - non_empty
    score = int(
        non_empty * 1000
        - transitions * 20
        - count_range * 50
        - short_lived_ids * 30
        - empty_frames * 200
        - density_penalty
    )
    return {
        "start_frame": start_frame,
        "end_frame": end_frame,
        "score": score,
        "non_empty_frames": non_empty,
        "mean_count": round(mean_count, 3),
        "count_range": count_range,
        "transitions": transitions,
        "short_lived_ids": short_lived_ids,
        "density_penalty": round(density_penalty, 1),
    }


def select_window(
    by_frame: dict[int, list[dict[str, int | str]]],
    window_size: int,
    explicit_start: int | None,
) -> tuple[int, int, list[dict[str, int | float]]]:
    if not by_frame:
        return 0, max(window_size - 1, 0), []
    min_frame = min(by_frame)
    max_frame = max(by_frame)
    if explicit_start is not None:
        start_frame = max(min_frame, explicit_start)
        end_frame = min(start_frame + window_size - 1, max_frame)
        return start_frame, end_frame, []
    if max_frame - min_frame + 1 <= window_size:
        return min_frame, max_frame, [score_window(by_frame, min_frame, max_frame - min_frame + 1)]

    candidates = [
        score_window(by_frame, start_frame, window_size)
        for start_frame in range(min_frame, max_frame - window_size + 2)
    ]
    candidates.sort(key=lambda item: (float(item["score"]), float(item["mean_count"])), reverse=True)
    best = candidates[0]
    return int(best["start_frame"]), int(best["end_frame"]), candidates[:5]


def select_multi_windows(
    by_frame: dict[int, list[dict[str, int | str]]],
    window_size: int,
    count: int,
    min_gap: int,
) -> list[tuple[int, int]]:
    """选 count 个互不重叠（间隔 >= min_gap）的高分短段，避开跳球混战。"""
    if not by_frame:
        return []
    min_frame = min(by_frame)
    max_frame = max(by_frame)
    if max_frame - min_frame + 1 <= window_size:
        return [(min_frame, max_frame)]
    candidates = [
        score_window(by_frame, start_frame, window_size)
        for start_frame in range(min_frame, max_frame - window_size + 2)
    ]
    candidates.sort(key=lambda item: float(item["score"]), reverse=True)
    chosen: list[tuple[int, int]] = []
    for cand in candidates:
        s, e = int(cand["start_frame"]), int(cand["end_frame"])
        if all(s > prev_e + min_gap or e < prev_s - min_gap for prev_s, prev_e in chosen):
            chosen.append((s, e))
            if len(chosen) >= count:
                break
    return chosen


def slice_players(
    by_frame: dict[int, list[dict[str, int | str]]],
    start_frame: int,
    end_frame: int,
) -> dict[int, list[dict[str, int | str]]]:
    return {
        frame_idx: by_frame[frame_idx]
        for frame_idx in range(start_frame, end_frame + 1)
        if frame_idx in by_frame
    }


def box_area(row: dict[str, int | str]) -> int:
    return max(0, int(row["x2"]) - int(row["x1"])) * max(0, int(row["y2"]) - int(row["y1"]))


def intersection_area(a: dict[str, int | str], b: dict[str, int | str]) -> int:
    x1 = max(int(a["x1"]), int(b["x1"]))
    y1 = max(int(a["y1"]), int(b["y1"]))
    x2 = min(int(a["x2"]), int(b["x2"]))
    y2 = min(int(a["y2"]), int(b["y2"]))
    return max(0, x2 - x1) * max(0, y2 - y1)


def box_center(row: dict[str, int | str]) -> tuple[float, float]:
    return (
        (int(row["x1"]) + int(row["x2"])) / 2.0,
        (int(row["y1"]) + int(row["y2"])) / 2.0,
    )


def same_team(a: dict[str, int | str], b: dict[str, int | str]) -> bool:
    team_a = str(a.get("team", ""))
    team_b = str(b.get("team", ""))
    return not team_a or not team_b or team_a == team_b


def is_duplicate_box(a: dict[str, int | str], b: dict[str, int | str]) -> bool:
    inter = intersection_area(a, b)
    if inter <= 0:
        return False
    area_a = box_area(a)
    area_b = box_area(b)
    if area_a == 0 or area_b == 0:
        return False
    smaller = min(area_a, area_b)
    larger = max(area_a, area_b)
    overlap_small = inter / smaller
    overlap_union = inter / (area_a + area_b - inter)
    ax, ay = box_center(a)
    bx, by = box_center(b)
    dx = abs(ax - bx)
    dy = abs(ay - by)
    aw = max(1, int(a["x2"]) - int(a["x1"]))
    ah = max(1, int(a["y2"]) - int(a["y1"]))
    bw = max(1, int(b["x2"]) - int(b["x1"]))
    bh = max(1, int(b["y2"]) - int(b["y1"]))
    center_close = dx <= min(aw, bw) * 0.25 and dy <= min(ah, bh) * 0.25
    # ponytail: 不再用 same_team 守卫 —— team_cluster 按 box 单独判队，
    # 同人重复框常被判成不同队，加守卫会放走这些重复框。
    return overlap_small >= 0.6 or overlap_union >= 0.4 or (center_close and inter / larger >= 0.45)


def team_sort_key(row: dict[str, int | str]) -> tuple[str, int, int, int]:
    return (str(row.get("team", "")), int(row["x1"]), int(row["y1"]), int(row["obj_id"]))


def majority_team(rows: list[dict[str, int | str]]) -> str:
    counts: dict[str, int] = defaultdict(int)
    for row in rows:
        counts[str(row.get("team", ""))] += 1
    return max(counts, key=counts.get)


def dedupe_frame_rows(rows: list[dict[str, int | str]]) -> list[dict[str, int | str]]:
    if len(rows) <= 1:
        return rows
    todo = list(range(len(rows)))
    groups: list[list[int]] = []
    while todo:
        seed = todo.pop()
        group = [seed]
        stack = [seed]
        while stack:
            curr = stack.pop()
            rest = []
            for idx in todo:
                if is_duplicate_box(rows[curr], rows[idx]):
                    group.append(idx)
                    stack.append(idx)
                else:
                    rest.append(idx)
            todo = rest
        groups.append(group)
    kept: list[dict[str, int | str]] = []
    for group in groups:
        group_rows = [rows[idx] for idx in group]
        team = majority_team(group_rows)
        same_team_rows = [row for row in group_rows if str(row.get("team", "")) == team] or group_rows
        chosen = min(same_team_rows, key=box_area)
        kept.append({**chosen, "team": team})
    return sorted(kept, key=team_sort_key)


def dedupe_players(
    by_frame: dict[int, list[dict[str, int | str]]],
) -> dict[int, list[dict[str, int | str]]]:
    return {frame_idx: dedupe_frame_rows(rows) for frame_idx, rows in by_frame.items()}


def count_multi_box_frames(
    before: dict[int, list[dict[str, int | str]]],
    after: dict[int, list[dict[str, int | str]]],
) -> int:
    count = 0
    for frame_idx, rows in before.items():
        if len(rows) > len(after.get(frame_idx, [])):
            count += 1
    return count


def team_prefix_stats(by_frame: dict[int, list[dict[str, int | str]]]) -> dict[str, int]:
    counts = {"A": 0, "B": 0, "unknown": 0}
    for rows in by_frame.values():
        for row in rows:
            team = str(row.get("team", ""))
            if team == "A":
                counts["A"] += 1
            elif team == "B":
                counts["B"] += 1
            else:
                counts["unknown"] += 1
    return counts


def has_team_info(by_frame: dict[int, list[dict[str, int | str]]]) -> bool:
    return any(str(row.get("team", "")) in {"A", "B"} for rows in by_frame.values() for row in rows)


def write_gt_draft(by_frame: dict[int, list[dict[str, int | str]]], out_path: Path) -> int:
    rows = 0
    with out_path.open("w") as f:
        for frame_idx in sorted(by_frame):
            for row in sorted(by_frame[frame_idx], key=lambda item: int(item["obj_id"])):
                x1 = float(row["x1"])
                y1 = float(row["y1"])
                w = float(row["x2"]) - x1
                h = float(row["y2"]) - y1
                f.write(
                    f"{frame_idx + 1},{int(row['obj_id'])},{x1:.2f},{y1:.2f},{w:.2f},{h:.2f},-1.0000,1,1\n"
                )
                rows += 1
    return rows


def write_corrections_template(out_path: Path) -> None:
    with out_path.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["action", "frame", "id", "start_frame", "end_frame", "from_id", "to_id"])


def collect_dedupe_stats(
    before: dict[int, list[dict[str, int | str]]],
    after: dict[int, list[dict[str, int | str]]],
) -> dict[str, int]:
    before_boxes = sum(len(rows) for rows in before.values())
    after_boxes = sum(len(rows) for rows in after.values())
    stats = {
        "before_boxes": before_boxes,
        "after_boxes": after_boxes,
        "removed_boxes": before_boxes - after_boxes,
        "affected_frames": count_multi_box_frames(before, after),
    }
    stats.update({f"team_{k}": v for k, v in team_prefix_stats(after).items()})
    return stats


def write_window_report(
    out_path: Path,
    start_frame: int,
    end_frame: int,
    top_candidates: list[dict[str, int | float]],
    explicit_start: int | None,
    dedupe_stats: dict[str, int],
    team_aware: bool,
) -> None:
    report = {
        "selected": {
            "start_frame": start_frame,
            "end_frame": end_frame,
            "frames": end_frame - start_frame + 1,
            "mode": "manual" if explicit_start is not None else "auto",
        },
        "scoring": {
            "goal": "优先玩家数稳定、id 进入/离开少、短命 id 少、空帧少的窗口",
            "formula": "score = non_empty*1000 - transitions*20 - count_range*50 - short_lived_ids*30 - empty_frames*200",
        },
        "team_aware": team_aware,
        "dedupe": dedupe_stats,
        "top_candidates": top_candidates,
    }
    out_path.write_text(json.dumps(report, ensure_ascii=False, indent=2))


def write_tracks_window_json(
    out_path: Path,
    by_frame: dict[int, list[dict[str, int | str]]],
    start_frame: int,
    end_frame: int,
    team_aware: bool,
) -> None:
    frames = []
    for frame_idx in range(start_frame, end_frame + 1):
        rows = []
        for row in sorted(by_frame.get(frame_idx, []), key=team_sort_key):
            obj_id = int(row["obj_id"])
            team = str(row.get("team", ""))
            rows.append(
                {
                    "obj_id": obj_id,
                    "team": team,
                    "x1": int(row["x1"]),
                    "y1": int(row["y1"]),
                    "x2": int(row["x2"]),
                    "y2": int(row["y2"]),
                    "label": label_for(obj_id, team),
                    "color": list(color_for(obj_id, team)),
                }
            )
        frames.append(
            {
                "frame_idx": frame_idx,
                "clip_frame": frame_idx - start_frame,
                "rows": rows,
            }
        )
    payload = {
        "start_frame": start_frame,
        "end_frame": end_frame,
        "team_aware": team_aware,
        "frames": frames,
    }
    out_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2))


def write_review_video(
    by_frame: dict[int, list[dict[str, int | str]]],
    video_path: Path,
    out_path: Path,
    start_frame: int,
    end_frame: int,
) -> int:
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"cannot open video: {video_path}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    writer = cv2.VideoWriter(
        str(out_path),
        cv2.VideoWriter_fourcc(*"mp4v"),
        fps,
        (width, height),
    )
    if not writer.isOpened():
        raise RuntimeError(f"cannot open writer: {out_path}")

    cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)
    frame_idx = start_frame
    written = 0
    while frame_idx <= end_frame:
        ok, frame = cap.read()
        if not ok:
            break
        for row in by_frame.get(frame_idx, []):
            x1 = int(row["x1"])
            y1 = int(row["y1"])
            x2 = int(row["x2"])
            y2 = int(row["y2"])
            obj_id = int(row["obj_id"])
            team = str(row.get("team", ""))
            color = color_for(obj_id, team)
            label = label_for(obj_id, team)
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
            (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
            cv2.rectangle(frame, (x1, max(y1 - th - 6, 0)), (x1 + tw + 4, y1), color, -1)
            cv2.putText(
                frame,
                label,
                (x1 + 2, max(y1 - 4, 12)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (0, 0, 0),
                1,
                cv2.LINE_AA,
            )
        cv2.putText(
            frame,
            f"frame={frame_idx + 1} clip={written + 1}",
            (12, 28),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )
        writer.write(frame)
        frame_idx += 1
        written += 1

    cap.release()
    writer.release()
    return written


def _self_check() -> None:
    stable: dict[int, list[dict[str, int | str]]] = {}
    for frame_idx in range(4):
        stable[frame_idx] = [
            {"frame_idx": frame_idx, "obj_id": 1, "x1": 0, "y1": 0, "x2": 10, "y2": 10, "team": "A"},
            {"frame_idx": frame_idx, "obj_id": 2, "x1": 20, "y1": 20, "x2": 30, "y2": 30, "team": "B"},
        ]
    noisy = {
        4: [{"frame_idx": 4, "obj_id": 8, "x1": 0, "y1": 0, "x2": 10, "y2": 10, "team": "A"}],
        5: [{"frame_idx": 5, "obj_id": 9, "x1": 0, "y1": 0, "x2": 10, "y2": 10, "team": "B"}],
        6: [],
        7: [{"frame_idx": 7, "obj_id": 10, "x1": 0, "y1": 0, "x2": 10, "y2": 10, "team": "A"}],
    }
    data = {**stable, **noisy}

    # 人群密度评分：挤在一起应该得分更低
    dense = {
        0: [
            {"frame_idx": 0, "obj_id": 1, "x1": 0, "y1": 0, "x2": 10, "y2": 10, "team": "A"},
            {"frame_idx": 0, "obj_id": 2, "x1": 5, "y1": 5, "x2": 15, "y2": 15, "team": "B"},
        ],
    }
    spread = {
        0: [
            {"frame_idx": 0, "obj_id": 1, "x1": 0, "y1": 0, "x2": 10, "y2": 10, "team": "A"},
            {"frame_idx": 0, "obj_id": 2, "x1": 200, "y1": 200, "x2": 210, "y2": 210, "team": "B"},
        ],
    }
    score_dense = score_window(dense, 0, 1)["score"]
    score_spread = score_window(spread, 0, 1)["score"]
    assert score_spread > score_dense, f"spread should score higher: {score_spread} vs {score_dense}"

    start_frame, end_frame, top = select_window(data, 4, None)
    assert start_frame == 0
    assert end_frame == 3
    assert top[0]["transitions"] == 0
    sliced = slice_players(data, start_frame, end_frame)
    assert len(sliced) == 4
    assert sum(len(rows) for rows in sliced.values()) == 8

    duplicated = {
        0: [
            {"frame_idx": 0, "obj_id": 1, "x1": 0, "y1": 0, "x2": 10, "y2": 10, "team": "A"},
            {"frame_idx": 0, "obj_id": 2, "x1": 1, "y1": 1, "x2": 11, "y2": 11, "team": "A"},
            {"frame_idx": 0, "obj_id": 3, "x1": 30, "y1": 30, "x2": 40, "y2": 40, "team": "B"},
        ]
    }
    deduped = dedupe_players(duplicated)
    assert len(deduped[0]) == 2
    stats = collect_dedupe_stats(duplicated, deduped)
    assert stats["removed_boxes"] == 1
    assert stats["affected_frames"] == 1
    assert stats["team_A"] == 1
    assert stats["team_B"] == 1

    cross_team = {
        0: [
            {"frame_idx": 0, "obj_id": 1, "x1": 0, "y1": 0, "x2": 10, "y2": 10, "team": "A"},
            {"frame_idx": 0, "obj_id": 2, "x1": 1, "y1": 1, "x2": 11, "y2": 11, "team": "B"},
        ]
    }
    cross_team_out = dedupe_players(cross_team)
    assert len(cross_team_out[0]) == 1
    assert cross_team_out[0][0]["team"] in {"A", "B"}

    tmp = Path("/tmp/annot_helper_tracks_window_selftest.json")
    write_tracks_window_json(tmp, sliced, start_frame, end_frame, True)
    payload = json.loads(tmp.read_text())
    assert payload["team_aware"] is True
    assert payload["frames"][0]["rows"][0]["label"] == "A1"
    tmp.unlink(missing_ok=True)

    report_tmp = Path("/tmp/annot_helper_report_selftest.json")
    write_window_report(report_tmp, 0, 3, top, None, stats, True)
    report = json.loads(report_tmp.read_text())
    assert report["dedupe"]["removed_boxes"] == 1
    assert report["team_aware"] is True
    report_tmp.unlink(missing_ok=True)


def _process_window(
    players_all: dict[int, list[dict[str, int | str]]],
    team_aware: bool,
    start_frame: int,
    end_frame: int,
    top_candidates: list[dict[str, int | float]],
    explicit_start: int | None,
    prefix: str,
) -> None:
    """处理单个窗口：去重 + 写 gt/corrections/report/tracks_window/review。"""
    gt_path = OUT_DIR / f"{prefix}gt_draft.txt"
    corrections_path = OUT_DIR / f"{prefix}corrections.csv"
    review_path = OUT_DIR / f"{prefix}review.mp4"
    report_path = OUT_DIR / f"{prefix}window_report.json"
    tracks_window_path = OUT_DIR / f"{prefix}tracks_window.json"

    players_raw = slice_players(players_all, start_frame, end_frame)
    players = dedupe_players(players_raw)
    dedupe_stats = collect_dedupe_stats(players_raw, players)
    gt_rows = write_gt_draft(players, gt_path)
    write_corrections_template(corrections_path)
    write_window_report(report_path, start_frame, end_frame, top_candidates, explicit_start, dedupe_stats, team_aware)
    write_tracks_window_json(tracks_window_path, players, start_frame, end_frame, team_aware)
    review_frames = write_review_video(players, VIDEO, review_path, start_frame, end_frame)

    print(f"[{prefix}]selected_window={start_frame + 1}-{end_frame + 1} frames={review_frames}", flush=True)
    print(
        f"[{prefix}]players_frames={len(players)} gt_rows={gt_rows} removed_boxes={dedupe_stats['removed_boxes']} team_aware={team_aware} density_penalty={top_candidates[0].get('density_penalty','-') if top_candidates else '-'}",
        flush=True,
    )
    print(f"[{prefix}]wrote {gt_path}", flush=True)
    print(f"[{prefix}]wrote {tracks_window_path}", flush=True)
    print(f"[{prefix}]wrote {review_path} frames={review_frames}", flush=True)


def main() -> int:
    if SELFTEST:
        _self_check()
        print("self-check passed", flush=True)
        return 0
    if not TRACKS.exists():
        print(f"tracks not found: {TRACKS}", file=sys.stderr, flush=True)
        return 1
    if not VIDEO.exists():
        print(f"video not found: {VIDEO}", file=sys.stderr, flush=True)
        return 1
    if MAX_FRAMES <= 0:
        print(f"bad ANNOT_MAX_FRAMES: {MAX_FRAMES}", file=sys.stderr, flush=True)
        return 1

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    players_all = load_players(TRACKS)
    team_aware = has_team_info(players_all)
    explicit_start = int(START_FRAME_ENV) if START_FRAME_ENV else None

    if MULTI > 1 and explicit_start is None:
        windows = select_multi_windows(players_all, MAX_FRAMES, MULTI, MULTI_GAP)
        print(f"multi mode: selected {len(windows)} windows", flush=True)
        for i, (s, e) in enumerate(windows):
            _process_window(players_all, team_aware, s, e, [], None, f"clip{i + 1}_")
        return 0

    start_frame, end_frame, top_candidates = select_window(players_all, MAX_FRAMES, explicit_start)
    _process_window(players_all, team_aware, start_frame, end_frame, top_candidates, explicit_start, "")
    return 0


if __name__ == "__main__":
    sys.exit(main())
