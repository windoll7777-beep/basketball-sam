"""Phase D.1 — tracklet summary（motion-only）。

每个 tracklet 预计算 summary：
  tracklet_key, shot_id, tracklet_id, start_frame, end_frame, length,
  bbox_first/last, centroid_first/last (cx,cy),
  court_velocity (court 投影后留 null),
  team_id/team_confidence (留 null),
  mean_score, occlusion_count, is_boundary.

court_x/court_y/team 留 null（motion-only baseline，ablation 逐步加）。若有球场
坐标，同时写入评测专用 Kalman 末状态与协方差；原有端点速度字段保持不变。

Env:
  TS_IN   tracklets.jsonl (或 tracklets_court.jsonl，含 court_x/court_y)
  TS_OUT  tracklet_summary.jsonl (default /tmp/cba_c/tracklet_summary.jsonl)
  TS_OCT_GAP  遮挡判定 gap（tracklet 内相邻帧间隔 > 此值算一次遮挡）, default 3
  TS_FRAME_RATE source video fps, default 25 for legacy runs
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

from court_kalman import filter_measurements

IN = Path(os.environ.get("TS_IN", "/tmp/cba_c/tracklets.jsonl"))
OUT = Path(os.environ.get("TS_OUT", "/tmp/cba_c/tracklet_summary.jsonl"))
OCC_GAP = int(os.environ.get("TS_OCT_GAP", "3"))
FRAME_RATE = float(os.environ.get("TS_FRAME_RATE", "25"))


def summarize(rows: list[dict], frame_rate: float = FRAME_RATE) -> dict:
    if frame_rate <= 0:
        raise ValueError("frame_rate must be positive")
    rows.sort(key=lambda r: r["frame_idx"])
    frames = [r["frame_idx"] for r in rows]
    start, end = frames[0], frames[-1]
    # 遮挡：内部帧间隔 > OCC_GAP
    occ = sum(1 for i in range(1, len(frames)) if frames[i] - frames[i - 1] > OCC_GAP)
    first, last = rows[0], rows[-1]
    cx1, cy1 = (first["x1"] + first["x2"]) / 2, (first["y1"] + first["y2"]) / 2
    cx2, cy2 = (last["x1"] + last["x2"]) / 2, (last["y1"] + last["y2"]) / 2
    dt = (end - start) / frame_rate
    # court 坐标（若输入含 court_x/court_y）
    c1 = first.get("court_x"), first.get("court_y")
    c2 = last.get("court_x"), last.get("court_y")
    court_vx = court_vy = court_vel = None
    court_kf_state = court_kf_covariance = None
    if c1[0] is not None and c2[0] is not None and dt > 0:
        court_vx = round((c2[0] - c1[0]) / dt, 1)
        court_vy = round((c2[1] - c1[1]) / dt, 1)
        court_vel = round((court_vx ** 2 + court_vy ** 2) ** 0.5, 1)
    court_measurements = [
        (row["frame_idx"], row["court_x"], row["court_y"])
        for row in rows
        if row.get("court_x") is not None and row.get("court_y") is not None
    ]
    if court_measurements:
        court_kf_state, court_kf_covariance = filter_measurements(court_measurements, fps=frame_rate)
    # team 逐帧投票多数
    from collections import Counter
    teams = [r.get("team") for r in rows if r.get("team") in ("A", "B")]
    team_vote = Counter(teams)
    team_id, team_n = (team_vote.most_common(1)[0] if team_vote else (None, 0))
    team_conf = round(team_n / len(teams), 2) if teams else 0.0
    # appearance embedding 聚合（面积×score 加权均值，偏好清晰大框）
    emb_agg = None
    embs = [(r.get("embedding"), (r["x2"] - r["x1"]) * (r["y2"] - r["y1"]) * r["score"]) for r in rows if r.get("embedding")]
    if embs:
        weights = [w for _, w in embs]
        emb_mat = __import__("numpy").array([e for e, _ in embs])
        w_total = sum(weights)
        if w_total > 0:
            emb_agg = (emb_mat * (__import__("numpy").array(weights)[:, None])).sum(0) / w_total
            emb_agg = [round(float(x), 4) for x in emb_agg]
    return {
        "tracklet_key": f"{first['shot_id']}:{first['tracklet_id']}",
        "shot_id": first["shot_id"],
        "tracklet_id": first["tracklet_id"],
        "frame_rate": frame_rate,
        "start_frame": start,
        "end_frame": end,
        "length": len(rows),
        "cx_first": round(cx1, 1),
        "cy_first": round(cy1, 1),
        "cx_last": round(cx2, 1),
        "cy_last": round(cy2, 1),
        # pixel velocity (px/s)，dt=0 时单帧
        "vx_px": round((cx2 - cx1) / dt, 1) if dt > 0 else 0.0,
        "vy_px": round((cy2 - cy1) / dt, 1) if dt > 0 else 0.0,
        "court_x_first": c1[0],
        "court_y_first": c1[1],
        "court_x_last": c2[0],
        "court_y_last": c2[1],
        "court_vx": court_vx,
        "court_vy": court_vy,
        "court_velocity": court_vel,  # cm/s
        "court_kf_state": court_kf_state,
        "court_kf_covariance": court_kf_covariance,
        "team_id": team_id,  # 逐帧投票多数（A/B）
        "team_confidence": team_conf,
        "appearance_emb": emb_agg,  # 面积×score 加权均值（512d），None=无 embedding
        "mean_score": round(sum(r["score"] for r in rows) / len(rows), 3),
        "occlusion_count": occ,
        "is_boundary": False,
    }


def main() -> int:
    if not IN.exists():
        raise FileNotFoundError(f"missing: {IN}")

    # 按 (shot_id, tracklet_id) 分组
    groups: dict[tuple[int, int], list[dict]] = {}
    for line in IN.read_text().splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        key = (r["shot_id"], r["tracklet_id"])
        groups.setdefault(key, []).append(r)

    OUT.parent.mkdir(parents=True, exist_ok=True)
    summaries = [summarize(rows, frame_rate=FRAME_RATE) for rows in groups.values()]
    summaries.sort(key=lambda s: (s["shot_id"], s["start_frame"]))

    with OUT.open("w") as f:
        for s in summaries:
            f.write(json.dumps(s, ensure_ascii=False) + "\n")

    # 简短统计
    from collections import Counter
    by_shot = Counter(s["shot_id"] for s in summaries)
    lens = [s["length"] for s in summaries]
    print(f"tracklets={len(summaries)} by_shot={dict(by_shot)}", flush=True)
    print(f"length min/med/max={min(lens)}/{sorted(lens)[len(lens)//2]}/{max(lens)}", flush=True)
    short = sum(1 for l in lens if l < 5)
    print(f"short(<5f)={short} ({short*100//len(lens)}%) -> {OUT}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
