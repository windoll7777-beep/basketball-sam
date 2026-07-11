"""Phase D.2 — 离线全局关联（motion-only baseline）。

跨 shot tracklet 关联成 global_id。同 shot 内 tracker 已关联，不连。
hard constraints 剪枝 → motion cost → 最小生成/贪心链式合并。

输出：
  tracks_global.jsonl  每 tracklet 标 global_id + association_confidence/status/reasons
  qa_queue.jsonl       uncertain tracklet（低分差/无候选）

status: accepted（高置信合并/独立）/ uncertain（次优接近）/ manual（单帧短命，进 QA）

Env:
  ASSOC_IN        tracklet_summary.jsonl
  ASSOC_TRACKLETS tracklets.jsonl（回填 global_id 写完整记录）
  ASSOC_OUT_DIR   输出目录, default /tmp/cba_c/assoc
  ASSOC_VEL_MAX   速度上限 px/s（超过判跨队/异常，禁止连），default 600
  ASSOC_GAP_MAX   最大时间间隔帧（>此值不连），default 150
  ASSOC_CONF_LO   合并置信下限（>=直接 accept），default 0.5
  ASSOC_MARGIN    uncertain 的最优/次优分差下限，default 0.2
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

IN = Path(os.environ.get("ASSOC_IN", "/tmp/cba_c/tracklet_summary.jsonl"))
TRACKLETS = Path(os.environ.get("ASSOC_TRACKLETS", "/tmp/cba_c/tracklets.jsonl"))
OUT_DIR = Path(os.environ.get("ASSOC_OUT_DIR", "/tmp/cba_c/assoc"))
VEL_MAX = float(os.environ.get("ASSOC_VEL_MAX", "600"))
GAP_MAX = int(os.environ.get("ASSOC_GAP_MAX", "150"))
CONF_LO = float(os.environ.get("ASSOC_CONF_LO", "0.5"))
MARGIN = float(os.environ.get("ASSOC_MARGIN", "0.2"))
USE_COURT = os.environ.get("ASSOC_USE_COURT", "0") in ("1", "true", "True")
USE_TEAM = os.environ.get("ASSOC_USE_TEAM", "1") in ("1", "true", "True")  # team 默认开（硬约束）
W_COURT = float(os.environ.get("ASSOC_W_COURT", "0.5"))
USE_APPEARANCE = os.environ.get("ASSOC_USE_APP", "0") in ("1", "true", "True")
W_APP = float(os.environ.get("ASSOC_W_APP", "0.6"))


def load_summaries(path: Path) -> list[dict]:
    out = [json.loads(l) for l in path.read_text().splitlines() if l.strip()]
    out.sort(key=lambda s: (s["start_frame"], s["shot_id"]))
    return out


def edge_cost(a: dict, b: dict) -> tuple[float | None, list[str]]:
    """a -> b 候选边的 cost + reasons。None=hard constraint 拒绝。

    只连跨 shot（同 shot 内 tracker 已关联）。
    """
    reasons = []
    # 同 shot 不连
    if a["shot_id"] == b["shot_id"]:
        return None, ["same_shot"]
    # 时间顺序：a 必须在 b 前
    gap = b["start_frame"] - a["end_frame"]
    if gap < 1:
        return None, ["time_order"]
    if gap > GAP_MAX:
        return None, ["gap_too_large"]
    # team 硬约束：跨队禁止合并（V1 ablation 默认开）
    if USE_TEAM and a.get("team_id") and b.get("team_id") and a["team_id"] != b["team_id"]:
        return None, ["cross_team"]
    # 速度约束：a 末 -> b 首 的位移 / dt 不能超 VEL_MAX
    dt = gap / 25.0
    dx = b["cx_first"] - a["cx_last"]
    dy = b["cy_first"] - a["cy_last"]
    dist = (dx * dx + dy * dy) ** 0.5
    vel = dist / dt if dt > 0 else VEL_MAX + 1
    if vel > VEL_MAX:
        return None, ["velocity_exceed"]
    # motion cost: 外推误差。用 a 末速度预测 b 首位置，算误差。
    pred_cx = a["cx_last"] + a["vx_px"] * dt
    pred_cy = a["cy_last"] + a["vy_px"] * dt
    err = ((b["cx_first"] - pred_cx) ** 2 + (b["cy_first"] - pred_cy) ** 2) ** 0.5
    # 归一化到 0-1（err 越小 cost 越低）；100px 外推误差 → cost≈0.5
    cost = min(1.0, err / 200.0)
    # 时间间隔惩罚（越远越不确定）
    cost += min(0.3, gap / GAP_MAX * 0.3)
    reasons.append(f"extrap_err={err:.0f}px vel={vel:.0f}px/s gap={gap}f")
    # court ablation：court 坐标外推误差（cm），摄像机位无关，更强信号
    if USE_COURT and a.get("court_x_last") is not None and b.get("court_x_first") is not None:
        pred_cx_c = a["court_x_last"] + (a.get("court_velocity") or 0) * dt
        pred_cy_c = a["court_y_last"]
        cerr = ((b["court_x_first"] - pred_cx_c) ** 2 + (b["court_y_first"] - pred_cy_c) ** 2) ** 0.5
        # 200cm 外推误差 → court cost 0.5
        cost += W_COURT * min(1.0, cerr / 400.0)
        reasons.append(f"court_err={cerr:.0f}cm")
    # appearance ablation：embedding 余弦距离
    if USE_APPEARANCE and a.get("appearance_emb") and b.get("appearance_emb"):
        import numpy as _np
        ea = _np.array(a["appearance_emb"]); eb = _np.array(b["appearance_emb"])
        cos = float(ea @ eb / ((_np.linalg.norm(ea) + 1e-9) * (_np.linalg.norm(eb) + 1e-9)))
        app_cost = (1 - cos) / 2  # 0=同, 1=异
        cost += W_APP * app_cost
        reasons.append(f"app_cos={cos:.2f}")
    return cost, reasons


def build_edges(summaries: list[dict]) -> list[tuple[int, int, float, list[str]]]:
    """所有合法跨 shot 边 (i, j, cost, reasons)。i<j by start_frame."""
    edges = []
    n = len(summaries)
    for i in range(n):
        for j in range(i + 1, n):
            cost, reasons = edge_cost(summaries[i], summaries[j])
            if cost is not None:
                edges.append((i, j, cost, reasons))
    return edges


def assign_global_ids(summaries: list[dict], edges: list) -> tuple[dict, list[dict]]:
    """贪心合并：按 cost 升序连边，union-find。每节点记录 best/second best cost。

    返回 global_id map + qa list。
    """
    n = len(summaries)
    parent = list(range(n))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    # 每节点最优/次优合并 cost（用于 uncertain 判定）
    best = {i: None for i in range(n)}      # (cost, partner)
    second = {i: None for i in range(n)}
    for i, j, cost, _ in edges:
        for a, b in ((i, j), (j, i)):
            if best[a] is None or cost < best[a][0]:
                second[a] = best[a]
                best[a] = (cost, b)
            elif second[a] is None or cost < second[a][0]:
                second[a] = (cost, b)

    # 贪心合并（按 cost 升序）
    for i, j, cost, _ in sorted(edges, key=lambda e: e[2]):
        if cost > CONF_LO * 1.5:  # 太差的不合并
            continue
        ri, rj = find(i), find(j)
        if ri != rj:
            parent[ri] = rj

    # global_id 分配：按 root 分组，组内最小 start_frame 排序
    groups: dict[int, list[int]] = {}
    for i in range(n):
        groups.setdefault(find(i), []).append(i)
    roots_sorted = sorted(groups.keys(), key=lambda r: min(summaries[i]["start_frame"] for i in groups[r]))
    global_id_map: dict[int, int] = {}
    for gid, root in enumerate(roots_sorted, start=1):
        for i in groups[root]:
            global_id_map[i] = gid

    # uncertain：best 和 second 都有且差 < MARGIN，或 best cost > CONF_LO
    qa = []
    for i in range(n):
        b = best[i]
        s = second[i]
        status = "accepted"
        reasons = []
        conf = 1.0 - (b[0] if b else 1.0)
        if b is None:
            # 无跨 shot 候选：短命 tracklet 进 QA
            if summaries[i]["length"] < 5:
                status = "manual"
                reasons.append("short_no_candidate")
            else:
                status = "accepted"  # 独立 global id
                reasons.append("no_cross_shot_candidate")
        elif b[0] > CONF_LO:
            status = "uncertain"
            reasons.append(f"low_conf_best={b[0]:.2f}")
        elif s is not None and (s[0] - b[0]) < MARGIN:
            status = "uncertain"
            reasons.append(f"ambiguous_best={b[0]:.2f}_second={s[0]:.2f}")
        if status != "accepted":
            qa.append({
                "tracklet_key": summaries[i]["tracklet_key"],
                "global_id": global_id_map[i],
                "status": status,
                "best_cost": round(b[0], 3) if b else None,
                "second_cost": round(s[0], 3) if s else None,
                "reasons": reasons,
            })
    return global_id_map, qa


def main() -> int:
    if not IN.exists():
        raise FileNotFoundError(f"missing: {IN}")
    summaries = load_summaries(IN)
    edges = build_edges(summaries)
    gid_map, qa = assign_global_ids(summaries, edges)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    # tracks_global.jsonl：summary + global_id + association 字段
    with (OUT_DIR / "tracks_global.jsonl").open("w") as f:
        for i, s in enumerate(summaries):
            rec = dict(s)
            rec["global_id"] = gid_map[i]
            # confidence/status 取 qa 判定
            qa_match = next((q for q in qa if q["tracklet_key"] == s["tracklet_key"]), None)
            rec["association_status"] = qa_match["status"] if qa_match else "accepted"
            rec["association_confidence"] = round(1 - (qa_match["best_cost"] or 1), 3) if qa_match else round(1 - 0.0, 3)
            rec["association_reasons"] = qa_match["reasons"] if qa_match else ["merged_or_independent"]
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    with (OUT_DIR / "qa_queue.jsonl").open("w") as f:
        for q in qa:
            f.write(json.dumps(q, ensure_ascii=False) + "\n")

    n_globals = len(set(gid_map.values()))
    from collections import Counter
    by_status = Counter()
    for s, i in zip(summaries, range(len(summaries))):
        qm = next((q for q in qa if q["tracklet_key"] == s["tracklet_key"]), None)
        by_status[qm["status"] if qm else "accepted"] += 1
    print(f"tracklets={len(summaries)} edges={len(edges)} global_ids={n_globals}", flush=True)
    print(f"status={dict(by_status)} qa={len(qa)}", flush=True)
    print(f"-> {OUT_DIR}/tracks_global.jsonl + qa_queue.jsonl", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
