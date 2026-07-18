"""Phase D.2 — 离线全局关联（motion-only baseline）。

把时间不重叠的 tracklet 关联成 global_id。默认仍只连跨 shot；可保守启用同-shot 碎片关联。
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
  ASSOC_COURT_VEL_MAX 球场速度上限 cm/s，default 1200
  ASSOC_GAP_MAX   最大时间间隔帧（>此值不连），default 150
  ASSOC_CONF_LO   合并置信下限（>=直接 accept），default 0.5
  ASSOC_MARGIN    uncertain 的最优/次优分差下限，default 0.2
  ASSOC_SAME_SHOT 允许同 shot 非重叠 tracklet 关联，default 0
  ASSOC_WITHIN_SHOT_ONLY 禁止跨 shot 关联（镜头切换硬重置），default 0
  ASSOC_TEAM_MIN_LEN team 硬约束最短 tracklet, default 5
  ASSOC_TEAM_CONF_MIN team 硬约束最低置信度, default 0.8
  ASSOC_EXTRAP_MAX_GAP 最大速度外推帧数，长断档改用端点距离, default 25
  ASSOC_FRAME_RATE source video fps, default 25 for legacy runs
  ASSOC_GAP_MAX_SECONDS optional time-normalized replacement for ASSOC_GAP_MAX
  ASSOC_EXTRAP_MAX_SECONDS optional time-normalized replacement for ASSOC_EXTRAP_MAX_GAP
  ASSOC_USE_COURT_KALMAN 评测专用球场 Kalman 预测与门控, default 0
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

IN = Path(os.environ.get("ASSOC_IN", "/tmp/cba_c/tracklet_summary.jsonl"))
TRACKLETS = Path(os.environ.get("ASSOC_TRACKLETS", "/tmp/cba_c/tracklets.jsonl"))
OUT_DIR = Path(os.environ.get("ASSOC_OUT_DIR", "/tmp/cba_c/assoc"))
FRAME_RATE = float(os.environ.get("ASSOC_FRAME_RATE", "25"))


def frames_for_seconds(seconds: float, frame_rate: float) -> int:
    if seconds <= 0 or frame_rate <= 0:
        raise ValueError("seconds and frame_rate must be positive")
    return max(1, round(seconds * frame_rate))


VEL_MAX = float(os.environ.get("ASSOC_VEL_MAX", "600"))
COURT_VEL_MAX = float(os.environ.get("ASSOC_COURT_VEL_MAX", "1200"))
GAP_MAX = (
    frames_for_seconds(float(os.environ["ASSOC_GAP_MAX_SECONDS"]), FRAME_RATE)
    if "ASSOC_GAP_MAX_SECONDS" in os.environ
    else int(os.environ.get("ASSOC_GAP_MAX", "150"))
)
CONF_LO = float(os.environ.get("ASSOC_CONF_LO", "0.5"))
MARGIN = float(os.environ.get("ASSOC_MARGIN", "0.2"))
USE_COURT = os.environ.get("ASSOC_USE_COURT", "0") in ("1", "true", "True")
ALLOW_SAME_SHOT = os.environ.get("ASSOC_SAME_SHOT", "0") in ("1", "true", "True")
WITHIN_SHOT_ONLY = os.environ.get("ASSOC_WITHIN_SHOT_ONLY", "0") in ("1", "true", "True")
USE_TEAM = os.environ.get("ASSOC_USE_TEAM", "1") in ("1", "true", "True")  # team 默认开（硬约束）
TEAM_MIN_LEN = int(os.environ.get("ASSOC_TEAM_MIN_LEN", "5"))
TEAM_CONF_MIN = float(os.environ.get("ASSOC_TEAM_CONF_MIN", "0.8"))
EXTRAP_MAX_GAP = (
    frames_for_seconds(float(os.environ["ASSOC_EXTRAP_MAX_SECONDS"]), FRAME_RATE)
    if "ASSOC_EXTRAP_MAX_SECONDS" in os.environ
    else int(os.environ.get("ASSOC_EXTRAP_MAX_GAP", "25"))
)
W_COURT = float(os.environ.get("ASSOC_W_COURT", "1.0"))
USE_APPEARANCE = os.environ.get("ASSOC_USE_APP", "0") in ("1", "true", "True")
W_APP = float(os.environ.get("ASSOC_W_APP", "0.6"))
USE_COURT_KALMAN = os.environ.get("ASSOC_USE_COURT_KALMAN", "0") in ("1", "true", "True")


def load_summaries(path: Path) -> list[dict]:
    out = [json.loads(l) for l in path.read_text().splitlines() if l.strip()]
    out.sort(key=lambda s: (s["start_frame"], s["shot_id"]))
    return out


def edge_components(a: dict, b: dict) -> dict:
    """Return auditable cost components for one directed temporal edge.

    默认只连跨 shot；启用 ASSOC_SAME_SHOT 后允许同 shot 时间不重叠碎片。
    """
    reasons = []
    # 生产验证按镜头隔离身份，镜头切换必须硬重置。
    if WITHIN_SHOT_ONLY and a["shot_id"] != b["shot_id"]:
        return {
            "allowed": False,
            "hard_rejection": "cross_shot_reset",
            "reasons": ["cross_shot_reset"],
        }
    # 同 shot 不连
    if not ALLOW_SAME_SHOT and a["shot_id"] == b["shot_id"]:
        return {"allowed": False, "hard_rejection": "same_shot", "reasons": ["same_shot"]}
    # 时间顺序：a 必须在 b 前
    gap = b["start_frame"] - a["end_frame"]
    if gap < 1:
        return {"allowed": False, "hard_rejection": "time_order", "reasons": ["time_order"]}
    if gap > GAP_MAX:
        return {"allowed": False, "hard_rejection": "gap_too_large", "reasons": ["gap_too_large"]}
    # team 硬约束：跨队禁止合并（V1 ablation 默认开）
    team_reliable = all(
        item.get("team_id")
        and item.get("length", TEAM_MIN_LEN) >= TEAM_MIN_LEN
        and item.get("team_confidence", 1.0) >= TEAM_CONF_MIN
        for item in (a, b)
    )
    if USE_TEAM and team_reliable and a["team_id"] != b["team_id"]:
        return {"allowed": False, "hard_rejection": "cross_team", "reasons": ["cross_team"]}
    dt = gap / FRAME_RATE
    has_court = USE_COURT and all(
        value is not None
        for value in (a.get("court_x_last"), a.get("court_y_last"), b.get("court_x_first"), b.get("court_y_first"))
    )
    if has_court:
        dx = b["court_x_first"] - a["court_x_last"]
        dy = b["court_y_first"] - a["court_y_last"]
        vel = (dx * dx + dy * dy) ** 0.5 / dt
        if vel > COURT_VEL_MAX:
            return {"allowed": False, "hard_rejection": "court_velocity_exceed", "reasons": ["court_velocity_exceed"]}
        use_extrapolation = gap <= EXTRAP_MAX_GAP
        has_kalman_state = a.get("court_kf_state") is not None and a.get("court_kf_covariance") is not None
        if USE_COURT_KALMAN and use_extrapolation and has_kalman_state:
            from court_kalman import CHI2_GATE_2D_99, innovation_statistics

            stats = innovation_statistics(
                a["court_kf_state"],
                a["court_kf_covariance"],
                b["court_x_first"],
                b["court_y_first"],
                dt,
            )
            mahalanobis_sq = float(stats["mahalanobis_sq"])
            if mahalanobis_sq > CHI2_GATE_2D_99:
                return {
                    "allowed": False,
                    "hard_rejection": "court_kalman_gate",
                    "reasons": [f"court_kalman_d2={mahalanobis_sq:.2f}>{CHI2_GATE_2D_99:.2f}"],
                    "gap_frames": gap,
                    "evidence_mode": "court_kalman",
                    "mahalanobis_sq": mahalanobis_sq,
                    "mahalanobis_gate": CHI2_GATE_2D_99,
                }
            evidence_cost = W_COURT * min(1.0, mahalanobis_sq / CHI2_GATE_2D_99)
            pred_x, pred_y = stats["predicted_xy"]
            err = ((b["court_x_first"] - pred_x) ** 2 + (b["court_y_first"] - pred_y) ** 2) ** 0.5
            reasons.append(
                f"court_kalman_err={err:.0f}cm d2={mahalanobis_sq:.2f}/{CHI2_GATE_2D_99:.2f} gap={gap}f"
            )
            evidence_mode = "court_kalman"
        else:
            pred_x = a["court_x_last"] + ((a.get("court_vx") or 0.0) * dt if use_extrapolation else 0.0)
            pred_y = a["court_y_last"] + ((a.get("court_vy") or 0.0) * dt if use_extrapolation else 0.0)
            err = ((b["court_x_first"] - pred_x) ** 2 + (b["court_y_first"] - pred_y) ** 2) ** 0.5
            scale = 400.0 if use_extrapolation else 600.0
            evidence_cost = W_COURT * min(1.0, err / scale)
            mode = "extrap" if use_extrapolation else "endpoint"
            reasons.append(f"court_{mode}_err={err:.0f}cm vel={vel:.0f}cm/s gap={gap}f")
            evidence_mode = f"court_{mode}"
    else:
        dx = b["cx_first"] - a["cx_last"]
        dy = b["cy_first"] - a["cy_last"]
        vel = (dx * dx + dy * dy) ** 0.5 / dt
        if vel > VEL_MAX:
            return {"allowed": False, "hard_rejection": "velocity_exceed", "reasons": ["velocity_exceed"]}
        pred_x = a["cx_last"] + a["vx_px"] * dt
        pred_y = a["cy_last"] + a["vy_px"] * dt
        err = ((b["cx_first"] - pred_x) ** 2 + (b["cy_first"] - pred_y) ** 2) ** 0.5
        evidence_cost = min(1.0, err / 200.0)
        reasons.append(f"pixel_err={err:.0f}px vel={vel:.0f}px/s gap={gap}f")
        evidence_mode = "pixel_extrap"
    # 时间间隔惩罚（越远越不确定）
    temporal_gap_cost = min(0.3, gap / GAP_MAX * 0.3)
    appearance_cosine = None
    appearance_cost = None
    # appearance ablation：embedding 余弦距离
    if USE_APPEARANCE and a.get("appearance_emb") and b.get("appearance_emb"):
        import numpy as _np
        ea = _np.array(a["appearance_emb"]); eb = _np.array(b["appearance_emb"])
        appearance_cosine = float(ea @ eb / ((_np.linalg.norm(ea) + 1e-9) * (_np.linalg.norm(eb) + 1e-9)))
        appearance_cost = W_APP * ((1 - appearance_cosine) / 2)  # weighted; 0=同, W_APP=异
        reasons.append(f"app_cos={appearance_cosine:.2f}")
    total_cost = evidence_cost + temporal_gap_cost + (appearance_cost or 0.0)
    return {
        "allowed": True,
        "hard_rejection": None,
        "reasons": reasons,
        "gap_frames": gap,
        "evidence_mode": evidence_mode,
        "evidence_cost": evidence_cost,
        "temporal_gap_cost": temporal_gap_cost,
        "appearance_enabled": USE_APPEARANCE,
        "appearance_available": appearance_cosine is not None,
        "appearance_cosine": appearance_cosine,
        "appearance_cost": appearance_cost,
        "total_cost": total_cost,
    }


def edge_cost(a: dict, b: dict) -> tuple[float | None, list[str]]:
    """a -> b candidate cost and reasons; None means a hard rejection."""
    components = edge_components(a, b)
    return components.get("total_cost"), components["reasons"]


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


def build_edge_records(summaries: list[dict]) -> list[dict]:
    """Build accepted and hard-rejected candidate records for audit output."""
    records = []
    for i in range(len(summaries)):
        for j in range(i + 1, len(summaries)):
            components = edge_components(summaries[i], summaries[j])
            records.append(
                {
                    "left_index": i,
                    "right_index": j,
                    "left_tracklet_key": summaries[i]["tracklet_key"],
                    "right_tracklet_key": summaries[j]["tracklet_key"],
                    **components,
                }
            )
    return records


def finalize_edge_records(
    summaries: list[dict], records: list[dict], global_ids: dict[int, int], qa: list[dict]
) -> list[dict]:
    """Add reciprocal-best, margin and final association decisions."""
    allowed = [record for record in records if record["allowed"]]
    candidates: dict[int, list[tuple[float, int]]] = {index: [] for index in range(len(summaries))}
    for record in allowed:
        i, j = record["left_index"], record["right_index"]
        candidates[i].append((record["total_cost"], j))
        candidates[j].append((record["total_cost"], i))
    for values in candidates.values():
        values.sort()
    qa_by_key = {row["tracklet_key"]: row for row in qa}
    output = []
    for record in records:
        updated = dict(record)
        if not record["allowed"]:
            updated.update({"decision": "rejected", "reciprocal_best": False})
            output.append(updated)
            continue
        i, j = record["left_index"], record["right_index"]
        left_values, right_values = candidates[i], candidates[j]
        left_best = left_values[0][0] if left_values else None
        right_best = right_values[0][0] if right_values else None
        left_second = left_values[1][0] if len(left_values) > 1 else None
        right_second = right_values[1][0] if len(right_values) > 1 else None
        reciprocal = bool(left_values and right_values and left_values[0][1] == j and right_values[0][1] == i)
        left_margin = left_second - left_best if left_second is not None else None
        right_margin = right_second - right_best if right_second is not None else None
        merged = global_ids[i] == global_ids[j]
        endpoint_statuses = [
            qa_by_key.get(summaries[index]["tracklet_key"], {}).get("status", "accepted")
            for index in (i, j)
        ]
        if merged:
            decision = "accepted"
        elif reciprocal and any(status in ("uncertain", "manual") for status in endpoint_statuses):
            decision = "uncertain"
        else:
            decision = "different"
        updated.update(
            {
                "left_best_cost": left_best,
                "left_second_cost": left_second,
                "left_margin": left_margin,
                "right_best_cost": right_best,
                "right_second_cost": right_second,
                "right_margin": right_margin,
                "reciprocal_best": reciprocal,
                "confidence_pass": record["total_cost"] <= CONF_LO,
                "margin_pass": all(margin is None or margin >= MARGIN for margin in (left_margin, right_margin)),
                "same_global_id": merged,
                "decision": decision,
            }
        )
        output.append(updated)
    return output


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

    def margin_ok(index: int) -> bool:
        return second[index] is None or second[index][0] - best[index][0] >= MARGIN

    def short_gap_continuity(i: int, j: int, cost: float) -> bool:
        left, right = summaries[i], summaries[j]
        gap = right["start_frame"] - left["end_frame"]
        shot_id = left.get("shot_id")
        # ponytail: only 3-frame same-shot gaps bypass margin; widen after identity-GT validation.
        return shot_id is not None and shot_id == right.get("shot_id") and gap <= 3 and cost <= 0.2

    def confident_pair(i: int, j: int, cost: float) -> bool:
        return (
            cost <= CONF_LO
            and best[i] == (cost, j)
            and best[j] == (cost, i)
            and ((margin_ok(i) and margin_ok(j)) or short_gap_continuity(i, j, cost))
        )

    # 只合并互为最佳且双方分差足够的高置信边。
    for i, j, cost, _ in sorted(edges, key=lambda e: e[2]):
        if not confident_pair(i, j, cost):
            continue
        ri, rj = find(i), find(j)
        if ri != rj:
            left = [k for k in range(n) if find(k) == ri]
            right = [k for k in range(n) if find(k) == rj]
            if any(
                summaries[a]["start_frame"] <= summaries[b]["end_frame"]
                and summaries[b]["start_frame"] <= summaries[a]["end_frame"]
                for a in left for b in right
            ):
                continue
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
        elif s is not None and (s[0] - b[0]) < MARGIN and not (
            best[b[1]] == (b[0], i) and short_gap_continuity(i, b[1], b[0])
        ):
            status = "uncertain"
            reasons.append(f"ambiguous_best={b[0]:.2f}_second={s[0]:.2f}")
        elif best[b[1]] is None or best[b[1]][1] != i:
            status = "uncertain"
            reasons.append(f"non_reciprocal_best={b[0]:.2f}")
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
    edge_records = build_edge_records(summaries)
    edges = [
        (record["left_index"], record["right_index"], record["total_cost"], record["reasons"])
        for record in edge_records
        if record["allowed"]
    ]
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

    with (OUT_DIR / "edge_evidence.jsonl").open("w") as f:
        for record in finalize_edge_records(summaries, edge_records, gid_map, qa):
            f.write(json.dumps(record, ensure_ascii=False, sort_keys=True) + "\n")

    if TRACKLETS.exists():
        gid_by_key = {s["tracklet_key"]: gid_map[i] for i, s in enumerate(summaries)}
        with TRACKLETS.open() as src, (OUT_DIR / "tracks_associated.jsonl").open("w") as dst:
            for line in src:
                if not line.strip():
                    continue
                row = json.loads(line)
                key = f"{row['shot_id']}:{row['tracklet_id']}"
                gid = gid_by_key.get(key)
                if gid is not None:
                    row["source_obj_id"] = row.get("obj_id")
                    row["global_id"] = gid
                    row["obj_id"] = gid
                dst.write(json.dumps(row, ensure_ascii=False) + "\n")

    n_globals = len(set(gid_map.values()))
    from collections import Counter
    by_status = Counter()
    for s, i in zip(summaries, range(len(summaries))):
        qm = next((q for q in qa if q["tracklet_key"] == s["tracklet_key"]), None)
        by_status[qm["status"] if qm else "accepted"] += 1
    print(f"tracklets={len(summaries)} edges={len(edges)} global_ids={n_globals}", flush=True)
    print(f"status={dict(by_status)} qa={len(qa)}", flush=True)
    print(f"-> {OUT_DIR}/tracks_global.jsonl + qa_queue.jsonl + tracks_associated.jsonl + edge_evidence.jsonl", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
