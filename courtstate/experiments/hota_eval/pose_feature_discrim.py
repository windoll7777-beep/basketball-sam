"""pose_feature_discrim —— pose 特征区分度评估。

量化 pose 特征（9 角度 + torso_color）能否区分不同球员，决定 ID 串号检测可行性。
不跑 CV 模型，纯分析 tracks_pose.jsonl。

- 角度：circular mean（sin/cos）+ circular std
- 颜色：z-score 标准化后欧氏距离
- 指标：同人帧间距离 vs 跨人聚合向量距离，P50/P90 比值

Env:
    PFD_INPUT  输入 tracks_pose.jsonl（多个用逗号分隔，合并评估）
    PFD_OUT    报告输出路径（json），默认 stdout
    PFD_MINFRAMES  id 最小帧数（<此值剔除，统计不稳），默认 8
    PFD_SELFTEST=1 self-check
"""
from __future__ import annotations

import json
import math
import os
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

INPUT = os.environ.get("PFD_INPUT", "")
TEAMJSON = os.environ.get("PFD_TEAMJSON", "")  # tracks_window.json，逗号分隔，提供 id->team 映射
OUT = Path(os.environ.get("PFD_OUT", "")) if os.environ.get("PFD_OUT") else None
MIN_FRAMES = int(os.environ.get("PFD_MINFRAMES", "8"))
SELFTEST = os.environ.get("PFD_SELFTEST", "0") in {"1", "true", "True"}

# COCO 角度字段（9 个）
ANGLE_KEYS = [
    "elbow_l", "elbow_r", "knee_l", "knee_r",
    "torso_orient",
    "torso_upperarm_l", "torso_upperarm_r",
    "torso_thigh_l", "torso_thigh_r",
]
COLOR_KEYS = ["c0", "c1", "c2", "c3", "c4", "c5"]  # torso_color 6 维


def load_rows(path: Path) -> list[dict]:
    rows = []
    for line in path.open():
        line = line.strip()
        if not line:
            continue
        rows.append(json.loads(line))
    return rows


def load_team_map(paths: list[Path]) -> dict[int, str]:
    """从 tracks_window.json 读 id->team。同人多帧投票定 team。"""
    votes: dict[int, dict[str, int]] = defaultdict(lambda: defaultdict(int))
    for p in paths:
        if not p.exists() or p.suffix != ".json":
            continue
        d = json.load(p.open())
        for fr in d.get("frames", []):
            for r in fr.get("rows", []):
                t = r.get("team", "")
                if t:
                    votes[int(r["obj_id"])][t] += 1
    out = {}
    for oid, v in votes.items():
        out[oid] = max(v.items(), key=lambda x: x[1])[0]
    return out


def circular_mean_deg(angles: list[float]) -> float:
    """角度 circular mean（度）。处理 0/360 跳变。"""
    if not angles:
        return float("nan")
    r = math.radians
    s = sum(math.sin(r(a)) for a in angles)
    c = sum(math.cos(r(a)) for a in angles)
    m = math.degrees(math.atan2(s, c))
    return (m + 360.0) % 360.0


def circular_std_deg(angles: list[float]) -> float:
    """角度 circular std（度，0=完全一致，180=均匀分布）。"""
    if len(angles) < 2:
        return 0.0
    r = math.radians
    s = sum(math.sin(r(a)) for a in angles) / len(angles)
    c = sum(math.cos(r(a)) for a in angles) / len(angles)
    R = math.hypot(s, c)  # 0~1，1=完全集中
    return math.degrees(math.sqrt(max(0.0, 2.0 * (1.0 - R))))


def mean_ignore_none(vals: list[float | None]) -> float:
    v = [x for x in vals if x is not None and not (isinstance(x, float) and math.isnan(x))]
    return float(np.mean(v)) if v else float("nan")


def aggregate_id(rows: list[dict]) -> dict | None:
    """聚合一个 id 的所有帧 → 24 维向量（9 角度 mean+std + 6 color mean）。
    缺值多的维度记 nan，下游 mask 掉。"""
    angs = {k: [] for k in ANGLE_KEYS}
    cols = {k: [] for k in COLOR_KEYS}
    quality = []
    for r in rows:
        p = r["pose"]
        for k in ANGLE_KEYS:
            v = p.get(k)
            if v is not None:
                angs[k].append(float(v))
        tc = p.get("torso_color") or []
        for i, k in enumerate(COLOR_KEYS):
            if i < len(tc):
                cols[k].append(float(tc[i]))
        quality.append(p.get("pose_quality", 0.0))

    vec = []
    for k in ANGLE_KEYS:
        vec.append(circular_mean_deg(angs[k]))
        vec.append(circular_std_deg(angs[k]))
    for k in COLOR_KEYS:
        vec.append(mean_ignore_none(cols[k]))
    return {
        "vec": np.array(vec, dtype=np.float64),
        "n_frames": len(rows),
        "mean_quality": float(np.mean(quality)) if quality else 0.0,
        "angle_samples": {k: len(v) for k, v in angs.items()},
    }


def zscore_color(id_data: dict[int, dict]) -> None:
    """对 color 维度（idx 18~23）跨 id 做 z-score，原地改 vec。角度维度不改（circular 已处理）。"""
    color_mat = np.array([d["vec"][18:24] for d in id_data.values()])  # (n_id, 6)
    mean = np.nanmean(color_mat, axis=0)
    std = np.nanstd(color_mat, axis=0)
    std[std < 1e-6] = 1.0
    for d in id_data.values():
        d["vec"][18:24] = (d["vec"][18:24] - mean) / std


def angle_distance(a: np.ndarray, b: np.ndarray) -> float:
    """角度维度（idx 0~17）circular 距离。
    mean 维度：circular 差；std 维度：普通差。"""
    d2 = 0.0
    for i in range(9):
        m_a, m_b = a[2 * i], b[2 * i]  # mean
        s_a, s_b = a[2 * i + 1], b[2 * i + 1]  # std
        if math.isnan(m_a) or math.isnan(m_b):
            continue
        # circular 距离
        diff = abs(m_a - m_b) % 360.0
        cdiff = min(diff, 360.0 - diff)
        d2 += (cdiff / 180.0) ** 2  # 归一化到 0~1
        d2 += ((s_a - s_b) / 180.0) ** 2
    return math.sqrt(d2)


def color_distance(a: np.ndarray, b: np.ndarray) -> float:
    ca, cb = a[18:24], b[18:24]
    mask = ~(np.isnan(ca) | np.isnan(cb))
    if not mask.any():
        return 0.0
    return float(np.linalg.norm(ca[mask] - cb[mask]))


def total_distance(a: np.ndarray, b: np.ndarray) -> float:
    return angle_distance(a, b) + color_distance(a, b)


def frame_distance(r1: dict, r2: dict, id_mean_color: np.ndarray, global_color_std: np.ndarray) -> tuple[float, float, float]:
    """两单帧特征距离，返回 (total, angle, color)。角度 circular，颜色 z-score 后欧氏。"""
    a2 = 0.0
    for k in ANGLE_KEYS:
        v1, v2 = r1["pose"].get(k), r2["pose"].get(k)
        if v1 is None or v2 is None:
            continue
        diff = abs(v1 - v2) % 360.0
        cdiff = min(diff, 360.0 - diff)
        a2 += (cdiff / 180.0) ** 2
    c1 = np.array(r1["pose"].get("torso_color") or [0.0] * 6, dtype=np.float64)
    c2 = np.array(r2["pose"].get("torso_color") or [0.0] * 6, dtype=np.float64)
    c1 = (c1 - id_mean_color) / np.maximum(global_color_std, 1e-6)
    c2 = (c2 - id_mean_color) / np.maximum(global_color_std, 1e-6)
    mask = ~(np.isnan(c1) | np.isnan(c2))
    c2_sum = float(np.sum((c1[mask] - c2[mask]) ** 2)) if mask.any() else 0.0
    ang = math.sqrt(a2)
    col = math.sqrt(c2_sum)
    return math.sqrt(a2 + c2_sum), ang, col


def _self_check() -> None:
    # circular mean：0 和 360 应 mean=0
    assert abs(circular_mean_deg([0.0, 360.0]) - 0.0) < 1e-6
    # circular mean：10 和 350 应 mean=0
    assert abs(circular_mean_deg([10.0, 350.0]) - 0.0) < 1e-6
    # circular mean：90 和 270 应 mean=180
    assert abs(circular_mean_deg([90.0, 270.0]) - 180.0) < 1e-6
    # circular std：完全一致=0
    assert abs(circular_std_deg([45.0, 45.0, 45.0]) - 0.0) < 1e-6
    # circular std：相反方向应大（0/180 时 R=0，std=sqrt(2)rad≈81°）
    assert circular_std_deg([0.0, 180.0]) > 80.0
    print("self-check passed", flush=True)


def main() -> int:
    if SELFTEST:
        _self_check()
        return 0
    if not INPUT:
        print("set PFD_INPUT (tracks_pose.jsonl, 多个逗号分隔)", file=sys.stderr)
        return 2

    paths = [Path(p) for p in INPUT.split(",")]
    all_rows = []
    for p in paths:
        all_rows.extend(load_rows(p))
    print(f"loaded {len(all_rows)} rows from {len(paths)} files", flush=True)

    by_id: dict[int, list[dict]] = defaultdict(list)
    for r in all_rows:
        by_id[int(r["obj_id"])].append(r)

    # 剔除低帧 id
    id_data: dict[int, dict] = {}
    for oid, rows in by_id.items():
        if len(rows) < MIN_FRAMES:
            continue
        agg = aggregate_id(rows)
        if agg is not None:
            id_data[oid] = agg
    print(f"ids >= {MIN_FRAMES} frames: {len(id_data)} (剔除 {len(by_id)-len(id_data)})", flush=True)
    if len(id_data) < 2:
        print("太少 id，无法评估", file=sys.stderr)
        return 1

    # 全局 color std（用于帧间 z-score）
    all_colors = []
    for rows in by_id.values():
        for r in rows:
            tc = r["pose"].get("torso_color")
            if tc:
                all_colors.append(tc)
    global_color_std = np.std(np.array(all_colors), axis=0) if all_colors else np.ones(6)
    global_color_std[global_color_std < 1e-6] = 1.0

    zscore_color(id_data)
    ids = sorted(id_data.keys())

    # 跨人距离（聚合向量间）
    cross_d = {"total": [], "angle": [], "color": []}
    for i in range(len(ids)):
        for j in range(i + 1, len(ids)):
            a, b = id_data[ids[i]]["vec"], id_data[ids[j]]["vec"]
            cross_d["total"].append(total_distance(a, b))
            cross_d["angle"].append(angle_distance(a, b))
            cross_d["color"].append(color_distance(a, b))

    # 同人帧间距离（每 id 随机抽 50 对）
    intra_d = {"total": [], "angle": [], "color": []}
    for oid in ids:
        rows = by_id[oid]
        if len(rows) < 2:
            continue
        id_mean_color = np.nanmean(
            np.array([r["pose"].get("torso_color") or [np.nan] * 6 for r in rows], dtype=np.float64),
            axis=0,
        )
        rng = np.random.default_rng(42)
        idxs = rng.choice(len(rows), size=min(50, len(rows) * (len(rows) - 1) // 2), replace=True)
        pairs = set()
        for _ in range(200):
            i, j = rng.integers(0, len(rows)), rng.integers(0, len(rows))
            if i != j:
                pairs.add((int(i), int(j)))
            if len(pairs) >= 50:
                break
        for i, j in pairs:
            tot, ang, col = frame_distance(rows[i], rows[j], id_mean_color, global_color_std)
            intra_d["total"].append(tot)
            intra_d["angle"].append(ang)
            intra_d["color"].append(col)

    def pct(arr, p):
        return float(np.percentile(arr, p)) if arr else float("nan")

    # 队内/队间拆分（若提供 team 映射）——同队内（同色球衣）才是 pose 角度的真考验
    team_map = load_team_map([Path(p) for p in TEAMJSON.split(",")]) if TEAMJSON else {}
    within_d = {"total": [], "angle": [], "color": []}  # 同队不同人
    between_d = {"total": [], "angle": [], "color": []}  # 跨队
    if team_map:
        for i in range(len(ids)):
            for j in range(i + 1, len(ids)):
                ta = team_map.get(ids[i])
                tb = team_map.get(ids[j])
                if ta is None or tb is None:
                    continue
                a, b = id_data[ids[i]]["vec"], id_data[ids[j]]["vec"]
                tot, ang, col = total_distance(a, b), angle_distance(a, b), color_distance(a, b)
                tgt = within_d if ta == tb else between_d
                tgt["total"].append(tot)
                tgt["angle"].append(ang)
                tgt["color"].append(col)

    report = {
        "n_ids": len(ids),
        "n_rows": len(all_rows),
        "min_frames": MIN_FRAMES,
        "cross_pairs": len(cross_d["total"]),
        "intra_pairs": len(intra_d["total"]),
        "cross_total": {"p50": pct(cross_d["total"], 50), "p90": pct(cross_d["total"], 90),
                        "mean": float(np.mean(cross_d["total"]))},
        "intra_total": {"p50": pct(intra_d["total"], 50), "p90": pct(intra_d["total"], 90),
                        "mean": float(np.mean(intra_d["total"]))},
        "cross_angle": {"p50": pct(cross_d["angle"], 50), "p90": pct(cross_d["angle"], 90)},
        "intra_angle": {"p50": pct(intra_d["angle"], 50), "p90": pct(intra_d["angle"], 90)},
        "cross_color": {"p50": pct(cross_d["color"], 50), "p90": pct(cross_d["color"], 90)},
        "intra_color": {"p50": pct(intra_d["color"], 50), "p90": pct(intra_d["color"], 90)},
    }
    # 纯角度区分度（剥离颜色）
    report["discrim_angle_p50"] = (report["cross_angle"]["p50"] / report["intra_angle"]["p50"]
                                   if report["intra_angle"]["p50"] > 1e-9 else float("inf"))
    # 队内拆分
    if within_d["total"]:
        report["within"] = {
            "pairs": len(within_d["total"]),
            "total_p50": pct(within_d["total"], 50), "angle_p50": pct(within_d["angle"], 50),
            "color_p50": pct(within_d["color"], 50),
        }
        report["between"] = {
            "pairs": len(between_d["total"]),
            "total_p50": pct(between_d["total"], 50), "angle_p50": pct(between_d["angle"], 50),
            "color_p50": pct(between_d["color"], 50),
        }
        # 队内区分度（同色球衣内能否靠 pose 分人）——核心指标
        report["within_discrim_p50"] = (report["within"]["total_p50"] / report["intra_total"]["p50"]
                                        if report["intra_total"]["p50"] > 1e-9 else float("inf"))

    # 区分度比值
    cp50, ip50 = report["cross_total"]["p50"], report["intra_total"]["p50"]
    report["discrim_ratio_p50"] = cp50 / ip50 if ip50 > 1e-9 else float("inf")
    cp90, ip90 = report["cross_total"]["p90"], report["intra_total"]["p90"]
    report["discrim_ratio_p90"] = cp90 / ip90 if ip90 > 1e-9 else float("inf")

    # 结论判定：以队内区分度为准（同色球衣内分人），没有 team 就用整体
    if within_d["total"]:
        r50 = report["within_discrim_p50"]
        ctx = "队内（同色球衣）"
    else:
        r50 = report["discrim_ratio_p50"]
        ctx = "整体"
    if r50 > 3.0:
        verdict = f"区分度强（{ctx}跨人 >> 同人），值得做 ID 串号检测"
    elif r50 > 1.8:
        verdict = f"区分度中等（{ctx}），ID 串号检测可行但需配合其他特征"
    elif r50 > 1.2:
        verdict = f"区分度弱（{ctx}），单独靠 pose 特征难支撑串号检测"
    else:
        verdict = "无明显区分度，pose 特征救不了串号（类似号码ReID 负结果）"
    report["verdict"] = verdict

    # 各维度贡献：角度 vs 颜色占比
    ang_contrib = report["cross_angle"]["p50"] / report["cross_total"]["p50"] if report["cross_total"]["p50"] > 1e-9 else 0
    col_contrib = report["cross_color"]["p50"] / report["cross_total"]["p50"] if report["cross_total"]["p50"] > 1e-9 else 0
    report["dim_contribution"] = {"angle_frac": round(ang_contrib, 3), "color_frac": round(col_contrib, 3)}

    print("\n=== 区分度报告 ===", flush=True)
    print(f"ids={len(ids)}  跨人对={len(cross_d['total'])}  同人对={len(intra_d['total'])}", flush=True)
    print(f"同人帧间距离 total: P50={ip50:.3f} P90={ip90:.3f} mean={report['intra_total']['mean']:.3f}", flush=True)
    print(f"跨人聚合距离 total: P50={cp50:.3f} P90={cp90:.3f} mean={report['cross_total']['mean']:.3f}", flush=True)
    print(f"整体区分度比值: P50={report['discrim_ratio_p50']:.2f}x  P90={report['discrim_ratio_p90']:.2f}x", flush=True)
    print(f"纯角度区分度比值 P50={report['discrim_angle_p50']:.2f}x（剥离颜色）", flush=True)
    print(f"维度贡献: 角度={ang_contrib:.1%}  颜色={col_contrib:.1%}", flush=True)
    if within_d["total"]:
        print(f"\n[同色球衣内] 对数={report['within']['pairs']}  总距P50={report['within']['total_p50']:.3f}  角度P50={report['within']['angle_p50']:.3f}  颜色P50={report['within']['color_p50']:.3f}", flush=True)
        print(f"[跨队]        对数={report['between']['pairs']}  总距P50={report['between']['total_p50']:.3f}  角度P50={report['between']['angle_p50']:.3f}  颜色P50={report['between']['color_p50']:.3f}", flush=True)
        print(f"队内区分度比值 P50={report['within_discrim_p50']:.2f}x ← 同色球衣内分人的核心指标", flush=True)
    print(f"\n结论: {verdict}", flush=True)

    if OUT:
        # 附每个 id 的聚合向量（供下游调试）
        report["ids"] = {str(oid): {"n_frames": d["n_frames"], "mean_quality": d["mean_quality"]} for oid, d in id_data.items()}
        OUT.parent.mkdir(parents=True, exist_ok=True)
        OUT.write_text(json.dumps(report, ensure_ascii=False, indent=2))
        print(f"\n报告 -> {OUT}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
