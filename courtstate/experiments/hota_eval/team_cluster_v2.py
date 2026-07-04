"""Team clustering v2 — 治判错：crop 上移 + 全片段校准 + per-id 强制单队。

vs team_cluster.py 的 3 个改动：
1. crop 从躯干(y 25-55%) 上移到肩/胸前(y 10-40%)，避开无袖球衣的手臂/皮肤污染。
2. 校准从前 30 帧 → 全片段所有 isolated 框，质心稳得多。
3. per-id 强制单队：每个 obj_id 全程投票取多数队，强制覆盖（不再 vote_window=5 软平滑）。

输入输出与 team_cluster.py 兼容：tracks.jsonl → tracks_team.jsonl + team_assignment.json。

Env:
    TEAM_IN / TEAM_VIDEO / TEAM_OUT_DIR / TEAM_MAX_FRAMES
"""
from __future__ import annotations

import json
import os
import sys
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np

IN = Path(os.environ.get("TEAM_IN", "/tmp/rf_reid_tune/tracks.jsonl"))
VIDEO = Path(os.environ.get("TEAM_VIDEO", "input_video/cba_test1.mov"))
OUT_DIR = Path(os.environ.get("TEAM_OUT_DIR", "/tmp/team_v2"))
MAX_FRAMES = int(os.environ.get("TEAM_MAX_FRAMES", "0"))
SELFTEST = os.environ.get("TEAM_SELFTEST", "0") in {"1", "true", "True"}

# crop 躯干中段（胸到腰，y 15-60%，x 32-68%）：
# 用户观察驱动 —— 纯肩/胸(10-40%)瘦人侧身漏手臂；拉长到胸-腰，主体仍是球衣。
# env 暴露方便调：TEAM_CROP_Y1/Y2/X1/X2（0-1 比例）
CROP_Y1 = float(os.environ.get("TEAM_CROP_Y1", "0.15"))
CROP_Y2 = float(os.environ.get("TEAM_CROP_Y2", "0.60"))
CROP_X1 = float(os.environ.get("TEAM_CROP_X1", "0.32"))
CROP_X2 = float(os.environ.get("TEAM_CROP_X2", "0.68"))


def extract_jersey_features(frame: np.ndarray, x1: int, y1: int, x2: int, y2: int) -> np.ndarray:
    x1, y1, x2, y2 = int(x1), int(y1), int(x2), int(y2)
    h, w = frame.shape[:2]
    x1 = max(0, min(w - 1, x1)); x2 = max(0, min(w - 1, x2))
    y1 = max(0, min(h - 1, y1)); y2 = max(0, min(h - 1, y2))
    if x2 - x1 < 4 or y2 - y1 < 4:
        return np.zeros(6, dtype=np.float32)
    ty1 = int(y1 + CROP_Y1 * (y2 - y1)); ty2 = int(y1 + CROP_Y2 * (y2 - y1))
    tx1 = int(x1 + CROP_X1 * (x2 - x1)); tx2 = int(x1 + CROP_X2 * (x2 - x1))
    crop = frame[ty1:ty2, tx1:tx2]
    if crop.size == 0:
        return np.zeros(6, dtype=np.float32)
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    lab = cv2.cvtColor(crop, cv2.COLOR_BGR2LAB)
    sat = hsv[:, :, 1].astype(np.float32)
    colourful = sat > 40
    hue_mean = hsv[:, :, 0].astype(np.float32)[colourful].mean() if colourful.any() else 0.0
    return np.array(
        [hue_mean, sat.mean(), hsv[:, :, 2].astype(np.float32).mean(),
         lab[:, :, 0].mean(), lab[:, :, 1].mean(), lab[:, :, 2].mean()],
        dtype=np.float32,
    )


def _iou(a: dict, b: dict) -> float:
    ix = max(0, min(a["x2"], b["x2"]) - max(a["x1"], b["x1"]))
    iy = max(0, min(a["y2"], b["y2"]) - max(a["y1"], b["y1"]))
    inter = ix * iy
    ua = (a["x2"] - a["x1"]) * (a["y2"] - a["y1"]) + (b["x2"] - b["x1"]) * (b["y2"] - b["y1"]) - inter
    return inter / ua if ua > 0 else 0.0


def _is_isolated(d: dict, others: list[dict], thresh: float = 0.1) -> bool:
    return all(_iou(d, o) <= thresh for o in others if o is not d and o["cls"] == "player")


def fit_centroids(feats: list[np.ndarray]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """全片段 KMeans(2)，返回 (centroids, mean, std) for standardized space."""
    from sklearn.cluster import KMeans
    X = np.stack(feats)
    mean = X.mean(axis=0); std = X.std(axis=0) + 1e-6
    Xs = (X - mean) / std
    best, best_inertia = None, np.inf
    for seed in range(5):
        km = KMeans(n_clusters=2, random_state=seed, n_init=1).fit(Xs)
        if km.inertia_ < best_inertia:
            best_inertia, best = km.inertia_, km
    return best.cluster_centers_, mean, std


def nearest(centroids: np.ndarray, mean: np.ndarray, std: np.ndarray, feat: np.ndarray) -> int:
    fs = (feat - mean) / std
    d = np.linalg.norm(centroids - fs, axis=1)
    return int(np.argmin(d))


def load_tracks(path: Path) -> dict[int, list[dict]]:
    by: dict[int, list[dict]] = defaultdict(list)
    with path.open() as f:
        for line in f:
            r = json.loads(line)
            by[r["frame_idx"]].append(r)
    return by


def _self_check() -> None:
    # 构造两个明显不同的颜色簇
    feats_a = [np.array([10, 200, 100, 100, 150, 150], dtype=np.float32) for _ in range(10)]
    feats_b = np.array([200, 50, 200, 200, 100, 100], dtype=np.float32)
    feats = feats_a + [feats_b for _ in range(10)]
    centroids, mean, std = fit_centroids(feats)
    # 最近邻应把 a 类聚到一类
    a_label = nearest(centroids, mean, std, feats_a[0])
    b_label = nearest(centroids, mean, std, feats_b)
    assert a_label != b_label


def main() -> int:
    if SELFTEST:
        _self_check()
        print("self-check passed", flush=True)
        return 0
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    by_frame = load_tracks(IN)
    frames_sorted = sorted(by_frame)
    if MAX_FRAMES > 0:
        frames_sorted = frames_sorted[:MAX_FRAMES]

    cap = cv2.VideoCapture(str(VIDEO))
    if not cap.isOpened():
        raise RuntimeError(f"cannot open {VIDEO}")

    # pass 1: 读全片段，存每个 (frame_idx, obj_id) 的特征 + isolated 标记
    raw: list[tuple[int, int, np.ndarray]] = []  # (frame_idx, obj_id, feat)
    calib_feats: list[np.ndarray] = []
    for fi in frames_sorted:
        cap.set(cv2.CAP_PROP_POS_FRAMES, fi)
        ok, frame = cap.read()
        if not ok:
            continue
        rows = by_frame.get(fi, [])
        for d in rows:
            if d["cls"] != "player":
                continue
            feat = extract_jersey_features(frame, d["x1"], d["y1"], d["x2"], d["y2"])
            raw.append((fi, int(d["obj_id"]), feat))
            if _is_isolated(d, rows):
                calib_feats.append(feat)
    if not calib_feats:
        raise RuntimeError("no isolated player boxes for calibration")
    print(f"collected {len(raw)} player-feats, {len(calib_feats)} isolated for calib", flush=True)

    # 全片段 KMeans
    centroids, mean, std = fit_centroids(calib_feats)
    print("fitted 2 centroids on full-clip isolated boxes", flush=True)

    # pass 2: per-box 最近邻 → per-id 全程投票 → 强制单队
    id_votes: dict[int, Counter] = defaultdict(Counter)
    per_box_label: dict[tuple[int, int], int] = {}
    for fi, oid, feat in raw:
        lab = nearest(centroids, mean, std, feat)
        per_box_label[(fi, oid)] = lab
        id_votes[oid][lab] += 1

    id_team: dict[int, str] = {}
    for oid, counter in id_votes.items():
        best = counter.most_common(1)[0][0]
        id_team[oid] = "A" if best == 0 else "B"

    # 写 tracks_team.jsonl + team_assignment.json
    team_rows: list[dict] = []
    assignment: dict[int, list[dict]] = {}
    for fi in frames_sorted:
        for d in by_frame.get(fi, []):
            r = dict(d)
            if d["cls"] == "player":
                t = id_team.get(int(d["obj_id"]), "")
                r["team"] = t
                if t:
                    assignment.setdefault(fi, []).append({"obj_id": int(d["obj_id"]), "team": t})
            else:
                r["team"] = ""
            team_rows.append(r)
    with (OUT_DIR / "tracks_team.jsonl").open("w") as f:
        for r in sorted(team_rows, key=lambda r: (r["frame_idx"], r["obj_id"])):
            f.write(json.dumps(r) + "\n")
    with (OUT_DIR / "team_assignment.json").open("w") as f:
        json.dump({"frames": {str(k): v for k, v in assignment.items()}}, f)
    cap.release()
    a = sum(1 for r in team_rows if r["team"] == "A")
    b = sum(1 for r in team_rows if r["team"] == "B")
    print(f"done: teamA={a} teamB={b} ratio={a/(a+b):.2f} -> {OUT_DIR}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
