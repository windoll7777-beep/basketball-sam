"""A: pose team 判色 —— YOLOv8n-pose 躯干四边形精准 crop 球衣，治 team 判错。

vs team_cluster_v2.py：v2 用固定比例(y 15-60%)几何 crop，瘦人侧身漏手臂。
本脚本用 pose 关键点（左肩-右肩-右髋-左髋）四边形精准定位躯干，纯球衣区。

流程：tracks.jsonl → 每帧每个 player 框跑 YOLOv8n-pose →
      取肩髋四边形（pose 准的话）；pose 缺失则回退几何 crop →
      HSV+LAB 特征 → 全片段 KMeans(2) → per-id 强制单队。

Env:
    POSE_TEAM_IN     tracks.jsonl
    POSE_TEAM_VIDEO  video
    POSE_TEAM_OUT    output tracks_team.jsonl
    POSE_TEAM_MODEL  yolov8n-pose default
    POSE_SELFTEST=1  self-check
"""
from __future__ import annotations

import json
import os
import sys
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np

IN = Path(os.environ.get("POSE_TEAM_IN", "/tmp/test3_reid/tracks.jsonl"))
VIDEO = Path(os.environ.get("POSE_TEAM_VIDEO", "input_video/cba_test3.mp4"))
OUT_DIR = Path(os.environ.get("POSE_TEAM_OUT_DIR", "/tmp/pose_team"))
MODEL = os.environ.get("POSE_TEAM_MODEL", "yolov8n-pose.pt")
SELFTEST = os.environ.get("POSE_SELFTEST", "0") in {"1", "true", "True"}

# 几何 crop 回退（pose 缺失时用）
CROP_Y1, CROP_Y2 = 0.15, 0.60
CROP_X1, CROP_X2 = 0.32, 0.68


def extract_torso_features(
    frame: np.ndarray,
    kpts: np.ndarray,
    bbox: tuple[int, int, int, int] | None = None,
) -> np.ndarray:
    """kpts: (17,2) 关键点。用肩-髋四边形 crop；不足回退 bbox 几何 crop。"""
    h, w = frame.shape[:2]
    ls, rs, rhip, lhip = 5, 6, 12, 11
    pts = [kpts[i] for i in (ls, rs, rhip, lhip)]
    valid = [p for p in pts if not (p[0] == 0 and p[1] == 0)]
    if len(valid) < 3:
        return _geom_crop(frame, bbox)
    xs = [p[0] for p in valid]; ys = [p[1] for p in valid]
    x1 = int(max(0, min(xs) - 5)); x2 = int(min(w, max(xs) + 5))
    y1 = int(max(0, min(ys) - 5)); y2 = int(min(h, max(ys) + 5))
    if x2 - x1 < 4 or y2 - y1 < 4:
        return _geom_crop(frame, bbox)
    return _feat_from_crop(frame[y1:y2, x1:x2])


def _geom_crop(
    frame: np.ndarray,
    bbox: tuple[int, int, int, int] | None = None,
) -> np.ndarray:
    """pose 缺失回退：bbox 内 CROP_* 比例 crop；bbox 缺失才整帧中心兜底。"""
    if bbox is not None:
        x1, y1, x2, y2 = bbox
        crop = frame[int(y1 + CROP_Y1 * (y2 - y1)):int(y1 + CROP_Y2 * (y2 - y1)),
                     int(x1 + CROP_X1 * (x2 - x1)):int(x1 + CROP_X2 * (x2 - x1))]
        return _feat_from_crop(crop)
    h, w = frame.shape[:2]
    crop = frame[int(h * 0.3):int(h * 0.7), int(w * 0.3):int(w * 0.7)]
    return _feat_from_crop(crop)


def _feat_from_crop(crop: np.ndarray) -> np.ndarray:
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


def fit_centroids(feats: list[np.ndarray]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    from sklearn.cluster import KMeans
    X = np.stack(feats)
    mean = X.mean(axis=0); std = X.std(axis=0) + 1e-6
    Xs = (X - mean) / std
    best = None; best_i = np.inf
    for seed in range(5):
        km = KMeans(n_clusters=2, random_state=seed, n_init=1).fit(Xs)
        if km.inertia_ < best_i:
            best_i, best = km.inertia_, km
    return best.cluster_centers_, mean, std


def nearest(centroids, mean, std, feat) -> int:
    fs = (feat - mean) / std
    return int(np.argmin(np.linalg.norm(centroids - fs, axis=1)))


def load_tracks(path: Path) -> dict[int, list[dict]]:
    by = defaultdict(list)
    with path.open() as f:
        for line in f:
            r = json.loads(line)
            by[r["frame_idx"]].append(r)
    return by


def _self_check() -> None:
    # 构造两个不同颜色簇，验证 fit + nearest
    feats_a = [np.array([10, 200, 100, 100, 150, 150], dtype=np.float32) for _ in range(8)]
    feats_b = [np.array([200, 50, 200, 200, 100, 100], dtype=np.float32) for _ in range(8)]
    c, m, s = fit_centroids(feats_a + feats_b)
    assert nearest(c, m, s, feats_a[0]) != nearest(c, m, s, feats_b[0])
    # torso / geom crop：bbox 路径 vs 全零 kpts 路径都应回 bbox crop
    frame = np.zeros((100, 100, 3), dtype=np.uint8)
    frame[20:60, 30:70] = 200  # bbox 内非零
    zero_kpts = np.zeros((17, 2), dtype=np.float32)
    feat_bbox_only = _geom_crop(frame, (20, 20, 80, 80))
    feat_via_torso = extract_torso_features(frame, zero_kpts, (20, 20, 80, 80))
    assert feat_bbox_only.shape == (6,) and feat_via_torso.shape == (6,)
    # 无 bbox 兜底也不应崩
    feat_nobbox = _geom_crop(frame, None)
    assert feat_nobbox.shape == (6,)


def main() -> int:
    if SELFTEST:
        _self_check()
        print("self-check passed", flush=True)
        return 0
    from ultralytics import YOLO
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    by_frame = load_tracks(IN)
    frames_sorted = sorted(by_frame)
    cap = cv2.VideoCapture(str(VIDEO))
    model = YOLO(MODEL)

    raw: list[tuple[int, int, np.ndarray]] = []
    pose_hit = 0; pose_miss = 0
    for fi in frames_sorted:
        cap.set(cv2.CAP_PROP_POS_FRAMES, fi)
        ok, frame = cap.read()
        if not ok:
            continue
        players = [d for d in by_frame.get(fi, []) if d["cls"] == "player"]
        if not players:
            continue
        # 整帧跑一次 pose（比每个框跑快）
        res = model(frame, verbose=False)[0]
        kpts_by_box: dict[int, np.ndarray] = {}
        if res.boxes is not None and res.keypoints is not None:
            boxes = res.boxes.xyxy.cpu().numpy()
            kps_all = res.keypoints.xy.cpu().numpy()
            for d in players:
                dx1, dy1, dx2, dy2 = d["x1"], d["y1"], d["x2"], d["y2"]
                dcx, dcy = (dx1 + dx2) / 2, (dy1 + dy2) / 2
                best_i, best_iou = -1, 0
                for i, b in enumerate(boxes):
                    # 检测框中心是否落在 track 框内 + 取最大重叠
                    bx1, by1, bx2, by2 = b.tolist()
                    bcx, bcy = (bx1 + bx2) / 2, (by1 + by2) / 2
                    if not (dx1 <= bcx <= dx2 and dy1 <= bcy <= dy2):
                        continue
                    ix = max(0, min(dx2, bx2) - max(dx1, bx1))
                    iy = max(0, min(dy2, by2) - max(dy1, by1))
                    inter = ix * iy
                    if inter > best_iou:
                        best_iou, best_i = inter, i
                if best_i >= 0:
                    kpts_by_box[int(d["obj_id"])] = kps_all[best_i]
        for d in players:
            oid = int(d["obj_id"])
            kpts = kpts_by_box.get(oid)
            if kpts is None:
                pose_miss += 1
                # 回退：从 track 框几何 crop
                feat = _feat_from_crop(frame[int(d["y1"] + CROP_Y1 * (d["y2"] - d["y1"])):
                                            int(d["y1"] + CROP_Y2 * (d["y2"] - d["y1"])),
                                            int(d["x1"] + CROP_X1 * (d["x2"] - d["x1"])):
                                            int(d["x1"] + CROP_X2 * (d["x2"] - d["x1"]))])
            else:
                pose_hit += 1
                feat = extract_torso_features(
                    frame, kpts, (int(d["x1"]), int(d["y1"]), int(d["x2"]), int(d["y2"]))
                )
            raw.append((fi, oid, feat))

    # 全片段 KMeans + per-id 强制单队
    calib_feats = [f for _, _, f in raw if f.any()]
    if not calib_feats:
        raise RuntimeError("no features")
    centroids, mean, std = fit_centroids(calib_feats)
    id_votes = defaultdict(Counter)
    for fi, oid, feat in raw:
        id_votes[oid][nearest(centroids, mean, std, feat)] += 1
    id_team = {oid: ("A" if c.most_common(1)[0][0] == 0 else "B") for oid, c in id_votes.items()}

    team_rows = []
    for fi in frames_sorted:
        for d in by_frame.get(fi, []):
            r = dict(d)
            r["team"] = id_team.get(int(d["obj_id"]), "") if d["cls"] == "player" else ""
            team_rows.append(r)
    with (OUT_DIR / "tracks_team.jsonl").open("w") as f:
        for r in sorted(team_rows, key=lambda r: (r["frame_idx"], r["obj_id"])):
            f.write(json.dumps(r) + "\n")
    cap.release()
    a = sum(1 for r in team_rows if r["team"] == "A")
    b = sum(1 for r in team_rows if r["team"] == "B")
    print(f"pose_hit={pose_hit} pose_miss={pose_miss} teamA={a} teamB={b} ratio={a/(a+b):.2f} -> {OUT_DIR}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
