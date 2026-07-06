"""pose_judge —— 视频 → 每帧 YOLOv8n-pose 检测 + 躯干 crop → 全片段 KMeans(2) → 判色可视化。

vs pose_team.py：不依赖 tracks.jsonl。YOLOv8n-pose 一个模型同时出 person 框 + 17 关键点。
质心在全片段所有 person 框上 fit 一次，per-box 最近邻判 A/B。
不做 tracking —— 每帧每框独立判，只为看 team 判色准不准，不关联 id。

Env:
    PJ_VIDEO       输入视频
    PJ_OUT         输出 review mp4
    PJ_MODEL       yolov8n-pose default
    PJ_MAX_FRAMES  0 = all
    PJ_SELFTEST=1  self-check
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import cv2
import numpy as np

VIDEO = Path(os.environ.get("PJ_VIDEO", "/tmp/hota_annot/cba_test3.mp4"))
OUT = Path(os.environ.get("PJ_OUT", "/tmp/hota_annot/pose_judge_test3.mp4"))
MODEL = os.environ.get("PJ_MODEL", "yolov8n-pose.pt")
MAX_FRAMES = int(os.environ.get("PJ_MAX_FRAMES", "0"))
SELFTEST = os.environ.get("PJ_SELFTEST", "0") in {"1", "true", "True"}

# A/B 颜色（BGR）—— A=红 B=蓝（与 web_annotate 一致）
COLOR_A = (0, 0, 255)
COLOR_B = (255, 0, 0)


def torso_crop(frame: np.ndarray, kpts: np.ndarray, bbox: tuple[int, int, int, int]) -> np.ndarray:
    """kpts: (17,2). 用肩-髋四边形 crop；缺失或太小回退 bbox 几何 crop（胸-腰段）。"""
    h, w = frame.shape[:2]
    ls, rs, rhip, lhip = 5, 6, 12, 11
    pts = [kpts[i] for i in (ls, rs, rhip, lhip)]
    valid = [p for p in pts if not (p[0] == 0 and p[1] == 0)]
    if len(valid) >= 3:
        xs = [p[0] for p in valid]; ys = [p[1] for p in valid]
        x1 = int(max(0, min(xs) - 5)); x2 = int(min(w, max(xs) + 5))
        y1 = int(max(0, min(ys) - 5)); y2 = int(min(h, max(ys) + 5))
        if x2 - x1 >= 4 and y2 - y1 >= 4:
            return _feat(frame[y1:y2, x1:x2])
    # fallback：bbox 胸-腰（y 15-60%，x 32-68%）
    bx1, by1, bx2, by2 = bbox
    ty1 = int(by1 + 0.15 * (by2 - by1)); ty2 = int(by1 + 0.60 * (by2 - by1))
    tx1 = int(bx1 + 0.32 * (bx2 - bx1)); tx2 = int(bx1 + 0.68 * (bx2 - bx1))
    crop = frame[ty1:ty2, tx1:tx2]
    return _feat(crop) if crop.size else np.zeros(6, dtype=np.float32)


def _feat(crop: np.ndarray) -> np.ndarray:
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
    best, best_inertia = None, np.inf
    for seed in range(5):
        km = KMeans(n_clusters=2, random_state=seed, n_init=1).fit(Xs)
        if km.inertia_ < best_inertia:
            best_inertia, best = km.inertia_, km
    return best.cluster_centers_, mean, std


def nearest(centroids, mean, std, feat) -> int:
    fs = (feat - mean) / std
    return int(np.argmin(np.linalg.norm(centroids - fs, axis=1)))


def _self_check() -> None:
    feats_a = [np.array([10, 200, 100, 100, 150, 150], dtype=np.float32) for _ in range(8)]
    feats_b = [np.array([200, 50, 200, 200, 100, 100], dtype=np.float32) for _ in range(8)]
    c, m, s = fit_centroids(feats_a + feats_b)
    assert nearest(c, m, s, feats_a[0]) != nearest(c, m, s, feats_b[0])


def main() -> int:
    if SELFTEST:
        _self_check()
        print("self-check passed", flush=True)
        return 0
    from ultralytics import YOLO

    cap = cv2.VideoCapture(str(VIDEO))
    if not cap.isOpened():
        raise RuntimeError(f"cannot open {VIDEO}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    n = min(MAX_FRAMES, total) if MAX_FRAMES > 0 else total
    model = YOLO(MODEL)

    # pass 1: 收集所有 (frame_idx, box, kpts, feat)
    print(f"pass 1: reading {n} frames from {VIDEO.name}", flush=True)
    raw: list[tuple[int, tuple[int, int, int, int], np.ndarray, np.ndarray]] = []
    fi = 0
    while fi < n:
        ok, frame = cap.read()
        if not ok:
            break
        res = model(frame, verbose=False)[0]
        if res.boxes is not None and res.keypoints is not None:
            boxes = res.boxes.xyxy.cpu().numpy()
            kps_all = res.keypoints.xy.cpu().numpy()
            for b, kpts in zip(boxes, kps_all):
                bx1, by1, bx2, by2 = map(int, b.tolist())
                if bx2 - bx1 < 10 or by2 - by1 < 10:
                    continue  # 滤掉过小框（噪声/远场）
                feat = torso_crop(frame, kpts, (bx1, by1, bx2, by2))
                if feat.any():
                    raw.append((fi, (bx1, by1, bx2, by2), kpts, feat))
        fi += 1
        if fi % 50 == 0:
            print(f"  frame {fi}/{n}, {len(raw)} feats", flush=True)
    if not raw:
        raise RuntimeError("no features collected")
    print(f"collected {len(raw)} person-feats from {fi} frames", flush=True)

    # 全片段 KMeans
    centroids, mean, std = fit_centroids([f for *_, f in raw])
    print("fitted 2 centroids", flush=True)

    # pass 2: 每框判 team，重读帧画框写 mp4
    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    vw = cv2.VideoWriter(str(OUT), fourcc, fps, (int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
                                                  int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))))
    # 按帧分组判色结果
    by_frame: dict[int, list[tuple[tuple[int, int, int, int], int]]] = {}
    for fi_i, box, kpts, feat in raw:
        team = "A" if nearest(centroids, mean, std, feat) == 0 else "B"
        by_frame.setdefault(fi_i, []).append((box, team))
    a_total = sum(1 for _, _, _, f in raw if nearest(centroids, mean, std, f) == 0)
    b_total = len(raw) - a_total
    print(f"teamA={a_total} teamB={b_total} ratio={a_total/(a_total+b_total):.2f}", flush=True)

    for fi_i in range(fi):
        ok, frame = cap.read()
        if not ok:
            break
        for (bx1, by1, bx2, by2), team in by_frame.get(fi_i, []):
            c = COLOR_A if team == "A" else COLOR_B
            cv2.rectangle(frame, (bx1, by1), (bx2, by2), c, 3)
            cv2.rectangle(frame, (bx1, max(by1 - 26, 0)), (bx1 + 28, by1), c, -1)
            cv2.putText(frame, team, (bx1 + 4, max(by1 - 8, 12)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 2, cv2.LINE_AA)
        cv2.putText(frame, f"f{fi_i} A={a_total} B={b_total}", (12, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2, cv2.LINE_AA)
        vw.write(frame)
    vw.release()
    cap.release()
    print(f"wrote {OUT}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
