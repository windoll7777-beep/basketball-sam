"""pose_split_sam2 —— YOLOm 检测 + SAM2 mask + KMeans 判色 + pants 判裁判。
SAM2 mask 替代 pose crop，特征更纯（无背景污染）。

Env:
    PSS_VIDEO      默认 /tmp/cba_test3.mp4
    PSS_OUT        默认 /tmp/pose_split_sam2.mp4
    PSS_MODEL      默认 yolov8m-pose.pt
    PSS_DEVICE     默认 cuda
    PSS_CONF       默认 0.20
    PSS_IMGSZ      默认 1280
    PSS_BOTTOM_STRIP 默认 75
    PSS_MIN_BOX_H  默认 80
    PSS_REF_PANTS_VAL 默认 70
    PSS_MAX_FRAMES 默认 0 (all)
    PSS_SELFTEST=1
"""
from __future__ import annotations

import os
import sys
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
import torch

VIDEO = Path(os.environ.get("PSS_VIDEO", "/tmp/cba_test3.mp4"))
OUT = Path(os.environ.get("PSS_OUT", "/tmp/pose_split_sam2.mp4"))
MODEL = os.environ.get("PSS_MODEL", "yolov8m-pose.pt")
DEVICE = os.environ.get("PSS_DEVICE", "cuda" if torch.cuda.is_available() else "cpu")
CONF = float(os.environ.get("PSS_CONF", "0.20"))
IMGSZ = int(os.environ.get("PSS_IMGSZ", "1280"))
BOTTOM_STRIP = int(os.environ.get("PSS_BOTTOM_STRIP", "75"))
MIN_BOX_H = int(os.environ.get("PSS_MIN_BOX_H", "80"))
REF_PANTS_VAL = float(os.environ.get("PSS_REF_PANTS_VAL", "70"))
MAX_FRAMES = int(os.environ.get("PSS_MAX_FRAMES", "0"))
SELFTEST = os.environ.get("PSS_SELFTEST", "0") in {"1", "true", "True"}
SAM2_CFG = "sam2_hiera_b+.yaml"
SAM2_WEIGHTS = "/home/d0ng/sam2/checkpoints/sam2_hiera_base_plus.pt"

COLOR_A = (0, 0, 255)
COLOR_B = (255, 0, 0)
COLOR_REF = (0, 255, 255)


def feat_block(pix: np.ndarray) -> np.ndarray:
    """像素 (Nx3 或 HxWx3) → 6 维 HSV+LAB 均值。"""
    if pix is None or pix.size == 0:
        return np.zeros(6, dtype=np.float32)
    if pix.ndim == 1 or (pix.ndim == 2 and pix.shape[-1] == 3):
        pix = pix.reshape(1, -1, 3)
    if pix.shape[-1] != 3:
        return np.zeros(6, dtype=np.float32)
    img = pix.astype(np.uint8)
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    sat = hsv[:, :, 1].astype(np.float32)
    cf = sat > 40
    hue = float(hsv[:, :, 0].astype(np.float32)[cf].mean()) if cf.any() else 0.0
    return np.array([hue, float(sat.mean()), float(hsv[:, :, 2].astype(np.float32).mean()),
                     float(lab[:, :, 0].mean()), float(lab[:, :, 1].mean()), float(lab[:, :, 2].mean())], dtype=np.float32)


def _box_val(pix: np.ndarray) -> float:
    if pix is None or pix.size == 0:
        return 255.0
    if pix.ndim == 1 or (pix.ndim == 2 and pix.shape[-1] == 3):
        pix = pix.reshape(1, -1, 3)
    if pix.shape[-1] != 3:
        return 255.0
    return float(cv2.cvtColor(pix.astype(np.uint8), cv2.COLOR_BGR2HSV)[:, :, 2].mean())


def fit_centroids(feats: list[np.ndarray], k: int = 2):
    from sklearn.cluster import KMeans
    X = np.stack(feats)
    mean = X.mean(axis=0); std = X.std(axis=0) + 1e-6
    Xs = (X - mean) / std
    best, best_i = None, np.inf
    for seed in range(5):
        km = KMeans(n_clusters=k, random_state=seed, n_init=1).fit(Xs)
        if km.inertia_ < best_i:
            best, best_i = km, km.inertia_
    return best.cluster_centers_, mean, std


def nearest(centroids, mean, std, feat) -> int:
    fs = (feat - mean) / std
    return int(np.argmin(np.linalg.norm(centroids - fs, axis=1)))


def _self_check() -> None:
    feats_a = [np.array([10, 200, 100, 100, 150, 150], dtype=np.float32) for _ in range(8)]
    feats_b = [np.array([200, 50, 200, 200, 100, 100], dtype=np.float32) for _ in range(8)]
    c, m, s = fit_centroids(feats_a + feats_b, k=2)
    assert nearest(c, m, s, feats_a[0]) != nearest(c, m, s, feats_b[0])


def main() -> int:
    if SELFTEST:
        _self_check()
        print("self-check passed", flush=True)
        return 0

    from ultralytics import YOLO
    from sam2.build_sam import build_sam2
    from sam2.sam2_image_predictor import SAM2ImagePredictor

    model = YOLO(MODEL)
    sam2 = build_sam2(SAM2_CFG, SAM2_WEIGHTS, device=DEVICE)
    predictor = SAM2ImagePredictor(sam2)

    cap = cv2.VideoCapture(str(VIDEO))
    if not cap.isOpened():
        raise RuntimeError(f"cannot open {VIDEO}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height_raw = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    height = max(1, height_raw - BOTTOM_STRIP)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    n = min(MAX_FRAMES, total) if MAX_FRAMES > 0 else total
    print(f"pass1: {n} frames device={DEVICE}", flush=True)

    # pass1: 每帧检测 + SAM2 分割 + 收集 mask 像素特征
    raw: list[tuple[int, list, list]] = []  # (fi, boxes, [(feat, pants_val)])
    feats_all: list[np.ndarray] = []
    pants_all: list[float] = []
    fi = 0
    while fi < n:
        ok, frame = cap.read()
        if not ok:
            break
        if BOTTOM_STRIP > 0:
            frame = frame[:frame.shape[0] - BOTTOM_STRIP]
        res = model(frame, verbose=False, conf=CONF, imgsz=IMGSZ, device=DEVICE)[0]
        boxes_in_frame = []
        feats_in_frame = []
        pants_in_frame = []
        if res.boxes is not None:
            bs = res.boxes.xyxy.cpu().numpy().astype(int)
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            predictor.set_image(rgb)
            for b in bs:
                x1, y1, x2, y2 = b.tolist()
                if y2 - y1 < MIN_BOX_H:
                    continue
                mk, _, _ = predictor.predict(box=np.array([x1, y1, x2, y2]), multimask_output=False)
                mask = mk[0]
                player_pix = frame[mask > 0]
                # torso（mask 上半部分）+ pants（mask 下半部分）
                ys = np.where(mask > 0)[1] if False else np.where(mask > 0)[0]
                if len(ys) == 0:
                    continue
                y_mid = int(ys.min() + (ys.max() - ys.min()) * 0.55)
                torso_mask = mask.copy()
                torso_mask[y_mid:] = 0
                pants_mask = mask.copy()
                pants_mask[:y_mid] = 0
                torso_pix = frame[torso_mask > 0]
                pants_pix = frame[pants_mask > 0]
                f = feat_block(torso_pix)
                pv = _box_val(pants_pix)
                boxes_in_frame.append((x1, y1, x2, y2))
                feats_in_frame.append(len(feats_all))
                feats_all.append(f)
                pants_all.append(pv)
                pants_in_frame.append(pv)
        raw.append((fi, boxes_in_frame, feats_in_frame))
        fi += 1
        if fi % 50 == 0:
            print(f"  frame {fi}/{n} feats={len(feats_all)}", flush=True)

    if not feats_all:
        raise RuntimeError("no features")
    print(f"collected {len(feats_all)} feats from {fi} frames", flush=True)

    # KMeans(2) 分两队球员，pants val 判裁判
    centroids, mean, std = fit_centroids(feats_all, k=2)
    torso_val_per_cluster = []
    for ci in range(2):
        mask = np.array([nearest(centroids, mean, std, f) == ci for f in feats_all])
        if mask.any():
            tvs = [feats_all[i][2] for i in range(len(feats_all)) if mask[i]]
            torso_val_per_cluster.append((np.mean(tvs), ci))
    torso_val_per_cluster.sort()
    player_clusters = [c for _, c in torso_val_per_cluster] if len(torso_val_per_cluster) >= 2 else [0, 1]
    cluster_color = {player_clusters[0]: COLOR_A, player_clusters[1]: COLOR_B}
    cluster_label = {player_clusters[0]: "A", player_clusters[1]: "B"}
    print(f"fitted 2 centroids torso_vals={[(round(v,1),c) for v,c in torso_val_per_cluster]}", flush=True)

    # pass2: 渲染
    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    vw = cv2.VideoWriter(str(OUT), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))
    a_total = b_total = ref_total = 0
    by_frame = {r[0]: r for r in raw}
    for fi_i in range(fi):
        ok, frame = cap.read()
        if not ok:
            break
        if BOTTOM_STRIP > 0:
            frame = frame[:frame.shape[0] - BOTTOM_STRIP]
        _, boxes, feat_idxs = by_frame.get(fi_i, (fi_i, [], []))
        for box, fidx in zip(boxes, feat_idxs):
            ci = nearest(centroids, mean, std, feats_all[fidx])
            is_ref = pants_all[fidx] < REF_PANTS_VAL
            x1, y1, x2, y2 = box
            if is_ref:
                c, label = COLOR_REF, "R"
                ref_total += 1
            else:
                c = cluster_color.get(ci, (200, 200, 200))
                label = cluster_label.get(ci, "?")
                if label == "A": a_total += 1
                else: b_total += 1
            cv2.rectangle(frame, (x1, y1), (x2, y2), c, 3)
            cv2.rectangle(frame, (x1, max(y1 - 22, 0)), (x1 + 22, y1), c, -1)
            cv2.putText(frame, label, (x1 + 3, max(y1 - 6, 12)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0) if label == "R" else (255, 255, 255), 2, cv2.LINE_AA)
        cv2.putText(frame, f"f{fi_i} A={a_total} B={b_total} R={ref_total}", (12, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2, cv2.LINE_AA)
        vw.write(frame)
    vw.release()
    cap.release()
    print(f"wrote {OUT} A={a_total} B={b_total} R={ref_total}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
