"""pose_split_smoke —— 重叠帧上 pose 裸检测 + 每人独立判色，验证能否拆开被 tracker 合并的人。

不绑 tracker。每帧 YOLOv8s-pose 出所有人，torso crop + KMeans(2)，画所有框。
叠 tracker 框（白）做对照，看 pose 拆出的人是否落在 tracker 多人框里。

Env:
    PSS_VIDEO      默认 /tmp/hota_annot/clip2_clip_clean.mp4
    PSS_FRAMES     默认 "37,42,45,48"
    PSS_OUT        默认 /tmp/hota_annot/pose_split_smoke.jpg
    PSS_MODEL      默认 yolov8s-pose.pt
    PSS_TRACKS     默认 /tmp/hota_annot/clip2_tracks_window.json
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import cv2
import numpy as np

VIDEO = Path(os.environ.get("PSS_VIDEO", "/tmp/hota_annot/clip2_clip_clean.mp4"))
FRAMES = [int(x) for x in os.environ.get("PSS_FRAMES", "37,42,45,48").split(",") if x]
OUT = Path(os.environ.get("PSS_OUT", "/tmp/hota_annot/pose_split_smoke.jpg"))
MODEL = os.environ.get("PSS_MODEL", "yolov8s-pose.pt")
TRACKS = Path(os.environ.get("PSS_TRACKS", "/tmp/hota_annot/clip2_tracks_window.json"))
CONF = float(os.environ.get("PSS_CONF", "0.25"))  # pose conf 阈值，降一点治漏检
BUFFER = int(os.environ.get("PSS_BUFFER", "30"))  # tracker 框外扩 buffer，场内判定
DEVICE = os.environ.get("PSS_DEVICE", "mps")  # cpu / mps
MIN_BOX_H = int(os.environ.get("PSS_MIN_BOX_H", "80"))  # 无 tracks 时按最小框高滤场外观众

COLOR_A = (0, 0, 255)
COLOR_B = (255, 0, 0)


def torso_feat(frame: np.ndarray, kpts: np.ndarray) -> np.ndarray:
    h, w = frame.shape[:2]
    pts = [kpts[i] for i in (5, 6, 12, 11)]
    valid = [p for p in pts if not (p[0] == 0 and p[1] == 0)]
    if len(valid) < 3:
        return None
    xs = [p[0] for p in valid]; ys = [p[1] for p in valid]
    x1 = int(max(0, min(xs) - 5)); x2 = int(min(w, max(xs) + 5))
    y1 = int(max(0, min(ys) - 5)); y2 = int(min(h, max(ys) + 5))
    if x2 - x1 < 4 or y2 - y1 < 4:
        return None
    crop = frame[y1:y2, x1:x2]
    if crop.size == 0:
        return None
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    lab = cv2.cvtColor(crop, cv2.COLOR_BGR2LAB)
    sat = hsv[:, :, 1].astype(np.float32)
    colourful = sat > 40
    hue = hsv[:, :, 0].astype(np.float32)[colourful].mean() if colourful.any() else 0.0
    return np.array(
        [hue, sat.mean(), hsv[:, :, 2].astype(np.float32).mean(),
         lab[:, :, 0].mean(), lab[:, :, 1].mean(), lab[:, :, 2].mean()],
        dtype=np.float32,
    )


def iou(a, b) -> float:
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = max(0, ix2 - ix1), max(0, iy2 - iy1)
    inter = iw * ih
    if inter == 0:
        return 0.0
    aa = max(0, ax2 - ax1) * max(0, ay2 - ay1)
    ab = max(0, bx2 - bx1) * max(0, by2 - by1)
    return inter / max(1, aa + ab - inter)


def tracker_boxes(clip_frame: int) -> list[tuple[int, int, int, int]]:
    if not TRACKS.exists():
        return []
    d = json.load(TRACKS.open())
    for fr in d["frames"]:
        if int(fr.get("clip_frame", 0)) == clip_frame:
            return [(int(r["x1"]), int(r["y1"]), int(r["x2"]), int(r["y2"])) for r in fr.get("rows", [])]
    return []


def near_tracker(box: tuple[int, int, int, int], tracker_boxes: list[tuple[int, int, int, int]]) -> bool:
    """pose 框中心是否落在任一 tracker 框（外扩 BUFFER）内 → 场上判定。
    无 tracker 框时（如跑无 tracks 的长片段），回退按最小框高过滤场外观众/裁判。"""
    if not tracker_boxes:
        h = box[3] - box[1]
        return h >= MIN_BOX_H
    cx = (box[0] + box[2]) // 2
    cy = (box[1] + box[3]) // 2
    for tb in tracker_boxes:
        if tb[0] - BUFFER <= cx <= tb[2] + BUFFER and tb[1] - BUFFER <= cy <= tb[3] + BUFFER:
            return True
    return False


def main() -> int:
    from ultralytics import YOLO
    from sklearn.cluster import KMeans

    model = YOLO(MODEL)
    cap = cv2.VideoCapture(str(VIDEO))
    if not cap.isOpened():
        raise RuntimeError(f"cannot open {VIDEO}")

    # 收集所有目标帧的 pose + 特征
    feats: list[np.ndarray] = []
    per_frame: list[dict] = []
    for fi in FRAMES:
        cap.set(cv2.CAP_PROP_POS_FRAMES, fi)
        ok, frame = cap.read()
        if not ok:
            continue
        res = model(frame, verbose=False, conf=CONF)[0]
        if res.boxes is None or res.keypoints is None:
            per_frame.append({"fi": fi, "frame": frame, "boxes": [], "kpts": [], "idx": []})
            continue
        tbs = tracker_boxes(fi)
        boxes_all = res.boxes.xyxy.cpu().numpy()
        confs = res.boxes.conf.cpu().numpy() if res.boxes.conf is not None else None
        kpts_all = res.keypoints.xy.cpu().numpy()
        # 过滤：1) torso feat 可算 2) 场内（near tracker）
        boxes, kpts, idx_map = [], [], []
        for i, k in enumerate(kpts_all):
            box = tuple(map(int, boxes_all[i].tolist()))
            if not near_tracker(box, tbs):
                continue  # 场外（裁判/教练/观众/摄像）剔除
            f = torso_feat(frame, k)
            if f is None:
                continue
            boxes.append(box)
            kpts.append(k)
            idx_map.append(len(feats))
            feats.append(f)
        per_frame.append({"fi": fi, "frame": frame, "boxes": boxes, "kpts": kpts, "idx": idx_map})
        idx_map = []
        for i, k in enumerate(kpts):
            f = torso_feat(frame, k)
            if f is None:
                idx_map.append(-1)
            else:
                idx_map.append(len(feats))
                feats.append(f)
        per_frame.append({"fi": fi, "frame": frame, "boxes": boxes, "kpts": kpts, "idx": idx_map})

    cap.release()
    if not feats:
        raise RuntimeError("no features")

    X = np.stack(feats)
    mean = X.mean(axis=0); std = X.std(axis=0) + 1e-6
    Xs = (X - mean) / std
    best, best_i = None, np.inf
    for seed in range(5):
        km = KMeans(n_clusters=2, random_state=seed, n_init=1).fit(Xs)
        if km.inertia_ < best_i:
            best, best_i = km, km.inertia_
    centroids = best.cluster_centers_

    def team_of(feat: np.ndarray) -> str:
        fs = (feat - mean) / std
        return "A" if int(np.argmin(np.linalg.norm(centroids - fs, axis=1))) == 0 else "B"

    # 画图：每帧一行，画所有 pose 框（彩色=判色）+ tracker 框（白）
    rows = []
    a_total = b_total = 0
    for pf in per_frame:
        frame = pf["frame"].copy()
        H, W = frame.shape[:2]
        if (W, H) != (640, 360):
            sx, sy = 640 / W, 360 / H
            frame = cv2.resize(frame, (640, 360))
        else:
            sx = sy = 1.0
        # tracker 白框
        for tb in tracker_boxes(pf["fi"]):
            x1, y1, x2, y2 = (int(tb[0] * sx), int(tb[1] * sy), int(tb[2] * sx), int(tb[3] * sy))
            cv2.rectangle(frame, (x1, y1), (x2, y2), (255, 255, 255), 1)
        # pose 彩色框
        pose_n = 0
        for i, box in enumerate(pf["boxes"]):
            idx = pf["idx"][i]
            if idx < 0:
                continue
            feat = feats[idx]
            team = team_of(feat)
            color = COLOR_A if team == "A" else COLOR_B
            x1, y1, x2, y2 = (int(box[0] * sx), int(box[1] * sy), int(box[2] * sx), int(box[3] * sy))
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 3)
            cv2.rectangle(frame, (x1, max(y1 - 20, 0)), (x1 + 20, y1), color, -1)
            cv2.putText(frame, team, (x1 + 3, max(y1 - 5, 12)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
            pose_n += 1
            if team == "A":
                a_total += 1
            else:
                b_total += 1
        cv2.putText(frame, f"f{pf['fi']} pose={pose_n} tracker={len(tracker_boxes(pf['fi']))}", (8, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2, cv2.LINE_AA)
        rows.append(frame)

    out = np.vstack(rows)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(OUT), out, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
    print(f"wrote {OUT} A={a_total} B={b_total}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
