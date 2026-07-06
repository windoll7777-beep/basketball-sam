"""pose_region_smoke —— 用 pose 关键点采样躯干/手臂/下半身 HSV，验证裁判判据。

裁判判据：躯干暗(val<X) 且 手臂亮(val>Y)（白短袖）
球员判据：躯干 sat 高（彩色球衣），手臂 ≈ 躯干
场外/教练：court mask 剔，剩下的非球员非裁判先不细分

Env:
    PRS_VIDEO   默认 cba_test3.mp4
    PRS_FRAMES  默认 "100,150,200,250,300"
    PRS_OUT     默认 /tmp/hota_annot/pose_region_smoke.jpg
    PRS_CONF    默认 0.20
    PRS_IMGSZ   默认 1280
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import cv2
import numpy as np

VIDEO = Path(os.environ.get("PRS_VIDEO", "/tmp/hota_annot/cba_test3.mp4"))
FRAMES = [int(x) for x in os.environ.get("PRS_FRAMES", "100,150,200,250,300").split(",") if x]
OUT = Path(os.environ.get("PRS_OUT", "/tmp/hota_annot/pose_region_smoke.jpg"))
MODEL = os.environ.get("PRS_MODEL", "yolov8m-pose.pt")
CONF = float(os.environ.get("PRS_CONF", "0.20"))
IMGSZ = int(os.environ.get("PRS_IMGSZ", "1280"))
MIN_BOX_H = int(os.environ.get("PRS_MIN_BOX_H", "80"))
REF_TORSO_VAL = float(os.environ.get("PRS_REF_TORSO_VAL", "60"))  # 躯干 val<60 = 条纹衫
REF_LOWER_VAL = float(os.environ.get("PRS_REF_LOWER_VAL", "50"))  # 下半身 val<50 = 黑长裤


def region_crop(frame: np.ndarray, kpts: np.ndarray, region: str) -> np.ndarray | None:
    """用关键点切区域 crop。
    torso: 肩(5,6)-髋(11,12) 之间，x 收窄 20%
    arm_l/arm_r: 肘(13,15)/肘(14,16) 中点周围
    lower: 髋(11,12)-膝(13,14)
    """
    h, w = frame.shape[:2]
    by_idx = {
        "torso": [5, 6, 11, 12],
        "lower": [11, 12, 13, 14],
        "arm_l": [13, 15],  # 左肘到左腕（YOLO 11=左肩 13=左肘 15=左腕）
        "arm_r": [14, 16],
    }
    idxs = by_idx.get(region)
    if not idxs:
        return None
    pts = [kpts[i] for i in idxs]
    valid = [p for p in pts if not (p[0] == 0 and p[1] == 0)]
    if len(valid) < 2:
        return None
    xs = [p[0] for p in valid]; ys = [p[1] for p in valid]
    pad = 4
    if region == "torso":
        # 收窄宽度避开手臂
        cx = (min(xs) + max(xs)) / 2
        half_w = (max(xs) - min(xs)) / 2 * 0.6
        x1 = int(max(0, cx - half_w - pad)); x2 = int(min(w, cx + half_w + pad))
    else:
        x1 = int(max(0, min(xs) - pad)); x2 = int(min(w, max(xs) + pad))
    y1 = int(max(0, min(ys) - pad)); y2 = int(min(h, max(ys) + pad))
    if x2 - x1 < 4 or y2 - y1 < 4:
        return None
    return frame[y1:y2, x1:x2]


def hsv_val_sat(crop: np.ndarray) -> tuple[float, float, float]:
    """(hue, sat, val) 均值。"""
    if crop is None or crop.size == 0:
        return -1, -1, -1
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    sat = hsv[:, :, 1].astype(np.float32)
    cf = sat > 40
    hue = float(hsv[:, :, 0].astype(np.float32)[cf].mean()) if cf.any() else 0.0
    return hue, float(sat.mean()), float(hsv[:, :, 2].astype(np.float32).mean())


def classify(torso: tuple, lower_val: float) -> str:
    """裁判 = 躯干暗(条纹衫) OR 下半身暗(黑长裤)。
    torso: (hue, sat, val); lower_val: 下半身 val 均值。
    """
    _, _, tv = torso
    if tv < 0 and lower_val < 0:
        return "?"
    # 躯干暗 = 条纹衫黑色主导；下半身暗 = 黑长裤
    if (0 <= tv < REF_TORSO_VAL) or (0 <= lower_val < REF_LOWER_VAL):
        return "REF"
    return "PLAYER"


def draw_label(img, label, x1, y1, color):
    cv2.rectangle(img, (x1, y1), (x1 + 90, y1), color, -1)
    cv2.putText(img, label, (x1 + 4, y1 - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 2, cv2.LINE_AA)


def main() -> int:
    from ultralytics import YOLO
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    try:
        from courtstate.consumers.court_detector import CourtDetector
        cd = CourtDetector()
    except Exception as e:
        print(f"warn: court_detector unavailable ({e})", flush=True)
        cd = None

    m = YOLO(MODEL)
    cap = cv2.VideoCapture(str(VIDEO))
    rows = []
    counts = {"REF": 0, "PLAYER": 0, "?": 0}
    for fi in FRAMES:
        cap.set(cv2.CAP_PROP_POS_FRAMES, fi)
        ok, frame = cap.read()
        if not ok:
            continue
        court_roi = cd._wood_roi(cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)) if cd else None
        res = m(frame, verbose=False, conf=CONF, imgsz=IMGSZ)[0]
        out = frame.copy()
        if res.boxes is None or res.keypoints is None:
            continue
        H, W = frame.shape[:2]
        bs = res.boxes.xyxy.cpu().numpy()
        ks = res.keypoints.xy.cpu().numpy()
        for b, k in zip(bs, ks):
            x1, y1, x2, y2 = map(int, b.tolist())
            if y2 - y1 < MIN_BOX_H:
                continue
            if court_roi is not None:
                cx, fy = (x1 + x2) // 2, y2
                if 0 <= fy < H and 0 <= cx < W and not court_roi[fy, cx]:
                    continue
            torso = hsv_val_sat(region_crop(frame, k, "torso"))
            lower_val = hsv_val_sat(region_crop(frame, k, "lower"))[2]
            cls = classify(torso, lower_val)
            counts[cls] = counts.get(cls, 0) + 1
            color = {"REF": (0, 255, 255), "PLAYER": (0, 255, 0), "?": (128, 128, 128)}.get(cls, (255, 255, 255))
            cv2.rectangle(out, (x1, y1), (x2, y2), color, 3)
            draw_label(out, cls, x1, max(y1 - 22, 0), color)
            info = f"t={int(torso[2])} l={int(lower_val)}"
            cv2.putText(out, info, (x1, y2 + 14), cv2.FONT_HERSHEY_SIMPLEX, 0.4, color, 1, cv2.LINE_AA)
        cv2.putText(out, f"f{fi}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 3, cv2.LINE_AA)
        rows.append(out)
    cap.release()
    if not rows:
        print("no frames", flush=True)
        return 1
    out = np.vstack(rows)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(OUT), out, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
    print(f"wrote {OUT} counts={counts}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
