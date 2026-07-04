"""pose smoke：抽一帧跑 YOLOv8n-pose，画框+关键点+躯干四边形，看 720p 下关键点准不准。

Env:
    POSE_VIDEO   input video
    POSE_FRAME   frame idx to sample, default 50
    POSE_OUT     output png
    POSE_MODEL   yolov8n-pose default (auto-download)
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import cv2

VIDEO = Path(os.environ.get("POSE_VIDEO", "/tmp/hota_annot/cba_test3.mp4"))
FRAME = int(os.environ.get("POSE_FRAME", "50"))
OUT = Path(os.environ.get("POSE_OUT", "/tmp/hota_annot/pose_smoke.png"))
MODEL = os.environ.get("POSE_MODEL", "yolov8n-pose.pt")

# COCO keypoint 骨架连线（画出来直观）
SKELETON = [
    (5, 7), (7, 9), (6, 8), (8, 10),    # 手臂
    (5, 6),                              # 肩
    (5, 11), (6, 12), (11, 12),          # 躯干
    (11, 13), (13, 15), (12, 14), (14, 16),  # 腿
]
KP_NAMES = ["nose", "eye", "eye", "ear", "ear", "shldr", "shldr", "elbw", "elbw",
            "wrst", "wrst", "hip", "hip", "knee", "knee", "ankl", "ankl"]


def main() -> int:
    from ultralytics import YOLO
    cap = cv2.VideoCapture(str(VIDEO))
    if not cap.isOpened():
        print(f"open fail: {VIDEO}", file=sys.stderr); return 1
    cap.set(cv2.CAP_PROP_POS_FRAMES, FRAME)
    ok, frame = cap.read()
    cap.release()
    if not ok:
        print("read fail", file=sys.stderr); return 1
    model = YOLO(MODEL)
    res = model(frame, verbose=False)[0]
    n_person = 0
    if res.keypoints is not None and len(res.keypoints.xy) > 0:
        for kpts in res.keypoints.xy:
            n_person += 1
            for i, (x, y) in enumerate(kpts):
                if x == 0 and y == 0:
                    continue
                cv2.circle(frame, (int(x), int(y)), 3, (0, 255, 255), -1)
                cv2.putText(frame, KP_NAMES[i], (int(x) + 3, int(y) - 3),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.35, (0, 255, 255), 1)
            for a, b in SKELETON:
                xa, ya = kpts[a]; xb, yb = kpts[b]
                if xa == 0 or xb == 0:
                    continue
                cv2.line(frame, (int(xa), int(ya)), (int(xb), int(yb)), (0, 255, 0), 2)
            # 躯干四边形（左肩右肩右髋左髋）红粗线
            ls, rs, rhip, lhip = 5, 6, 12, 11
            quad = [(int(kpts[i][0]), int(kpts[i][1])) for i in (ls, rs, rhip, lhip)
                    if not (kpts[i][0] == 0 and kpts[i][1] == 0)]
            if len(quad) == 4:
                cv2.polylines(frame, [np(quad)], True, (0, 0, 255), 3)
    # 画 detection 框
    if res.boxes is not None:
        for b in res.boxes:
            x1, y1, x2, y2 = map(int, b.xyxy[0].tolist())
            cv2.rectangle(frame, (x1, y1), (x2, y2), (255, 0, 0), 1)
    cv2.imwrite(str(OUT), frame)
    print(f"wrote {OUT} persons={n_person}", flush=True)
    return 0


def np(quad):
    import numpy
    return numpy.array(quad, dtype=numpy.int32)


if __name__ == "__main__":
    sys.exit(main())
