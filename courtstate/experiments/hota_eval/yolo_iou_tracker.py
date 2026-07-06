"""yolo_iou_tracker —— YOLOm imgsz=1280 + 简易 IoU tracker，输出 MOT txt。
检测全但 id 可能漂（对比 SambaMOTR id 稳但漏检）。

Env:
    YIT_VIDEO   输入视频
    YIT_OUT     输出 MOT txt
    YIT_MODEL   默认 yolov8m-pose.pt（只用 box，不用 keypoint）
    YIT_DEVICE  默认 0
    YIT_CONF    默认 0.20
    YIT_IMGSZ   默认 1280
    YIT_IOU     关联 IoU 阈值，默认 0.3
    YIT_MAX_AGE 最大丢失帧数，默认 30
    YIT_BOTTOM_STRIP 底部裁剪，默认 75
    YIT_MIN_BOX_H 默认 80
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import cv2
import numpy as np

VIDEO = Path(os.environ.get("YIT_VIDEO", "/tmp/cba_test3.mp4"))
OUT = Path(os.environ.get("YIT_OUT", "/tmp/yolo_iou_tracks.txt"))
MODEL = os.environ.get("YIT_MODEL", "yolov8m-pose.pt")
DEVICE = os.environ.get("YIT_DEVICE", "0")
CONF = float(os.environ.get("YIT_CONF", "0.20"))
IMGSZ = int(os.environ.get("YIT_IMGSZ", "1280"))
IOU_THRESH = float(os.environ.get("YIT_IOU", "0.3"))
MAX_AGE = int(os.environ.get("YIT_MAX_AGE", "30"))
BOTTOM_STRIP = int(os.environ.get("YIT_BOTTOM_STRIP", "75"))
MIN_BOX_H = int(os.environ.get("YIT_MIN_BOX_H", "80"))


def box_iou(a, b) -> float:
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


class Track:
    def __init__(self, tid, box, frame):
        self.id = tid
        self.box = box
        self.last_frame = frame
        self.missed = 0


def main() -> int:
    from ultralytics import YOLO

    model = YOLO(MODEL)
    cap = cv2.VideoCapture(str(VIDEO))
    if not cap.isOpened():
        raise RuntimeError(f"cannot open {VIDEO}")

    tracks: list[Track] = []
    next_id = 0
    mot_lines: list[str] = []
    fi = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if BOTTOM_STRIP > 0:
            frame = frame[:frame.shape[0] - BOTTOM_STRIP]
        res = model(frame, verbose=False, conf=CONF, imgsz=IMGSZ, device=DEVICE)[0]
        dets = []
        if res.boxes is not None:
            for b in res.boxes.xyxy.cpu().numpy():
                x1, y1, x2, y2 = map(int, b.tolist())
                if y2 - y1 < MIN_BOX_H:
                    continue
                dets.append((x1, y1, x2, y2))

        # 关联：每个 det 找 IoU 最大的现存 track
        matched_dets = set()
        new_tracks_boxes = []
        for di, det in enumerate(dets):
            best_t, best_iou = None, IOU_THRESH
            for t in tracks:
                if t.missed > MAX_AGE:
                    continue
                score = box_iou(det, t.box)
                if score >= best_iou:
                    best_t, best_iou = t, score
            if best_t is not None:
                best_t.box = det
                best_t.last_frame = fi
                best_t.missed = 0
                matched_dets.add(di)
                x1, y1, x2, y2 = det
                mot_lines.append(f"{fi+1},{best_t.id},{x1},{y1},{x2-x1},{y2-y1},1,-1,-1,-1")
            else:
                new_tracks_boxes.append(det)

        # 未匹配 det 起新 track
        for det in new_tracks_boxes:
            t = Track(next_id, det, fi)
            tracks.append(t)
            x1, y1, x2, y2 = det
            mot_lines.append(f"{fi+1},{next_id},{x1},{y1},{x2-x1},{y2-y1},1,-1,-1,-1")
            next_id += 1

        # 未匹配 track 计 missed
        for t in tracks:
            if fi != t.last_frame and t.missed <= MAX_AGE:
                t.missed += 1

        fi += 1
        if fi % 100 == 0:
            active = sum(1 for t in tracks if t.missed == 0)
            print(f"  frame {fi} dets={len(dets)} active={active} total_ids={next_id}", flush=True)

    cap.release()
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text("\n".join(mot_lines))
    print(f"wrote {OUT} lines={len(mot_lines)} frames={fi} total_ids={next_id}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
