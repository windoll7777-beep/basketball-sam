"""fuse_samba_yolo —— SambaMOTR (id 稳但漏检) + YOLOm1280 (检测全但 id 碎) 融合。
Samba id 优先；YOLO 多出的框 IoU 关联最近 Samba id，否则起新 id。

Env:
    FSY_SAMBA    samba tracks_mot.txt
    FSY_YOLO     yolo tracks.txt
    FSY_VIDEO    原视频
    FSY_OUT      融合后 MOT txt
    FSY_REVIEW   渲染 review mp4
    FSY_IOU      IoU 阈值，默认 0.3
    FSY_BOTTOM_STRIP 默认 75
"""
from __future__ import annotations

import os
import sys
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

SAMBA = Path(os.environ.get("FSY_SAMBA", "/tmp/yolo_iou_tracks.txt"))  # 占位，实际默认见下
YOLO = Path(os.environ.get("FSY_YOLO", "/tmp/yolo_iou_tracks.txt"))
VIDEO = Path(os.environ.get("FSY_VIDEO", "/tmp/cba_test3.mp4"))
OUT = Path(os.environ.get("FSY_OUT", "/tmp/fused_tracks.txt"))
REVIEW = Path(os.environ.get("FSY_REVIEW", "/tmp/fused_review.mp4"))
IOU_THRESH = float(os.environ.get("FSY_IOU", "0.3"))
BOTTOM_STRIP = int(os.environ.get("FSY_BOTTOM_STRIP", "75"))

COLORS = [
    (0, 0, 255), (255, 0, 0), (0, 255, 0), (0, 255, 255), (255, 0, 255),
    (255, 255, 0), (128, 0, 255), (0, 128, 255), (255, 128, 0), (128, 255, 0),
]


def load_mot(path: Path) -> dict[int, list[tuple[int, int, int, int, int]]]:
    """frame -> [(id, x, y, w, h)]"""
    out: dict[int, list] = defaultdict(list)
    if not path.exists():
        return out
    for line in path.read_text().splitlines():
        parts = line.strip().split(",")
        if len(parts) < 6:
            continue
        f = int(parts[0])
        tid = int(parts[1])
        x, y, w, h = float(parts[2]), float(parts[3]), float(parts[4]), float(parts[5])
        out[f].append((tid, int(x), int(y), int(x + w), int(y + h)))
    return out


def iou(a, b) -> float:
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    iw, ih = max(0, ix2 - ix1), max(0, iy2 - iy1)
    inter = iw * ih
    if inter == 0:
        return 0.0
    aa = (a[2] - a[0]) * (a[3] - a[1])
    ab = (b[2] - b[0]) * (b[3] - b[1])
    return inter / max(1, aa + ab - inter)


def main() -> int:
    samba = load_mot(Path(os.environ.get("FSY_SAMBA", "/tmp/samba_tracks.txt")))
    yolo = load_mot(YOLO)
    if not samba and not yolo:
        raise RuntimeError("no tracks loaded")

    # 融合：每帧 Samba 框优先，YOLO 未匹配框做 IoU tracking（跨帧复用 new_id）
    all_frames = sorted(set(samba.keys()) | set(yolo.keys()))
    next_new_id = 10000  # YOLO 新 id 起点，避开 Samba id
    fused: list[tuple[int, int, int, int, int, int]] = []
    # YOLO 新 track 池：track_id -> (last_frame, last_box)
    yolo_tracks: dict[int, tuple[int, tuple]] = {}
    MAX_AGE = 30

    for f in all_frames:
        samba_boxes = samba.get(f, [])
        yolo_boxes = yolo.get(f, [])
        # 标记哪些 Samba 框被 YOLO 匹配上了（避免重复输出）
        matched_samba_idx = set()
        keep_yolo = []
        for yb in yolo_boxes:
            ybox = tuple(yb[1:])
            best_sid, best_iou, best_si = None, IOU_THRESH, -1
            for si, sb in enumerate(samba_boxes):
                sbox = tuple(sb[1:])
                score = iou(ybox, sbox)
                if score >= best_iou:
                    best_sid, best_iou, best_si = sb[0], score, si
            if best_sid is not None:
                fused.append((f, best_sid, *ybox))
                matched_samba_idx.add(best_si)
            else:
                keep_yolo.append(ybox)
        # 未匹配 YOLO 框：找上一帧最近 YOLO track（IoU tracking）
        used_track_ids = set()
        for ybox in keep_yolo:
            best_tid, best_iou = None, IOU_THRESH
            for tid, (lf, lbox) in yolo_tracks.items():
                if tid in used_track_ids or f - lf > MAX_AGE:
                    continue
                score = iou(ybox, lbox)
                if score >= best_iou:
                    best_tid, best_iou = tid, score
            if best_tid is None:
                best_tid = next_new_id
                next_new_id += 1
            yolo_tracks[best_tid] = (f, ybox)
            used_track_ids.add(best_tid)
            fused.append((f, best_tid, *ybox))
        # 只保留未被 YOLO 匹配的 Samba 框（YOLO 漏检但 Samba 看到的）
        for si, sb in enumerate(samba_boxes):
            if si in matched_samba_idx:
                continue
            sbox = tuple(sb[1:])
            fused.append((f, sb[0], *sbox))
        # 清理过期 YOLO tracks
        yolo_tracks = {tid: v for tid, v in yolo_tracks.items() if f - v[0] <= MAX_AGE}

    OUT.write_text("\n".join(
        f"{f},{tid},{x1},{y1},{x2-x1},{y2-y1},1,-1,-1,-1" for f, tid, x1, y1, x2, y2 in fused
    ))
    samba_ids = len({tid for f, tid, *_ in fused if tid < 10000})
    yolo_new = len({tid for f, tid, *_ in fused if tid >= 10000})
    print(f"wrote {OUT} lines={len(fused)} samba_ids={samba_ids} yolo_new_tracks={yolo_new}", flush=True)

    # 渲染 review
    cap = cv2.VideoCapture(str(VIDEO))
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) - BOTTOM_STRIP
    REVIEW.parent.mkdir(parents=True, exist_ok=True)
    vw = cv2.VideoWriter(str(REVIEW), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))
    by_frame: dict[int, dict[int, tuple]] = defaultdict(dict)
    for f, tid, x1, y1, x2, y2 in fused:
        by_frame[f][tid] = (x1, y1, x2, y2)  # 同 id 取最后一个框
    for fi in range(1, max(all_frames) + 1):
        ok, frame = cap.read()
        if not ok:
            break
        if BOTTOM_STRIP > 0:
            frame = frame[:frame.shape[0] - BOTTOM_STRIP]
        for tid, (x1, y1, x2, y2) in by_frame.get(fi, {}).items():
            c = COLORS[abs(tid) % len(COLORS)]
            cv2.rectangle(frame, (x1, y1), (x2, y2), c, 3)
            cv2.rectangle(frame, (x1, max(y1 - 24, 0)), (x1 + 70, y1), c, -1)
            label = f"S{tid}" if tid < 10000 else f"Y{tid-10000}"
            cv2.putText(frame, label, (x1 + 4, max(y1 - 7, 12)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2, cv2.LINE_AA)
        vw.write(frame)
    vw.release()
    cap.release()
    print(f"wrote {REVIEW}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
