"""YOLO-pose 场地关键点标定 — 替代不稳定的 CourtDetector (Hough+RANSAC).

CourtDetector: H 中位抖动 10.3, 两球员场地距离 CV 256% (60%帧H算飞).
YOLO-pose 关键点: 单点 x 抖动大(35-198px), 但四点四边形形状稳(变异3-6%).
→ 关键点时序平滑后算 H, 场地坐标稳定.

Env:
  KP_VIDEO       input video
  KP_MODEL       YOLO-pose weights (best.pt)
  KP_USE         comma-separated keypoint indices to use for H, default 0,2,8,9
  KP_SMOOTH      temporal median window for keypoint smoothing, default 11
  KP_OUT         output H-per-frame jsonl (frame_idx, H3x3)
  KP_VERIFY      1 = run stability verification (two-player court distance CV)
"""
from __future__ import annotations

import json
import os
from collections import defaultdict, deque
from pathlib import Path

import cv2
import numpy as np

VIDEO = Path(os.environ.get("KP_VIDEO", "/tmp/test2.mp4"))
MODEL = Path(os.environ.get("KP_MODEL", "/tmp/court_kpt/train1/weights/best.pt"))
USE = [int(x) for x in os.environ.get("KP_USE", "0,2,8,9").split(",")]
SMOOTH = int(os.environ.get("KP_SMOOTH", "11"))
OUT = Path(os.environ.get("KP_OUT", "/tmp/kp_h.jsonl"))
VERIFY = os.environ.get("KP_VERIFY", "0") in ("1", "true", "True")

# 场地模板对应点 (单位: 模板像素). ponytail: 这些点的相对四边形稳定即可算H,
# 绝对模板值用任意自洽的矩形 (H会把帧四边形映射到这个矩形), 重点是"自洽+稳定".
# 升级路径: 从 reloc2 标注反推真实场地坐标使投影有物理意义(英尺).
TEMPLATE = np.array([[0.0, 0.0], [445.0, 0.0], [445.0, 336.0], [0.0, 336.0]],
                    dtype=np.float32)  # 与 USE 的 4 点一一对应


def project(H: np.ndarray, x: float, y: float) -> tuple[float, float]:
    p = H @ np.array([x, y, 1.0])
    return float(p[0] / p[2]), float(p[1] / p[2])


def main() -> None:
    from ultralytics import YOLO
    m = YOLO(str(MODEL))
    cap = cv2.VideoCapture(str(VIDEO))

    # pass 1: 收集每帧关键点
    raw_kpts: dict[int, np.ndarray] = {}  # frame_idx -> 4x2
    fi = 0
    while True:
        ok, fr = cap.read()
        if not ok:
            break
        r = m.predict(fr, conf=0.3, verbose=False)[0]
        if r.keypoints is not None and len(r.keypoints.xy) > 0:
            kpts = r.keypoints.xy[0].cpu().numpy()
            conf = r.keypoints.conf[0].cpu().numpy()
            if all(i < len(kpts) and conf[i] > 0.4 for i in USE):
                raw_kpts[fi] = np.array([kpts[i] for i in USE], dtype=np.float32)
        fi += 1

    # pass 2: 时序中值平滑 (窗口内 median, 抗单帧飞点)
    frames = sorted(raw_kpts)
    smoothed: dict[int, np.ndarray] = {}
    half = SMOOTH // 2
    for idx, f0 in enumerate(frames):
        window = frames[max(0, idx - half): idx + half + 1]
        pts = np.array([raw_kpts[w] for w in window if w in raw_kpts])
        smoothed[f0] = np.median(pts, axis=0)

    # pass 3: 算每帧 H + 写出
    cap.release()
    with OUT.open("w") as f:
        for f0 in frames:
            src = smoothed[f0]
            H, _ = cv2.findHomography(src, TEMPLATE)
            if H is not None:
                f.write(json.dumps({"frame_idx": f0, "H": H.flatten().tolist()}) + "\n")
    print(f"wrote H for {len(frames)} frames -> {OUT}", flush=True)

    if VERIFY:
        verify_stability(smoothed)


def verify_stability(smoothed: dict[int, np.ndarray]) -> None:
    """对比 CourtDetector: 两球员场地距离 CV 应 <20% (CD 256%)."""
    tracks = defaultdict(dict)
    tp = os.environ.get("KP_TRACKS", "/tmp/ab_reid_exp2/tracks.jsonl")
    for line in open(tp):
        r = json.loads(line)
        if r["cls"] == "player" and r["obj_id"] in (3, 4):
            tracks[r["frame_idx"]][r["obj_id"]] = r
    frames = sorted(set(smoothed) & {fi for fi in tracks if 3 in tracks[fi] and 4 in tracks[fi]})
    dists = []
    for f0 in frames:
        src = smoothed[f0]
        H, _ = cv2.findHomography(src, TEMPLATE)
        if H is None:
            continue
        a, b = tracks[f0][3], tracks[f0][4]
        ax, ay = project(H, a["cx"], a["cy"])
        bx, by = project(H, b["cx"], b["cy"])
        dists.append(np.hypot(ax - bx, ay - by))
    dists = np.array(dists)
    print(f"=== 稳定性验证 (CourtDetector: CV 256%) ===")
    print(f"样本 {len(dists)}, 距离均值 {dists.mean():.0f}, CV {dists.std()/dists.mean()*100:.0f}%")
    print("→ CV<20%=场地约束可行; 否则仍不稳")


if __name__ == "__main__":
    main()
