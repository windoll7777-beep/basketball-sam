"""pose_feature_extract —— YOLOv8-pose 关节活动特征抽取。

输入 tracks（jsonl 或 tracks_window.json）+ 视频，对每个 tracker 框匹配 pose，
抽 9 个角度 + torso crop 颜色向量 + pose_quality，输出 tracks_pose.jsonl。

本脚本只产特征，不消费、不改主 tracks。坐标投影另 task。

Env:
    PFE_VIDEO      输入视频
    PFE_TRACKS     tracks 文件（.jsonl 或 tracks_window.json）
    PFE_OUT        输出 tracks_pose.jsonl
    PFE_MODEL      yolov8n-pose.pt
    PFE_IOU        tracker 框↔pose 框匹配阈值，默认 0.15
    PFE_KPCONF     关键点 conf 阈值（<此值视为缺失），默认 0.30
    PFE_DEVICE     推理设备，默认空(自动)，可设 0/cpu
    PFE_SMALL      小目标框短边阈值，<此值则 crop×2 放大单独跑 pose，默认 120（0=关）
    PFE_SELFTEST=1 self-check
    PFE_REVIEW    非空=输出 review mp4 路径，画骨架+关节角度标注（仅验看，不默认开）
"""
from __future__ import annotations

import json
import os
import sys
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

# COCO 骨架连线（画 review 用）
SKELETON = [
    (5, 7), (7, 9), (6, 8), (8, 10),   # 手臂
    (5, 6), (5, 11), (6, 12), (11, 12),  # 肩+躯干
    (11, 13), (13, 15), (12, 14), (14, 16),  # 腿
]

VIDEO = Path(os.environ.get("PFE_VIDEO", ""))
TRACKS = Path(os.environ.get("PFE_TRACKS", ""))
OUT = Path(os.environ.get("PFE_OUT", ""))
MODEL = os.environ.get("PFE_MODEL", "yolov8n-pose.pt")
IOU_THRESH = float(os.environ.get("PFE_IOU", "0.15"))
KPCONF = float(os.environ.get("PFE_KPCONF", "0.30"))
DEVICE = os.environ.get("PFE_DEVICE", "")  # 空=ultralytics 自动
SMALL_EDGE = int(os.environ.get("PFE_SMALL", "120"))  # 框短边<此值视为小目标，0=关
SELFTEST = os.environ.get("PFE_SELFTEST", "0") in {"1", "true", "True"}
REVIEW = Path(os.environ.get("PFE_REVIEW", "")) if os.environ.get("PFE_REVIEW") else None

# COCO 17 关键点索引：5/6 肩, 7/8 肘, 9/10 腕, 11/12 髋, 13/14 膝, 15/16 踝
# 左右约定：偶数为左（5左肩 7左肘 9左腕 11左髋 13左膝 15左踝），奇数为右


@dataclass(frozen=True)
class Row:
    video_frame: int
    obj_id: int
    box: tuple[int, int, int, int]


def box_iou(a: tuple[int, int, int, int], b: tuple[int, int, int, int]) -> float:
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


def best_pose_match(
    box: tuple[int, int, int, int],
    pose_boxes: list[tuple[int, int, int, int]],
    pose_kpts: list[np.ndarray],
    iou_thresh: float,
) -> np.ndarray | None:
    best_i, best = -1, 0.0
    for i, pbox in enumerate(pose_boxes):
        s = box_iou(box, pbox)
        if s > best:
            best_i, best = i, s
    return pose_kpts[best_i] if best_i >= 0 and best >= iou_thresh else None


def small_target_kpts(
    model, frame: np.ndarray, bbox: tuple[int, int, int, int], device: str
) -> tuple[np.ndarray | None, float]:
    """小目标：crop 框外扩 1.5× 单独跑 pose，kpts 坐标映射回原图。

    返回 (kpts_xy(17,2) 或 None, match_iou)。kpts conf 丢弃（质量靠 pose_quality 本身的非0点数）。
    """
    x1, y1, x2, y2 = bbox
    bw, bh = x2 - x1, y2 - y1
    pad_w, pad_h = int(bw * 0.25), int(bh * 0.25)
    h, w = frame.shape[:2]
    cx1, cy1 = max(0, x1 - pad_w), max(0, y1 - pad_h)
    cx2, cy2 = min(w, x2 + pad_w), min(h, y2 + pad_h)
    crop = frame[cy1:cy2, cx1:cx2]
    if crop.size == 0 or (cx2 - cx1) < 8 or (cy2 - cy1) < 8:
        return None, 0.0
    res = model(crop, verbose=False, device=device or None)[0]
    if res.boxes is None or res.keypoints is None or len(res.boxes.xyxy) == 0:
        return None, 0.0
    # crop 内选与 bbox（映射到 crop 坐标）IoU 最大的 pose
    crop_box = (x1 - cx1, y1 - cy1, x2 - cx1, y2 - cy1)
    pose_boxes = [tuple(map(int, b.tolist())) for b in res.boxes.xyxy.cpu().numpy()]
    best_i, best = -1, 0.0
    for i, pbox in enumerate(pose_boxes):
        s = box_iou(crop_box, pbox)
        if s > best:
            best_i, best = i, s
    if best_i < 0 or best < 0.1:
        return None, best
    kpts = res.keypoints.xy.cpu().numpy()[best_i]  # (17,2) crop 坐标
    # 映射回原图
    mapped = kpts.copy()
    mapped[:, 0] += cx1
    mapped[:, 1] += cy1
    return mapped, best


def read_frame(cap: cv2.VideoCapture, frame_idx: int) -> np.ndarray:
    cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
    ok, frame = cap.read()
    if not ok:
        raise RuntimeError(f"cannot read frame {frame_idx}")
    return frame


def pose_for_frame(model, frame: np.ndarray, device: str = "") -> tuple[list[tuple[int, int, int, int]], list[np.ndarray]]:
    res = model(frame, verbose=False, device=device or None)[0]
    if res.boxes is None or res.keypoints is None:
        return [], []
    boxes = [tuple(map(int, b.tolist())) for b in res.boxes.xyxy.cpu().numpy()]
    kpts = [k for k in res.keypoints.xy.cpu().numpy()]
    return boxes, kpts


def load_rows(path: Path) -> tuple[list[Row], bool]:
    """返回 (rows, is_clip_json)。

    .jsonl：每行一条 TrackRecord；.json：tracks_window.json 的 frames[].rows[]。
    clip json 的 frame_idx 已是视频帧号（或 clip_frame，由调用方按 cap 帧数判断）。
    """
    if path.suffix == ".jsonl":
        rows: list[Row] = []
        for line in path.open():
            line = line.strip()
            if not line:
                continue
            d = json.loads(line)
            rows.append(
                Row(
                    video_frame=int(d["frame_idx"]),
                    obj_id=int(d["obj_id"]),
                    box=(int(d["x1"]), int(d["y1"]), int(d["x2"]), int(d["y2"])),
                )
            )
        return rows, False
    data = json.load(path.open())
    start = int(data.get("start_frame", 0))
    rows: list[Row] = []
    for fr in data["frames"]:
        # clip json 的 frame_idx 可能是绝对帧号；若无 clip_frame 则按 start 偏移
        vframe = int(fr["frame_idx"])
        for r in fr.get("rows", []):
            rows.append(
                Row(
                    video_frame=vframe,
                    obj_id=int(r["obj_id"]),
                    box=(int(r["x1"]), int(r["y1"]), int(r["x2"]), int(r["y2"])),
                )
            )
    return rows, True


def _kp(kpts: np.ndarray, idx: int) -> tuple[float, float] | None:
    """取关键点；0,0 或 conf 不足视为缺失。kpts 形状 (17,2) 或 (17,3)。"""
    if kpts is None or idx >= len(kpts):
        return None
    x, y = float(kpts[idx][0]), float(kpts[idx][1])
    if x == 0.0 and y == 0.0:
        return None
    if kpts.shape[1] >= 3 and float(kpts[idx][2]) < KPCONF:
        return None
    return (x, y)


def _kp_list(kpts: np.ndarray | None, idx: int) -> list[float] | None:
    """关键点坐标 [x,y] 或 None（json 友好）。"""
    p = _kp(kpts, idx)
    return [round(p[0], 2), round(p[1], 2)] if p is not None else None


def _angle3(a, b, c) -> float | None:
    """b 为顶点的三点夹角，单位度。任一点缺失返回 None。"""
    if a is None or b is None or c is None:
        return None
    ba = np.array([a[0] - b[0], a[1] - b[1]])
    bc = np.array([c[0] - b[0], c[1] - b[1]])
    nb, nc = np.linalg.norm(ba), np.linalg.norm(bc)
    if nb < 1e-6 or nc < 1e-6:
        return None
    cos = float(np.clip(np.dot(ba, bc) / (nb * nc), -1.0, 1.0))
    return float(np.degrees(np.arccos(cos)))


def _vec_angle(v) -> float | None:
    """向量角度，图像系（y 向下），0°=正下方，顺时针递增，[0,360)。"""
    if v is None or (abs(v[0]) < 1e-6 and abs(v[1]) < 1e-6):
        return None
    # atan2(x, y)：y 正向下时，正下方为 0，顺时针为正
    return float((np.degrees(np.arctan2(v[0], v[1])) + 360.0) % 360.0)


def _vec_between(p_from, p_to):
    if p_from is None or p_to is None:
        return None
    return (p_to[0] - p_from[0], p_to[1] - p_from[1])


def _angle_between_lines(v1, v2) -> float | None:
    """两向量夹角，[0,180]。"""
    if v1 is None or v2 is None:
        return None
    a, b = np.array(v1), np.array(v2)
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    if na < 1e-6 or nb < 1e-6:
        return None
    cos = float(np.clip(np.dot(a, b) / (na * nb), -1.0, 1.0))
    return float(np.degrees(np.arccos(cos)))


def torso_crop_feature(frame: np.ndarray, kpts: np.ndarray | None, bbox: tuple[int, int, int, int]) -> list[float]:
    """肩-髋四点 crop 的 HSV+LAB 6 维；pose 缺失则按 bbox 比例 fallback。"""
    h, w = frame.shape[:2]
    if kpts is not None:
        pts = [_kp(kpts, i) for i in (5, 6, 12, 11)]
        valid = [p for p in pts if p is not None]
        if len(valid) >= 3:
            xs = [p[0] for p in valid]
            ys = [p[1] for p in valid]
            x1, x2 = int(max(0, min(xs) - 5)), int(min(w, max(xs) + 5))
            y1, y2 = int(max(0, min(ys) - 5)), int(min(h, max(ys) + 5))
            if x2 - x1 >= 4 and y2 - y1 >= 4:
                return _hsv_lab(frame[y1:y2, x1:x2])
    bx1, by1, bx2, by2 = bbox
    ty1 = int(by1 + 0.15 * (by2 - by1))
    ty2 = int(by1 + 0.60 * (by2 - by1))
    tx1 = int(bx1 + 0.32 * (bx2 - bx1))
    tx2 = int(bx1 + 0.68 * (bx2 - bx1))
    crop = frame[ty1:ty2, tx1:tx2]
    return _hsv_lab(crop) if crop.size else [0.0] * 6


def _hsv_lab(crop: np.ndarray) -> list[float]:
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    lab = cv2.cvtColor(crop, cv2.COLOR_BGR2LAB)
    sat = hsv[:, :, 1].astype(np.float32)
    colourful = sat > 40
    hue_mean = float(hsv[:, :, 0].astype(np.float32)[colourful].mean()) if colourful.any() else 0.0
    return [
        hue_mean,
        float(sat.mean()),
        float(hsv[:, :, 2].astype(np.float32).mean()),
        float(lab[:, :, 0].mean()),
        float(lab[:, :, 1].mean()),
        float(lab[:, :, 2].mean()),
    ]


def pose_quality(kpts: np.ndarray | None) -> float:
    if kpts is None:
        return 0.0
    n = 0
    for i in range(17):
        if _kp(kpts, i) is not None:
            n += 1
    return round(n / 17.0, 4)


def extract_features(kpts: np.ndarray | None) -> dict:
    """抽 9 角度 + pose_quality。缺点的角度为 None。"""
    if kpts is None:
        return {
            "elbow_l": None, "elbow_r": None, "knee_l": None, "knee_r": None,
            "torso_orient": None,
            "torso_upperarm_l": None, "torso_upperarm_r": None,
            "torso_thigh_l": None, "torso_thigh_r": None,
            "pose_quality": 0.0,
            "keypoints": [None] * 17,
        }
    sh_l, sh_r = _kp(kpts, 5), _kp(kpts, 6)
    el_l, el_r = _kp(kpts, 7), _kp(kpts, 8)
    wr_l, wr_r = _kp(kpts, 9), _kp(kpts, 10)
    hip_l, hip_r = _kp(kpts, 11), _kp(kpts, 12)
    kn_l, kn_r = _kp(kpts, 13), _kp(kpts, 14)
    an_l, an_r = _kp(kpts, 15), _kp(kpts, 16)

    # 四肢关节角（顶点在中间）
    elbow_l = _angle3(sh_l, el_l, wr_l)
    elbow_r = _angle3(sh_r, el_r, wr_r)
    knee_l = _angle3(hip_l, kn_l, an_l)
    knee_r = _angle3(hip_r, kn_r, an_r)

    # 躯干朝向角：肩中点→髋中点
    sh_mid = ((sh_l[0] + sh_r[0]) / 2, (sh_l[1] + sh_r[1]) / 2) if (sh_l and sh_r) else (sh_l or sh_r)
    hip_mid = ((hip_l[0] + hip_r[0]) / 2, (hip_l[1] + hip_r[1]) / 2) if (hip_l and hip_r) else (hip_l or hip_r)
    torso_vec = _vec_between(sh_mid, hip_mid)
    torso_orient = _vec_angle(torso_vec)

    # 躯干-肢体夹角：躯干中线 vs 上臂/大腿
    upperarm_l = _vec_between(sh_l, el_l)
    upperarm_r = _vec_between(sh_r, el_r)
    thigh_l = _vec_between(hip_l, kn_l)
    thigh_r = _vec_between(hip_r, kn_r)
    torso_upperarm_l = _angle_between_lines(torso_vec, upperarm_l)
    torso_upperarm_r = _angle_between_lines(torso_vec, upperarm_r)
    torso_thigh_l = _angle_between_lines(torso_vec, thigh_l)
    torso_thigh_r = _angle_between_lines(torso_vec, thigh_r)

    return {
        "elbow_l": elbow_l, "elbow_r": elbow_r, "knee_l": knee_l, "knee_r": knee_r,
        "torso_orient": torso_orient,
        "torso_upperarm_l": torso_upperarm_l, "torso_upperarm_r": torso_upperarm_r,
        "torso_thigh_l": torso_thigh_l, "torso_thigh_r": torso_thigh_r,
        "pose_quality": pose_quality(kpts),
        "keypoints": [_kp_list(kpts, i) for i in range(17)],  # 每点 [x,y] 或 null
    }


def draw_review(
    frame: np.ndarray,
    row: Row,
    kpts: np.ndarray | None,
    feats: dict,
) -> None:
    """画骨架 + 关节角标注到 frame（原地改）。"""
    if kpts is None:
        x1, y1, x2, y2 = row.box
        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 0, 255), 2)
        cv2.putText(frame, f"id{row.obj_id} no-pose", (x1, max(y1 - 6, 12)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1, cv2.LINE_AA)
        return
    pts = [_kp(kpts, i) for i in range(17)]
    for a, b in SKELETON:
        pa, pb = pts[a], pts[b]
        if pa is None or pb is None:
            continue
        cv2.line(frame, (int(pa[0]), int(pa[1])), (int(pb[0]), int(pb[1])), (0, 255, 0), 2)
    for p in pts:
        if p is not None:
            cv2.circle(frame, (int(p[0]), int(p[1])), 3, (0, 255, 255), -1)
    x1, y1, _, _ = row.box
    q = feats["pose_quality"]
    el = feats["elbow_l"] if feats["elbow_l"] is not None else -1
    kl = feats["knee_l"] if feats["knee_l"] is not None else -1
    cv2.putText(frame, f"id{row.obj_id} q={q:.2f} el={el:.0f} kl={kl:.0f}",
                (x1, max(y1 - 6, 12)), cv2.FONT_HERSHEY_SIMPLEX, 0.45,
                (255, 255, 255), 1, cv2.LINE_AA)


def _self_check() -> None:
    # IoU
    assert abs(box_iou((0, 0, 10, 10), (5, 5, 15, 15)) - 25 / 175) < 1e-9
    # 三点夹角：直角
    assert abs(_angle3((1, 0), (0, 0), (0, 1)) - 90.0) < 1e-6
    # 三点夹角：共线 180
    assert abs(_angle3((1, 0), (0, 0), (-1, 0)) - 180.0) < 1e-6
    # 缺点返回 None
    assert _angle3(None, (0, 0), (1, 0)) is None
    # 躯干朝向：肩在上髋在下，向量 (0, +y)，应 0°（正下方）
    kpts = np.zeros((17, 3))
    kpts[5] = [10, 0, 1.0]; kpts[6] = [20, 0, 1.0]   # 肩
    kpts[11] = [10, 40, 1.0]; kpts[12] = [20, 40, 1.0]  # 髋
    feats = extract_features(kpts)
    assert abs(feats["torso_orient"] - 0.0) < 1e-6, feats["torso_orient"]
    assert feats["pose_quality"] == round(4 / 17, 4)
    # 肘关节：肩(10,0) 肘(10,20) 腕(10,40) 共线 180
    kpts[7] = [10, 20, 1.0]; kpts[9] = [10, 40, 1.0]
    feats2 = extract_features(kpts)
    assert abs(feats2["elbow_l"] - 180.0) < 1e-6, feats2["elbow_l"]
    # None kpts 全 None
    f0 = extract_features(None)
    assert all(f0[k] is None for k in ("elbow_l", "torso_orient", "torso_thigh_r"))
    print("self-check passed", flush=True)


def main() -> int:
    if SELFTEST:
        _self_check()
        return 0
    if not VIDEO or not TRACKS or not OUT:
        print("set PFE_VIDEO / PFE_TRACKS / PFE_OUT", file=sys.stderr)
        return 2

    from ultralytics import YOLO

    cap = cv2.VideoCapture(str(VIDEO))
    if not cap.isOpened():
        raise RuntimeError(f"cannot open {VIDEO}")
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    rows, is_clip = load_rows(TRACKS)
    if not rows:
        raise RuntimeError("no rows loaded")

    # clip json 的 frame_idx 可能是 clip_frame（从 0 起）；若超出视频帧数则按 clip 偏移
    if is_clip and total_frames and max(r.video_frame for r in rows) >= total_frames:
        start = json.load(TRACKS.open()).get("start_frame", 0)
        rows = [Row(r.video_frame - start, r.obj_id, r.box) for r in rows]

    model = YOLO(MODEL)
    by_frame: dict[int, list[int]] = defaultdict(list)
    for i, row in enumerate(rows):
        by_frame[row.video_frame].append(i)

    OUT.parent.mkdir(parents=True, exist_ok=True)
    vw = None
    if REVIEW:
        REVIEW.parent.mkdir(parents=True, exist_ok=True)
        fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        vw = cv2.VideoWriter(str(REVIEW), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))
    pose_hit = 0
    small_hit = 0
    n_written = 0
    with OUT.open("w", encoding="utf-8") as f:
        for n, frame_idx in enumerate(sorted(by_frame)):
            frame = read_frame(cap, frame_idx)
            pose_boxes, pose_kpts = pose_for_frame(model, frame, DEVICE)
            for i in by_frame[frame_idx]:
                row = rows[i]
                kpts = best_pose_match(row.box, pose_boxes, pose_kpts, IOU_THRESH)
                src = "full"
                if kpts is None and SMALL_EDGE > 0:
                    bw, bh = row.box[2] - row.box[0], row.box[3] - row.box[1]
                    if min(bw, bh) < SMALL_EDGE:
                        sk, _ = small_target_kpts(model, frame, row.box, DEVICE)
                        if sk is not None:
                            kpts = sk
                            src = "small"
                if kpts is not None:
                    pose_hit += 1
                    if src == "small":
                        small_hit += 1
                feats = extract_features(kpts)
                feats["torso_color"] = torso_crop_feature(frame, kpts, row.box)
                rec = {
                    "frame_idx": row.video_frame,
                    "obj_id": row.obj_id,
                    "box": list(row.box),
                    "pose": feats,
                }
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                n_written += 1
                if vw is not None:
                    draw_review(frame, row, kpts, feats)
            if vw is not None:
                vw.write(frame)
            if (n + 1) % 20 == 0:
                print(f"  frames {n + 1}/{len(by_frame)} pose_hit={pose_hit} small_hit={small_hit} written={n_written}", flush=True)

    cap.release()
    if vw is not None:
        vw.release()
        print(f"review -> {REVIEW}", flush=True)
    print(f"pose_hit={pose_hit}/{len(rows)} small_hit={small_hit} written={n_written} -> {OUT}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
