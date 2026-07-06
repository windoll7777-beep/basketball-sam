"""pose_split_video —— 视频 → 每帧 m-pose + 场内过滤 + KMeans(2) 判色 → review mp4。

无 tracks 依赖（场内过滤按框高）。用于在长片段上看 pose 拆人 + 判色效果。

Env:
    PSV_VIDEO   输入视频，默认 /tmp/hota_annot/cba_test3.mp4
    PSV_OUT     输出 review mp4，默认 /tmp/hota_annot/pose_split_test3_m.mp4
    PSV_MODEL   默认 yolov8m-pose.pt
    PSV_DEVICE  默认 mps
    PSV_CONF    默认 0.20
    PSV_MIN_BOX_H 默认 80
    PSV_MAX_FRAMES 0=all
    PSV_SELFTEST=1
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import cv2
import numpy as np

VIDEO = Path(os.environ.get("PSV_VIDEO", "/tmp/hota_annot/cba_test3.mp4"))
OUT = Path(os.environ.get("PSV_OUT", "/tmp/hota_annot/pose_split_test3_m.mp4"))
MODEL = os.environ.get("PSV_MODEL", "yolov8m-pose.pt")
DEVICE = os.environ.get("PSV_DEVICE", "mps")
CONF = float(os.environ.get("PSV_CONF", "0.20"))
IMGSZ = int(os.environ.get("PSV_IMGSZ", "1280"))  # imgsz=1280 救远端小框+部分遮挡
MIN_BOX_H = int(os.environ.get("PSV_MIN_BOX_H", "80"))
# 底部比分条裁剪（避免颜色干扰），裁掉画面最底部 N 像素
BOTTOM_STRIP = int(os.environ.get("PSV_BOTTOM_STRIP", "75"))
# 裁判判别：pants val < 阈值 = 黑长裤（裁判），用脚踝延伸到脚踝的整体长裤
REF_PANTS_VAL = float(os.environ.get("PSV_REF_PANTS_VAL", "70"))
# 模式：v7 = KMeans(3) 自动最暗簇判裁判；v8 = KMeans(2) 分层 + pants val 判裁判
MODE = os.environ.get("PSV_MODE", "v8").lower()
# 场内判定：脚踝关键点位置，court mask 内 OR 画面下半部（跨客场通用）
USE_FOOT_POS = os.environ.get("PSV_FOOT_POS", "1") in {"1", "true", "True"}
FOOT_Y_RATIO = float(os.environ.get("PSV_FOOT_Y_RATIO", "0.35"))  # y > H*0.35 = 画面下半部
# court mask 扩展：加入红色油漆区（三秒区）为场内
INCLUDE_RED_ZONE = os.environ.get("PSV_RED_ZONE", "1") in {"1", "true", "True"}
RED_HUE_RANGE = tuple(int(x) for x in os.environ.get("PSV_RED_HUE", "0,20,160,180").split(","))
RED_SAT_MIN = int(os.environ.get("PSV_RED_SAT_MIN", "80"))
USE_COURT_MASK = os.environ.get("PSV_COURT_MASK", "1") in {"1", "true", "True"}
# 裁判识别：pose 关键点双判据 OR
REF_DETECT = os.environ.get("PSV_REF_DETECT", "1") in {"1", "true", "True"}
REF_TORSO_VAL = float(os.environ.get("PSV_REF_TORSO_VAL", "60"))  # 躯干 val<60 = 条纹衫暗
REF_LOWER_VAL = float(os.environ.get("PSV_REF_LOWER_VAL", "50"))  # 下半身 val<50 = 黑长裤
MAX_FRAMES = int(os.environ.get("PSV_MAX_FRAMES", "0"))
SELFTEST = os.environ.get("PSV_SELFTEST", "0") in {"1", "true", "True"}

COLOR_A = (0, 0, 255)
COLOR_B = (255, 0, 0)
COLOR_REF = (0, 255, 255)  # 裁判黄


def torso_feat(frame: np.ndarray, kpts: np.ndarray) -> np.ndarray | None:
    """队伍主特征：球衣 torso + 胸口 + 膝上短裤（不含 pants）。
    pants 单独留给 is_referee 判裁判黑长裤。"""
    out = []
    ok = False
    # v7 mode 含 pants + torso std（条纹特征）；v8 mode 仅 shorts 主聚类
    regions = ("torso_poly", "chest", "shorts", "pants") if MODE == "v7" else ("torso_poly", "chest", "shorts")
    torso_val_std = 0.0
    for region in regions:
        crop = _region_crop(frame, kpts, region)
        if crop is None or crop.size == 0:
            out.extend([0, 0, 0, 0, 0, 0])
            continue
        ok = True
        out.extend(_feat_block(crop).tolist())
        if region == "torso_poly" and MODE == "v7":
            c = crop.reshape(1, -1, crop.shape[-1]) if crop.ndim == 2 and crop.shape[-1] in (3, 4) else crop
            if c.shape[-1] == 3:
                hsv = cv2.cvtColor(c, cv2.COLOR_BGR2HSV)
                torso_val_std = float(hsv[:, :, 2].std())
    if MODE == "v7":
        out.append(torso_val_std)
    return np.array(out, dtype=np.float32) if ok else None

def _torso_feat_legacy(frame: np.ndarray, kpts: np.ndarray) -> np.ndarray | None:
    """旧版单区域 torso 特征，保留作 fallback。"""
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
    return _feat_block(crop)


def _feat_block(crop: np.ndarray) -> np.ndarray:
    if crop is None or crop.size == 0:
        return np.zeros(6, dtype=np.float32)
    # masked polygon returns pixels as Nx3; cvtColor needs HxWx3
    if crop.ndim == 2:
        if crop.shape[-1] not in (3, 4):
            return np.zeros(6, dtype=np.float32)
        crop = crop.reshape(1, -1, crop.shape[-1])
    if crop.shape[-1] == 4:
        crop = crop[:, :, :3]
    if crop.shape[-1] != 3:
        return np.zeros(6, dtype=np.float32)
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    lab = cv2.cvtColor(crop, cv2.COLOR_BGR2LAB)
    sat = hsv[:, :, 1].astype(np.float32)
    colourful = sat > 40
    hue = float(hsv[:, :, 0].astype(np.float32)[colourful].mean()) if colourful.any() else 0.0
    return np.array([hue, float(sat.mean()), float(hsv[:, :, 2].astype(np.float32).mean()),
                     float(lab[:, :, 0].mean()), float(lab[:, :, 1].mean()), float(lab[:, :, 2].mean())], dtype=np.float32)


def fit_centroids(feats: list[np.ndarray], k: int = 3) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    from sklearn.cluster import KMeans
    X = np.stack(feats)
    mean = X.mean(axis=0); std = X.std(axis=0) + 1e-6
    Xs = (X - mean) / std
    best, best_i = None, np.inf
    for seed in range(5):
        km = KMeans(n_clusters=k, random_state=seed, n_init=1).fit(Xs)
        if km.inertia_ < best_i:
            best, best_i = km, km.inertia_
    if best is None:
        raise RuntimeError("KMeans failed")
    return best.cluster_centers_, mean, std


def _hsv_val_mean(crop: np.ndarray) -> float | None:
    """crop 的 HSV val 均值。支持 HxWx3 或 masked poly Nx3。"""
    if crop is None or crop.size == 0:
        return None
    c = crop
    if c.ndim == 2:
        if c.shape[-1] not in (3, 4):
            return None
        c = c.reshape(1, -1, c.shape[-1])
    if c.shape[-1] == 4:
        c = c[:, :, :3]
    if c.shape[-1] != 3:
        return None
    hsv = cv2.cvtColor(c, cv2.COLOR_BGR2HSV)
    return float(hsv[:, :, 2].mean())


def _court_mask_enhanced(cd, hsv_frame: np.ndarray) -> np.ndarray:
    """court mask = 木地板 OR 红色油漆区（三秒区也是场内）。"""
    roi = cd._wood_roi(hsv_frame)
    if not INCLUDE_RED_ZONE:
        return roi
    h, s = hsv_frame[:, :, 0], hsv_frame[:, :, 1]
    lo1, hi1, lo2, hi2 = RED_HUE_RANGE
    red = (((h < hi1) | (h > lo2)) & (s > RED_SAT_MIN)) if lo1 == 0 else (((h >= lo1) & (h < hi1)) & (s > RED_SAT_MIN))
    # 合并 + 闭操作填红区内部空隙
    combined = cv2.morphologyEx(((roi > 0) | red).astype(np.uint8) * 255, cv2.MORPH_CLOSE, np.ones((15, 15), np.uint8))
    return combined


def in_play(frame_h: int, frame_w: int, kpts: np.ndarray, box: tuple[int, int, int, int], court_roi) -> bool:
    """判场内：脚踝(kpt 15/16) 有效则用脚踝 xy，否则回退框底中心。
    判定 = court mask 内 OR 画面下半部（y > H*FOOT_Y_RATIO）。跨客场通用。"""
    fx, fy = (box[0] + box[2]) // 2, box[3]
    if USE_FOOT_POS:
        for idx in (15, 16):
            kx, ky = float(kpts[idx][0]), float(kpts[idx][1])
            if not (kx == 0 and ky == 0):
                fx, fy = int(kx), int(ky)
                break
    if not (0 <= fy < frame_h and 0 <= fx < frame_w):
        return False
    in_court = bool(court_roi[fy, fx]) if court_roi is not None else False
    in_lower = fy > frame_h * FOOT_Y_RATIO
    return in_court or in_lower



def _valid_pts(kpts: np.ndarray, idxs: list[int]) -> list[np.ndarray]:
    return [kpts[i] for i in idxs if not (kpts[i][0] == 0 and kpts[i][1] == 0)]


def _masked_poly_crop(frame: np.ndarray, pts: list[np.ndarray]) -> np.ndarray | None:
    """多边形内像素 crop，减少矩形混入背景。"""
    h, w = frame.shape[:2]
    if len(pts) < 3:
        return None
    poly = np.array([[int(np.clip(p[0], 0, w - 1)), int(np.clip(p[1], 0, h - 1))] for p in pts], dtype=np.int32)
    x, y, ww, hh = cv2.boundingRect(poly)
    if ww < 4 or hh < 4:
        return None
    mask = np.zeros((hh, ww), dtype=np.uint8)
    cv2.fillConvexPoly(mask, poly - np.array([x, y]), 255)
    crop = frame[y:y + hh, x:x + ww]
    return crop[mask > 0]


def _region_crop(frame: np.ndarray, kpts: np.ndarray, region: str) -> np.ndarray | None:
    """关键点切区域。

    torso_poly: 5/6/12/11 球衣多边形；chest: 肩髋中线胸口；
    shorts: 11-13 / 12-14 膝上短裤；pants: 11-15 / 12-16 整体长裤。
    """
    h, w = frame.shape[:2]
    if region == "torso_poly":
        return _masked_poly_crop(frame, _valid_pts(kpts, [5, 6, 12, 11]))
    if region == "shorts":
        return _masked_poly_crop(frame, _valid_pts(kpts, [11, 12, 14, 13]))
    if region == "pants":
        return _masked_poly_crop(frame, _valid_pts(kpts, [11, 12, 16, 15]))
    if region == "chest":
        if len(_valid_pts(kpts, [5, 6, 11, 12])) < 4:
            return None
        ls, rs, lh, rh = [kpts[i] for i in [5, 6, 11, 12]]
        shoulder = (ls + rs) / 2
        hip = (lh + rh) / 2
        center = shoulder * 0.6 + hip * 0.4
        half_w = max(4.0, np.linalg.norm(rs - ls) * 0.18)
        half_h = max(4.0, np.linalg.norm(hip - shoulder) * 0.18)
        x1 = int(max(0, center[0] - half_w)); x2 = int(min(w, center[0] + half_w))
        y1 = int(max(0, center[1] - half_h)); y2 = int(min(h, center[1] + half_h))
        if x2 - x1 < 4 or y2 - y1 < 4:
            return None
        return frame[y1:y2, x1:x2]
    # legacy fallback
    idxs = {"torso": [5, 6, 11, 12], "lower": [11, 12, 13, 14]}.get(region)
    if not idxs:
        return None
    valid = _valid_pts(kpts, idxs)
    if len(valid) < 1:
        return None
    xs = [p[0] for p in valid]; ys = [p[1] for p in valid]
    pad = 5
    x1 = int(max(0, min(xs) - pad)); x2 = int(min(w, max(xs) + pad))
    y1 = int(max(0, min(ys) - pad)); y2 = int(min(h, max(ys) + pad))
    if x2 - x1 < 4 or y2 - y1 < 4:
        return None
    return frame[y1:y2, x1:x2]



def is_referee(frame: np.ndarray, kpts: np.ndarray) -> bool:
    """裁判识别（pose 关键点版）：躯干暗 OR 下半身暗。
    双判据 OR：条纹衫(torso val<REF_TORSO_VAL) 或 黑长裤(lower val<REF_LOWER_VAL)。"""
    if not REF_DETECT:
        return False
    torso_v = _hsv_val_mean(_region_crop(frame, kpts, "torso_poly"))
    lower_v = _hsv_val_mean(_region_crop(frame, kpts, "pants"))
    if torso_v is None and lower_v is None:
        return False
    torso_dark = torso_v is not None and torso_v < REF_TORSO_VAL
    lower_dark = lower_v is not None and lower_v < REF_LOWER_VAL
    return torso_dark or lower_dark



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

    model = YOLO(MODEL)
    cap = cv2.VideoCapture(str(VIDEO))
    if not cap.isOpened():
        raise RuntimeError(f"cannot open {VIDEO}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    if BOTTOM_STRIP > 0:
        height = max(1, height - BOTTOM_STRIP)
    n = min(MAX_FRAMES, total) if MAX_FRAMES > 0 else total
    print(f"pass1: {n} frames model={MODEL} device={DEVICE}", flush=True)

    # pass1: 收集所有框的 pose 多区域特征（不剔场外，不预判裁判）
    raw: list[tuple[int, list[tuple[int, int, int, int]], list[np.ndarray], list[int]]] = []
    feats: list[np.ndarray] = []
    pants_vals: list[float] = []  # 与 feats 对齐，pants val（黑长裤判裁判）
    fi = 0
    while fi < n:
        ok, frame = cap.read()
        if not ok:
            break
        if BOTTOM_STRIP > 0:
            frame = frame[:frame.shape[0] - BOTTOM_STRIP]
        res = model(frame, verbose=False, conf=CONF, imgsz=IMGSZ, device=DEVICE)[0]
        boxes, kpts_list, idx_list = [], [], []
        if res.boxes is not None and res.keypoints is not None:
            bs = res.boxes.xyxy.cpu().numpy()
            ks = res.keypoints.xy.cpu().numpy()
            for i, k in enumerate(ks):
                box = tuple(map(int, bs[i].tolist()))
                if box[3] - box[1] < MIN_BOX_H:
                    continue
                f = torso_feat(frame, k)
                if f is None:
                    continue
                boxes.append(box)
                kpts_list.append(k)
                idx_list.append(len(feats))
                feats.append(f)
                # pants val（黑长裤判裁判），与 feats 对齐
                pants_crop = _region_crop(frame, k, "pants")
                pv = _hsv_val_mean(pants_crop) if pants_crop is not None else None
                pants_vals.append(pv if pv is not None else 255.0)
        raw.append((fi, boxes, kpts_list, idx_list))
        fi += 1
        if fi % 100 == 0:
            print(f"  frame {fi}/{n} feats={len(feats)}", flush=True)

    if not feats:
        raise RuntimeError("no features")
    print(f"collected {len(feats)} feats from {fi} frames", flush=True)

    # 模式选择：v7 KMeans(3) 自动最暗簇判裁判；v8 KMeans(2) 分层 + pants val 判裁判
    K = 3 if MODE == "v7" else 2
    centroids, mean, std = fit_centroids(feats, k=K)
    torso_val_per_cluster = []
    for ci in range(K):
        mask = np.array([nearest(centroids, mean, std, f) == ci for f in feats])
        if mask.any():
            tvs = [feats[i][2] for i in range(len(feats)) if mask[i]]
            torso_val_per_cluster.append((np.mean(tvs), ci))
    torso_val_per_cluster.sort()
    # v7: 最暗簇 = 裁判；v8: 全是球员簇
    ref_cluster = torso_val_per_cluster[0][1] if MODE == "v7" and torso_val_per_cluster else -1
    print(f"mode={MODE} fitted {K} centroids ref_cluster={ref_cluster} torso_vals={[(round(v,1),c) for v,c in torso_val_per_cluster]}", flush=True)

    # pass2: 重读帧画框
    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    OUT.parent.mkdir(parents=True, exist_ok=True)
    vw = cv2.VideoWriter(str(OUT), fourcc, fps, (width, height))
    a_total = b_total = ref_total = 0
    by_frame = {r[0]: r for r in raw}
    # player_clusters：v7 排除最暗簇（裁判），v8 全部簇都是球员
    if MODE == "v7":
        player_clusters = [c for _, c in torso_val_per_cluster[1:]] if len(torso_val_per_cluster) >= 2 else [0, 1]
    else:
        player_clusters = [c for _, c in torso_val_per_cluster] if len(torso_val_per_cluster) >= 2 else [0, 1]
    cluster_color = {player_clusters[0]: COLOR_A, player_clusters[1]: COLOR_B} if len(player_clusters) >= 2 else {}
    cluster_label = {player_clusters[0]: "A", player_clusters[1]: "B"} if len(player_clusters) >= 2 else {}
    for fi_i in range(fi):
        ok, frame = cap.read()
        if not ok:
            break
        if BOTTOM_STRIP > 0:
            frame = frame[:frame.shape[0] - BOTTOM_STRIP]
        _, boxes, _, idx_list = by_frame.get(fi_i, (fi_i, [], [], []))
        for box, idx in zip(boxes, idx_list):
            ci = nearest(centroids, mean, std, feats[idx])
            x1, y1, x2, y2 = box
            # 裁判判别：v7 = 最暗簇；v8 = pants val < REF_PANTS_VAL（黑长裤）
            if MODE == "v7":
                is_ref = ci == ref_cluster
            else:
                is_ref = pants_vals[idx] < REF_PANTS_VAL
            if is_ref:
                c, label = COLOR_REF, "R"
                ref_total += 1
            else:
                c = cluster_color.get(ci, (200, 200, 200))
                label = cluster_label.get(ci, "?")
                if label == "A":
                    a_total += 1
                elif label == "B":
                    b_total += 1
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
