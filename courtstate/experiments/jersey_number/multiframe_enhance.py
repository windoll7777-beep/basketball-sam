"""Phase 1 — 多帧叠加增强号码区（方案3）。

对每个 player tracklet,取连续帧的号码区 crop,先用 ECC 对齐到中间帧
(消除球员/框抖动),再求均值融合(降噪 + 多帧信息叠加),合成一张更清晰
的号码图。合成图喂 OCR,对比单帧 score 看是否突破分辨率下限。

Env:
    MFE_TRACKS     input tracks.jsonl
    MFE_VIDEO      source video
    MFE_OUT_DIR    output dir (合成图 + 对比 jsonl)
    MFE_TOP_N      最长 N 个 tracklet, default 5
    MFE_MIN_LEN    最小帧数, default 40
    MFE_MAX_FRAMES 每个 tracklet 最多取多少帧融合(多则慢), default 30
    MFE_NUM_Y1..   号码区比例(同 ocr_diagnose), 默认 y[0.15,0.50] x[0.30,0.70]
    MFE_RESIZE     合成后放大短边, default 96
"""
from __future__ import annotations

import json
import os
import sys
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

TRACKS = Path(os.environ.get("MFE_TRACKS", "runs/cba2_occ_rec2/tracks.jsonl"))
VIDEO = Path(os.environ.get("MFE_VIDEO", "input_video/cba_test1.mov"))
OUT_DIR = Path(os.environ.get("MFE_OUT_DIR", "/tmp/mfe"))
TOP_N = int(os.environ.get("MFE_TOP_N", "5"))
MIN_LEN = int(os.environ.get("MFE_MIN_LEN", "40"))
MAX_FRAMES = int(os.environ.get("MFE_MAX_FRAMES", "30"))
NUM_Y1 = float(os.environ.get("MFE_NUM_Y1", "0.15"))
NUM_Y2 = float(os.environ.get("MFE_NUM_Y2", "0.50"))
NUM_X1 = float(os.environ.get("MFE_NUM_X1", "0.30"))
NUM_X2 = float(os.environ.get("MFE_NUM_X2", "0.70"))
RESIZE = int(os.environ.get("MFE_RESIZE", "96"))
PAD = 4


def load_player_frames(path: Path) -> dict[int, list[dict]]:
    by_id: dict[int, list[dict]] = defaultdict(list)
    with path.open() as f:
        for line in f:
            r = json.loads(line)
            if r.get("cls") == "player":
                by_id[r["obj_id"]].append(r)
    for oid in by_id:
        by_id[oid].sort(key=lambda r: r["frame_idx"])
    return by_id


def pick_longest(by_id, top_n, min_len):
    cand = [(oid, rs) for oid, rs in by_id.items() if len(rs) >= min_len]
    cand.sort(key=lambda kv: len(kv[1]), reverse=True)
    return cand[:top_n]


def crop_number_gray(frame, d):
    """号码区灰度图(对齐用灰度,ECC 更稳)。返回 (gray, color)。"""
    h, w = d["y2"] - d["y1"], d["x2"] - d["x1"]
    x1 = max(0, d["x1"] + int(w * NUM_X1) - PAD)
    y1 = max(0, d["y1"] + int(h * NUM_Y1) - PAD)
    x2 = min(frame.shape[1], d["x1"] + int(w * NUM_X2) + PAD)
    y2 = min(frame.shape[0], d["y1"] + int(h * NUM_Y2) + PAD)
    color = frame[y1:y2, x1:x2]
    if color.size == 0:
        return None, None
    return cv2.cvtColor(color, cv2.COLOR_BGR2GRAY), color


def align_to_ref(ref_gray, src_gray, warp_mat):
    """ECC 对齐 src -> ref。失败返回 identity(用原图)。"""
    try:
        cc, wm = cv2.findTransformECC(
            ref_gray, src_gray, warp_mat, cv2.MOTION_TRANSLATION,
            criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 50, 1e-4),
        )
        return wm
    except cv2.error:
        return None  # 对齐失败(差异太大),这帧丢弃


def fuse_tracklet(frames_color, frames_gray):
    """对齐 + 均值融合。返回合成图(color)。"""
    mid = len(frames_color) // 2
    ref_g = frames_gray[mid]
    h, w = ref_g.shape
    # 统一到 ref 尺寸(防止抖动导致的微小尺寸差)
    acc = np.zeros_like(frames_color[mid], dtype=np.float32)
    n = 0
    for i, (c, g) in enumerate(zip(frames_color, frames_gray)):
        if g.shape != ref_g.shape:
            g = cv2.resize(g, (w, h))
            c = cv2.resize(c, (w, h))
        if i == mid:
            acc += c.astype(np.float32); n += 1; continue
        wm = np.eye(2, 3, dtype=np.float32)
        aligned = align_to_ref(ref_g, g, wm)
        if aligned is None:
            continue
        warped = cv2.warpAffine(c, aligned, (w, h), flags=cv2.INTER_LINEAR,
                                borderMode=cv2.BORDER_REPLICATE)
        acc += warped.astype(np.float32); n += 1
    if n == 0:
        return None
    fused = (acc / n).astype(np.uint8)
    return fused


def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    by_id = load_player_frames(TRACKS)
    selected = pick_longest(by_id, TOP_N, MIN_LEN)
    if not selected:
        print("no tracklet", file=sys.stderr); return 1
    print(f"selected {len(selected)} tracklets", flush=True)

    cap = cv2.VideoCapture(str(VIDEO))
    if not cap.isOpened():
        print(f"cannot open {VIDEO}", file=sys.stderr); return 1

    # 收集每个 tracklet 要用的帧号(均匀抽 MAX_FRAMES 帧)
    plan: dict[int, list[dict]] = {}
    frame_to_plan: dict[int, list[tuple[int, dict]]] = defaultdict(list)
    for oid, recs in selected:
        recs_use = recs[:MAX_FRAMES] if len(recs) > MAX_FRAMES else recs
        plan[oid] = recs_use
        for r in recs_use:
            frame_to_plan[r["frame_idx"]].append((oid, r))

    needed = sorted(frame_to_plan)
    print(f"scanning {len(needed)} frames", flush=True)

    # 一次扫视频,按 id 攒灰度+彩色 crop
    bucket: dict[int, list[tuple]] = defaultdict(list)  # oid -> [(gray,color), ...]
    fi = 0
    while fi <= needed[-1]:
        ok, frame = cap.read()
        if not ok:
            break
        if fi in frame_to_plan:
            for oid, r in frame_to_plan[fi]:
                g, c = crop_number_gray(frame, r)
                if g is not None:
                    bucket[oid].append((g, c))
        fi += 1
    cap.release()

    results = []
    fused_dir = OUT_DIR / "fused"
    fused_dir.mkdir(parents=True, exist_ok=True)
    for oid in sorted(bucket):
        stack = bucket[oid]
        fused = fuse_tracklet([c for _, c in stack], [g for g, _ in stack])
        if fused is None:
            print(f"id{oid}: fuse failed ({len(stack)} frames)", flush=True)
            continue
        # 放大(给 OCR 更大输入)
        if RESIZE > 0 and min(fused.shape[:2]) < RESIZE:
            s = RESIZE / min(fused.shape[:2])
            fused = cv2.resize(fused, None, fx=s, fy=s, interpolation=cv2.INTER_CUBIC)
        path = fused_dir / f"{oid:03d}_fused.jpg"
        cv2.imwrite(str(path), fused)
        results.append({"obj_id": oid, "n_frames_fused": len(stack),
                        "fused_path": str(path)})
        print(f"id{oid}: fused {len(stack)} frames -> {fused.shape[1]}x{fused.shape[0]}", flush=True)

    (OUT_DIR / "fused_meta.json").write_text(json.dumps(results, ensure_ascii=False, indent=2))
    print(f"done: {len(results)} fused -> {fused_dir}", flush=True)
    print(f"next: predict_images.py --image-dir {fused_dir} --output {OUT_DIR}/pred", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
