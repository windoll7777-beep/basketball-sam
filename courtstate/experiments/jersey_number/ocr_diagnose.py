"""OCR diagnosis Phase 0 — crop player tracklets for jersey-number OCR.

Goal: answer "does the免训练 uncertainty-jnr OCR ever get a frame right on our
video, or is it全错?" Before writing any voting code, we must know whether a
votable signal exists inside a tracklet.

This script does step 1 only: read tracks.jsonl, pick the N longest player
tracklets, crop each player box per-frame to jpg. Step 2 (OCR) and step 3
(aggregate/gate) are separate so the heavy model load is isolated.

Env:
    DIAG_TRACKS    input tracks.jsonl
    DIAG_VIDEO     source video
    DIAG_OUT_DIR   output dir (crops land under <out>/crops/<obj_id>/<frame>.jpg)
    DIAG_TOP_N     how many longest player tracklets to crop, default 5
    DIAG_MIN_LEN   min continuous frames for a tracklet to qualify, default 40
    DIAG_PAD       pixel pad around box (jersey number sits inside torso), default 4

Usage:
    DIAG_TRACKS=.../tracks.jsonl DIAG_VIDEO=.../cba_test1.mov DIAG_OUT_DIR=/tmp/ocr_diag \
        python ocr_diagnose.py
"""
from __future__ import annotations

import json
import os
import sys
from collections import defaultdict
from pathlib import Path

import cv2

TRACKS = Path(os.environ.get("DIAG_TRACKS", "runs/cba2_occ_rec2/tracks.jsonl"))
VIDEO = Path(os.environ.get("DIAG_VIDEO", "input_video/cba_test1.mov"))
OUT_DIR = Path(os.environ.get("DIAG_OUT_DIR", "/tmp/ocr_diag"))
TOP_N = int(os.environ.get("DIAG_TOP_N", "5"))
MIN_LEN = int(os.environ.get("DIAG_MIN_LEN", "40"))
PAD = int(os.environ.get("DIAG_PAD", "4"))
# 号码区裁剪: 球衣号码在人框上背/胸前中央。uncertainty-jnr 训练的是号码特写,
# 整框输入 score 必低。开 1 后只裁框内 y[15%,50%] x[30%,70%] 再喂 OCR。
NUMBER_ONLY = os.environ.get("DIAG_NUMBER_ONLY", "0") in ("1", "true", "True")
# 号码 crop 放大到这个短边像素 (resize 到 ~96,匹配训练输入尺度),0=不放大
NUMBER_RESIZE = int(os.environ.get("DIAG_NUMBER_RESIZE", "96"))


def crop_number_region(frame, d: dict):
    """Return the jersey-number crop from a player box on frame.

    Number sits on upper-back / upper-chest center. Box-relative region:
    y 15%-50% (upper torso), x 30%-70% (center column). Padded + upscaled.
    """
    h = d["y2"] - d["y1"]
    w = d["x2"] - d["x1"]
    nx1 = d["x1"] + int(w * 0.30)
    nx2 = d["x1"] + int(w * 0.70)
    ny1 = d["y1"] + int(h * 0.15)
    ny2 = d["y1"] + int(h * 0.50)
    nx1 = max(0, nx1 - PAD)
    ny1 = max(0, ny1 - PAD)
    nx2 = min(frame.shape[1], nx2 + PAD)
    ny2 = min(frame.shape[0], ny2 + PAD)
    crop = frame[ny1:ny2, nx1:nx2]
    if crop.size == 0:
        return None
    if NUMBER_RESIZE > 0:
        short = min(crop.shape[:2])
        if short < NUMBER_RESIZE:
            scale = NUMBER_RESIZE / short
            crop = cv2.resize(crop, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
    return crop


def load_player_frames(path: Path) -> dict[int, list[dict]]:
    """Map obj_id -> list of its player detections (any frame), sorted by frame."""
    by_id: dict[int, list[dict]] = defaultdict(list)
    with path.open() as f:
        for line in f:
            r = json.loads(line)
            if r.get("cls") == "player":
                by_id[r["obj_id"]].append(r)
    for oid in by_id:
        by_id[oid].sort(key=lambda r: r["frame_idx"])
    return by_id


def pick_longest(by_id: dict[int, list[dict]], top_n: int, min_len: int) -> list[tuple[int, list[dict]]]:
    """Return the top_n ids whose frame count >= min_len, longest first."""
    cand = [(oid, recs) for oid, recs in by_id.items() if len(recs) >= min_len]
    cand.sort(key=lambda kv: len(kv[1]), reverse=True)
    return cand[:top_n]


def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    by_id = load_player_frames(TRACKS)
    selected = pick_longest(by_id, TOP_N, MIN_LEN)
    if not selected:
        print(f"no player tracklet with >= {MIN_LEN} frames found", file=sys.stderr)
        return 1

    print(f"selected {len(selected)} tracklets (min_len={MIN_LEN}): "
          f"{[(oid, len(rs)) for oid, rs in selected]}", flush=True)

    cap = cv2.VideoCapture(str(VIDEO))
    if not cap.isOpened():
        print(f"cannot open video: {VIDEO}", file=sys.stderr)
        return 1

    # index crops by frame so we read the video sequentially (one pass)
    frame_to_crops: dict[int, list[tuple[int, dict]]] = defaultdict(list)
    for oid, recs in selected:
        for r in recs:
            frame_to_crops[r["frame_idx"]].append((oid, r))

    frames_needed = sorted(frame_to_crops)
    print(f"frames to scan: {len(frames_needed)} ({frames_needed[0]}..{frames_needed[-1]})", flush=True)

    crops_dir = OUT_DIR / "crops"
    written = 0
    fi = 0
    while fi <= frames_needed[-1]:
        ok, frame = cap.read()
        if not ok:
            break
        if fi in frame_to_crops:
            for oid, r in frame_to_crops[fi]:
                if NUMBER_ONLY:
                    crop = crop_number_region(frame, r)
                else:
                    x1 = max(0, r["x1"] - PAD)
                    y1 = max(0, r["y1"] - PAD)
                    x2 = min(frame.shape[1], r["x2"] + PAD)
                    y2 = min(frame.shape[0], r["y2"] + PAD)
                    crop = frame[y1:y2, x1:x2]
                if crop is None or crop.size == 0:
                    continue
                # flat layout: <oid>_<frame>.jpg — SimpleImageDataset glob("*") is
                # non-recursive, so子目录它扫不到。flat 让一次 predict 跑完所有 id。
                crops_dir.mkdir(parents=True, exist_ok=True)
                if cv2.imwrite(str(crops_dir / f"{oid:03d}_{fi:06d}.jpg"), crop):
                    written += 1
        fi += 1
    cap.release()

    meta = {
        "tracks": str(TRACKS),
        "video": str(VIDEO),
        "tracklets": [{"obj_id": oid, "n_frames": len(rs)} for oid, rs in selected],
        "crops_written": written,
        "crops_dir": str(crops_dir),
    }
    (OUT_DIR / "diagnose_meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2))
    print(f"done: crops={written} -> {crops_dir}", flush=True)
    print(f"next: run predict_images.py --checkpoint <ckpt> --image-dir {crops_dir} "
          f"--output {OUT_DIR}/pred", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
