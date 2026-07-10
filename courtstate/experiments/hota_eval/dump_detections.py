"""Phase B — 固定检测缓存 dump。

输出 `detections.jsonl`，只包含 detector 输出，不包含 tracker id。
用于后续 OC-SORT / MixSort / Deep-EIoU 同口径 A/B。

Env:
  DET_VIDEO      input mp4/mov
  DET_MODEL      RF-DETR/YOLO/RT-DETR weights or HF model dir
  DET_OUT        output jsonl, default /tmp/cba_tracking_cycle/detections/detections.jsonl
  DET_CONF       confidence threshold, default 0.30
  DET_MAX_FRAMES 0=all
  DET_SELFTEST   1=run schema self-check only
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
from pathlib import Path
from typing import TextIO

import cv2

ROOT = Path(__file__).resolve().parents[3]
CONSUMERS = ROOT / "courtstate" / "consumers"
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(CONSUMERS))

from rfdetr_botsort_run import (
    BALL_ALIASES,
    TRACKED_CLASSES,
    detections_from_result,
    detections_from_rfdetr,
    load_detector,
)

VIDEO = Path(os.environ.get("DET_VIDEO", "courtstate/experiments/hota_eval/clip1_clip_clean.mp4"))
MODEL = Path(os.environ.get("DET_MODEL", "weights/rfdetr_basketball"))
OUT = Path(os.environ.get("DET_OUT", "/tmp/cba_tracking_cycle/detections/detections.jsonl"))
CONF = float(os.environ.get("DET_CONF", "0.30"))
MAX_FRAMES = int(os.environ.get("DET_MAX_FRAMES", "0"))

REQUIRED = {"frame_idx", "cls", "x1", "y1", "x2", "y2", "score"}


def record(frame_idx: int, cls_name: str, x1: int, y1: int, x2: int, y2: int, score: float) -> dict:
    return {
        "frame_idx": int(frame_idx),
        "cls": str(cls_name),
        "x1": int(x1),
        "y1": int(y1),
        "x2": int(x2),
        "y2": int(y2),
        "score": float(score),
    }


def validate(row: dict) -> None:
    missing = REQUIRED - set(row)
    if missing:
        raise ValueError(f"missing fields: {sorted(missing)}")
    if "obj_id" in row or "track_id" in row:
        raise ValueError("detections.jsonl must not contain tracker ids")
    if row["x2"] <= row["x1"] or row["y2"] <= row["y1"]:
        raise ValueError(f"invalid box: {row}")
    if not 0.0 <= float(row["score"]) <= 1.0:
        raise ValueError(f"invalid score: {row}")


def write_record(f: TextIO, row: dict) -> None:
    validate(row)
    f.write(json.dumps(row, ensure_ascii=False) + "\n")


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def selftest() -> int:
    row = record(0, "player", 1, 2, 3, 4, 0.9)
    validate(row)
    bad = dict(row, obj_id=1)
    try:
        validate(bad)
    except ValueError:
        print("self-check passed", flush=True)
        return 0
    print("self-check failed: obj_id accepted", file=sys.stderr, flush=True)
    return 1


def main() -> int:
    if os.environ.get("DET_SELFTEST", "0") in ("1", "true", "True"):
        return selftest()
    if not VIDEO.exists():
        raise FileNotFoundError(f"video not found: {VIDEO}")
    model_is_path = "/" in str(MODEL) or "\\" in str(MODEL) or MODEL.exists()
    if model_is_path and not MODEL.exists():
        raise FileNotFoundError(f"model not found: {MODEL}")

    OUT.parent.mkdir(parents=True, exist_ok=True)
    detector = load_detector(MODEL)
    cap = cv2.VideoCapture(str(VIDEO))
    if not cap.isOpened():
        raise RuntimeError(f"cannot open video: {VIDEO}")

    rows = 0
    frame_idx = 0
    with OUT.open("w") as f:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if MAX_FRAMES and frame_idx >= MAX_FRAMES:
                break
            if hasattr(detector, "predict"):
                result = detector.predict(frame, conf=CONF, verbose=False)[0]
                dets, passthrough = detections_from_result(result, result.names)
                for x1, y1, x2, y2, score, cls_id in dets:
                    cls_name = result.names.get(int(cls_id), str(int(cls_id)))
                    if cls_name in TRACKED_CLASSES or cls_name in BALL_ALIASES:
                        write_record(f, record(frame_idx, cls_name, x1, y1, x2, y2, score))
                        rows += 1
                for x1, y1, x2, y2, score, cls_name in passthrough:
                    if cls_name in TRACKED_CLASSES or cls_name in BALL_ALIASES:
                        write_record(f, record(frame_idx, cls_name, x1, y1, x2, y2, score))
                        rows += 1
            else:
                detections = detector.predict(frame, threshold=CONF)
                names = getattr(detector, "class_names", {})
                for x1, y1, x2, y2, score, cls_name in detections_from_rfdetr(detections, names):
                    if cls_name in TRACKED_CLASSES or cls_name in BALL_ALIASES:
                        write_record(f, record(frame_idx, cls_name, x1, y1, x2, y2, score))
                        rows += 1
            frame_idx += 1
            if frame_idx % 50 == 0:
                print(f"frame {frame_idx} rows={rows}", flush=True)
    cap.release()
    print(f"detections -> {OUT} rows={rows} sha256={sha256(OUT)}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
