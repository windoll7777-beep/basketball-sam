"""RF-DETR/BoT-SORT reproduction path that writes SAM3-compatible tracks.jsonl.

Env:
  VISION_VIDEO      input video path
  VISION_MODEL      model weights path (YOLO/RT-DETR now; RF-DETR hook later)
  VISION_OUT_DIR    output dir
  VISION_CONF       detection confidence, default 0.30

Output:
  tracks.jsonl with schema consumed by sam3_tracker.py
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import cv2
import numpy as np

from tracks_writer import TrackRecord, write_track_record


VIDEO = Path(os.environ.get("VISION_VIDEO", "/tmp/test2.mp4"))
MODEL = Path(os.environ.get("VISION_MODEL", "models/weights/last.pt"))
OUT = Path(os.environ.get("VISION_OUT_DIR", "/tmp/rfdetr_botsort_out"))
CONF = float(os.environ.get("VISION_CONF", "0.30"))

CLASS_NAMES = {0: "basketball", 1: "net", 2: "player", 3: "referee"}
TRACKED_CLASSES = {"player", "referee", "net"}


class SimpleIdManager:
    LIMITS = {"player": 10, "referee": 4, "net": 2}

    def __init__(self) -> None:
        self.ids: dict[tuple[str, int], int] = {}

    def get_id(self, cls_name: str, raw_id: int) -> int | None:
        if cls_name not in self.LIMITS:
            return raw_id
        key = (cls_name, raw_id)
        if key in self.ids:
            return self.ids[key]
        used = {v for (c, _), v in self.ids.items() if c == cls_name}
        for i in range(1, self.LIMITS[cls_name] + 1):
            if i not in used:
                self.ids[key] = i
                return i
        return None


def load_detector(model_path: Path):
    name = model_path.name.lower()
    if "rfdetr" in name or "rf-detr" in name:
        raise RuntimeError("RF-DETR hook reserved: install rfdetr and add RFDETR(model_path) here")
    try:
        from ultralytics import RTDETR, YOLO
    except ImportError as exc:
        raise RuntimeError("pip install ultralytics") from exc
    return RTDETR(str(model_path)) if "rtdetr" in name or "rt-detr" in name else YOLO(str(model_path))


def load_tracker(frame_rate: float):
    try:
        from boxmot.trackers.botsort.botsort import BotSort
    except ImportError as exc:
        raise RuntimeError("pip install boxmot") from exc
    return BotSort(
        device="cuda:0" if os.environ.get("CUDA_VISIBLE_DEVICES", "") != "" else "cpu",
        half=True,
        track_high_thresh=0.30,
        track_low_thresh=0.10,
        new_track_thresh=0.40,
        track_buffer=120,
        match_thresh=0.80,
        proximity_thresh=0.50,
        appearance_thresh=0.40,
        cmc_method="ecc",
        frame_rate=int(frame_rate or 30),
        with_reid=False,
        min_hits=1,
    )


def detections_from_result(result) -> tuple[np.ndarray, list[tuple[int, int, int, int, float, str]]]:
    tracker_rows = []
    passthrough = []
    for box in result.boxes:
        x1, y1, x2, y2 = [float(v) for v in box.xyxy[0].cpu().numpy()]
        score = float(box.conf[0].cpu().numpy())
        cls_id = int(box.cls[0].cpu().numpy())
        cls_name = result.names.get(cls_id, CLASS_NAMES.get(cls_id, str(cls_id)))
        if cls_name in TRACKED_CLASSES:
            tracker_rows.append([x1, y1, x2, y2, score, float(cls_id)])
        else:
            passthrough.append((int(x1), int(y1), int(x2), int(y2), score, cls_name))
    arr = np.array(tracker_rows, dtype=float) if tracker_rows else np.empty((0, 6))
    return arr, passthrough


def main() -> int:
    if not VIDEO.exists():
        raise FileNotFoundError(f"video not found: {VIDEO}")
    if not MODEL.exists():
        raise FileNotFoundError(f"model not found: {MODEL}")

    OUT.mkdir(parents=True, exist_ok=True)
    detector = load_detector(MODEL)

    cap = cv2.VideoCapture(str(VIDEO))
    if not cap.isOpened():
        raise RuntimeError(f"cannot open video: {VIDEO}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    tracker = load_tracker(fps)
    ids = SimpleIdManager()

    tracks_path = OUT / "tracks.jsonl"
    with tracks_path.open("w") as f:
        frame_idx = 0
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            result = detector.predict(frame, conf=CONF, verbose=False)[0]
            dets, passthrough = detections_from_result(result)

            for track in tracker.update(dets, frame):
                x1, y1, x2, y2, raw_id, score, cls_id = track[:7]
                cls_name = result.names.get(int(cls_id), CLASS_NAMES.get(int(cls_id), str(int(cls_id))))
                obj_id = ids.get_id(cls_name, int(raw_id))
                if obj_id is None:
                    continue
                write_track_record(
                    f,
                    TrackRecord(
                        frame_idx=frame_idx,
                        obj_id=obj_id,
                        cls=cls_name,
                        x1=int(x1),
                        y1=int(y1),
                        x2=int(x2),
                        y2=int(y2),
                        score=float(score),
                    ),
                )

            # ponytail: ball is not stable enough for BoT-SORT; write best raw detections as obj_id=0 for now.
            for x1, y1, x2, y2, score, cls_name in passthrough:
                if cls_name == "basketball":
                    write_track_record(
                        f,
                        TrackRecord(frame_idx, 0, cls_name, x1, y1, x2, y2, score),
                    )

            frame_idx += 1
            if frame_idx % 50 == 0:
                print(f"frame {frame_idx}", flush=True)

    cap.release()
    print(f"tracks -> {tracks_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
