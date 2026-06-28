"""supervision ByteTrack A/B baseline — writes SAM3-compatible tracks.jsonl.

A/B 对照 rfdetr_botsort_run.py 的 boxmot tracker 路线（occluboost / botsort）。
用 supervision.ByteTrack 作独立 baseline：detector 复用 HF RF-DETR（与主路同源），
tracker 换 sv.ByteTrack，输出仍走 TrackRecord，便于 overlay_tracks.py 直接看。

Env:
  VISION_VIDEO      input video path
  VISION_MODEL      HF RF-DETR model dir (含 config.json) 或 YOLO .pt
  VISION_OUT_DIR    output dir
  VISION_CONF       detection confidence, default 0.30
  VISION_MAX_FRAMES 0 = all frames, >0 = limit (smoke)
  SV_TRACK_FRAME_RATE  ByteTrack frame_rate, default 30

Output:
  tracks.jsonl  — 与 rfdetr_botsort_run.py 同 schema，cls=player/referee/ball
  progress.json — 每 PROGRESS_EVERY 帧

对照口径：和 rfdetr_botsort_run.py 跑同一视频 + 同 model + 同 conf，再 overlay 对比。
"""
from __future__ import annotations

import os
import sys
import time
from pathlib import Path

import cv2
import numpy as np

from tracks_writer import TrackRecord, write_track_record


VIDEO = Path(os.environ.get("VISION_VIDEO", "/tmp/test2.mp4"))
MODEL = Path(os.environ.get("VISION_MODEL", "weights/rfdetr_basketball"))
OUT = Path(os.environ.get("VISION_OUT_DIR", "/tmp/sv_bytetrack_out"))
CONF = float(os.environ.get("VISION_CONF", "0.30"))
MAX_FRAMES = int(os.environ.get("VISION_MAX_FRAMES", "0"))
TRACK_FRAME_RATE = float(os.environ.get("SV_TRACK_FRAME_RATE", "30"))
PROGRESS_EVERY = 50

# 与 rfdetr_botsort_run.py 对齐：篮球微调 RF-DETR 的 4 类。
CLASS_NAMES = {0: "basketball", 1: "net", 2: "player", 3: "referee"}
TRACKED_CLASSES = {"player", "referee", "net"}
BALL_ALIASES = {"basketball", "ball", "sports ball"}


class SimpleIdManager:
    """稳定 1:1 raw_id -> output id per class，与主路一致口径。

    ByteTrack 自己产 tracker_id（int，跨类共用），这里按 (cls, raw_id) 映射，
    保证 player/referee/ball 的 id 空间互不串扰——和 rfdetr_botsort_run.py 同逻辑。
    """

    def __init__(self) -> None:
        self.ids: dict[tuple[str, int], int] = {}
        self.counters: dict[str, int] = {}

    def get_id(self, cls_name: str, raw_id: int) -> int:
        key = (cls_name, raw_id)
        if key in self.ids:
            return self.ids[key]
        n = self.counters.get(cls_name, 0) + 1
        self.counters[cls_name] = n
        self.ids[key] = n
        return n


def load_detector(model_path: Path):
    """复用主路 detector 选择逻辑：HF RF-DETR dir 优先，否则 ultralytics YOLO。

    返回 (predict_fn, names)：
      predict_fn(frame_bgr, conf) -> sv.Detections（已过滤到 TRACKED + BALL 类）
      names: {cls_id: cls_name}
    """
    import supervision as sv

    cfg = model_path / "config.json" if model_path.is_dir() else None
    if cfg and cfg.exists():
        import json as _json
        try:
            model_type = _json.loads(cfg.read_text()).get("model_type", "")
        except Exception:
            model_type = ""
        if "rf_detr" in model_type or "rfdetr" in model_type:
            return _load_rfdetr_sv(model_path, sv)

    # ultralytics YOLO 走 sv 的原生 ultralytics adapter
    from ultralytics import YOLO  # type: ignore
    yolo = YOLO(str(model_path))
    names = {int(k): v for k, v in yolo.model.names.items()}
    return _YoloPredict(yolo, names, sv), names


def _load_rfdetr_sv(model_dir: Path, sv):
    """HF RF-DETR -> supervision.Detections。

    用 transformers 推理，再用 sv.Detections.from_transformers 包装。
    与主路 HFRFDetrDetector 同源权重，保证 A/B 公平。
    """
    import torch  # type: ignore
    from transformers import AutoModelForObjectDetection, AutoImageProcessor  # type: ignore
    from PIL import Image  # type: ignore

    proc = AutoImageProcessor.from_pretrained(str(model_dir))
    model = AutoModelForObjectDetection.from_pretrained(str(model_dir)).to("cuda")
    try:
        model = model.half()
    except Exception:
        pass
    model.eval()
    names = {int(k): v for k, v in model.config.id2label.items()}

    def predict(frame_bgr: np.ndarray, conf: float) -> sv.Detections:
        img = Image.fromarray(frame_bgr[:, :, ::-1])
        inp = proc(images=img, return_tensors="pt").to(model.device)
        target = list(img.size[::-1])
        with torch.no_grad():
            out = model(**inp)
        res = proc.post_process_object_detection(out, threshold=conf, target_sizes=[target])[0]
        return sv.Detections.from_transformers(transformers_results=res)

    return _Detector(predict, names), names


class _YoloPredict:
    def __init__(self, yolo, names, sv) -> None:
        self._yolo = yolo
        self._names = names
        self._sv = sv

    def predict(self, frame_bgr: np.ndarray, conf: float) -> "sv.Detections":
        res = self._yolo.predict(frame_bgr, conf=conf, verbose=False)[0]
        return self._sv.Detections.from_ultralytics(res)


class _Detector:
    def __init__(self, predict, names) -> None:
        self._predict = predict
        self._names = names

    def predict(self, frame_bgr: np.ndarray, conf: float):
        return self._predict(frame_bgr, conf)


def write_progress(out: Path, frame_idx: int, total: int | None) -> None:
    (out / "progress.json").write_text(
        __import__("json").dumps({"frame_idx": frame_idx, "total": total, "ts": time.time()})
    )


def main() -> int:
    import supervision as sv

    if not VIDEO.exists():
        raise FileNotFoundError(f"video not found: {VIDEO}")
    if not MODEL.exists():
        raise FileNotFoundError(f"model not found: {MODEL}")

    OUT.mkdir(parents=True, exist_ok=True)
    detector, names = load_detector(MODEL)

    cap = cv2.VideoCapture(str(VIDEO))
    if not cap.isOpened():
        raise RuntimeError(f"cannot open video: {VIDEO}")
    fps = cap.get(cv2.CAP_PROP_FPS) or TRACK_FRAME_RATE
    n_total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    # ByteTrack baseline：track_matching_thresh / match_memory 等 SOTA 默认值，不手调，
    # 保证 baseline 干净（主路 occluboost 的调参在它自己的 env 里，互不污染）。
    byte = sv.ByteTrack(frame_rate=fps)
    ids = SimpleIdManager()

    tracks_path = OUT / "tracks.jsonl"
    with tracks_path.open("w") as f:
        frame_idx = 0
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if MAX_FRAMES and frame_idx >= MAX_FRAMES:
                print(f"hit MAX_FRAMES={MAX_FRAMES} at frame {frame_idx}", flush=True)
                break
            dets = detector.predict(frame, CONF)
            if len(dets) > 0:
                tracked = byte.update_with_detections(dets)
                xyxy = tracked.xyxy
                tids = tracked.tracker_id
                cids = tracked.class_id
                confs = tracked.confidence
                for i in range(len(xyxy)):
                    cls_name = names.get(int(cids[i]), str(int(cids[i])))
                    if cls_name in BALL_ALIASES:
                        # 球不追踪，直接画（与主路口径：ball obj_id 固定 0）
                        x1, y1, x2, y2 = [int(v) for v in xyxy[i]]
                        write_track_record(f, TrackRecord(frame_idx, 0, "basketball", x1, y1, x2, y2, float(confs[i])))
                    elif cls_name in TRACKED_CLASSES:
                        raw_id = int(tids[i])
                        obj_id = ids.get_id(cls_name, raw_id)
                        x1, y1, x2, y2 = [int(v) for v in xyxy[i]]
                        write_track_record(f, TrackRecord(frame_idx, obj_id, cls_name, x1, y1, x2, y2, float(confs[i])))
            frame_idx += 1
            if frame_idx % PROGRESS_EVERY == 0:
                write_progress(OUT, frame_idx, n_total)
                print(f"frame {frame_idx} / {n_total}", flush=True)

    write_progress(OUT, frame_idx, n_total)
    cap.release()
    n_rows = sum(1 for _ in tracks_path.open())
    print(f"tracks -> {tracks_path} (rows={n_rows})", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
