"""RF-DETR/BoT-SORT reproduction path that writes SAM3-compatible tracks.jsonl.

Env:
  VISION_VIDEO      input video path
  VISION_MODEL      model weights path (YOLO/RT-DETR/RF-DETR)
  VISION_OUT_DIR    output dir
  VISION_CONF       detection confidence, default 0.30
  VISION_NO_TRACK   1 to skip tracking (detection only), default 0
  VISION_TRACKER    occluboost (default, best SportsMOT IDF1) | botsort | boosttrack | hybridsort
  VISION_REID       1 to opt into tracker ReID, default 0
  VISION_REID_MODEL ReID weights name, default osnet_x1_0_msmt17.pt (boxmot auto-downloads)
  VISION_MAX_FRAMES 0 = all frames, >0 = limit (smoke)
  VISION_RESUME     1 to resume from progress.json if present

Output:
  tracks.jsonl with schema consumed by sam3_tracker.py
  progress.json written every PROGRESS_EVERY frames
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import cv2
import numpy as np

from tracks_writer import TrackRecord, write_track_record


VIDEO = Path(os.environ.get("VISION_VIDEO", "/tmp/test2.mp4"))
MODEL = Path(os.environ.get("VISION_MODEL", "models/weights/last.pt"))
OUT = Path(os.environ.get("VISION_OUT_DIR", "/tmp/rfdetr_botsort_out"))
CONF = float(os.environ.get("VISION_CONF", "0.30"))
NO_TRACK = os.environ.get("VISION_NO_TRACK", "0") in ("1", "true", "True")
MAX_FRAMES = int(os.environ.get("VISION_MAX_FRAMES", "0"))
RESUME = os.environ.get("VISION_RESUME", "0") in ("1", "true", "True")
PROGRESS_EVERY = 50

CPU_TEMP_LIMIT = float(os.environ.get("VISION_TEMP_LIMIT_C", "80"))
GPU_TEMP_LIMIT = float(os.environ.get("VISION_GPU_TEMP_LIMIT_C", "80"))
TEMP_SLEEP = 5.0

CLASS_NAMES = {0: "basketball", 1: "net", 2: "player", 3: "referee"}
TRACKED_CLASSES = {"player", "referee", "net"}
BALL_ALIASES = {"basketball", "ball", "sports ball"}


class SimpleIdManager:
    """Stable 1:1 raw_id -> output id per class, no cap, no reuse.

    The old version capped at 10 players and recycled freed ids, which caused
    players to swap boxes when BoT-SORT dropped and re-created a track. Each
    distinct raw track id now maps to a stable, monotonically increasing id.
    """

    def __init__(self) -> None:
        self.ids: dict[tuple[str, int], int] = {}
        self.counters: dict[str, int] = {}

    def get_id(self, cls_name: str, raw_id: int) -> int | None:
        # ponytail: ball/referee/net/player all pass through 1:1; cap opt-in via env only.
        key = (cls_name, raw_id)
        if key in self.ids:
            return self.ids[key]
        n = self.counters.get(cls_name, 0) + 1
        self.counters[cls_name] = n
        self.ids[key] = n
        return n


def load_detector(model_path: Path):
    """Load a detector. Returns an object with .predict(frame, conf/threshold) -> result-like.

    Supported:
      - ultralytics YOLO/RT-DETR (.pt)
      - HuggingFace transformers RF-DETR (dir with config.json + model.safetensors)
        detected by presence of config.json; returns a HFRFDetrDetector wrapper.
    """
    import json as _json
    cfg = model_path / "config.json" if model_path.is_dir() else None
    if cfg and cfg.exists():
        try:
            model_type = _json.loads(cfg.read_text()).get("model_type", "")
        except Exception:
            model_type = ""
        if "rf_detr" in model_type or "rfdetr" in model_type:
            return HFRFDetrDetector(model_path)
    name = model_path.name.lower() if model_path.is_file() else str(model_path).lower()
    try:
        from ultralytics import RTDETR, YOLO
    except ImportError as exc:
        raise RuntimeError("pip install ultralytics (or put a HF RF-DETR dir)") from exc
    if model_path.is_file() and model_path.suffix in (".pt", ".onnx", ".engine"):
        return RTDETR(str(model_path)) if "rtdetr" in name or "rt-detr" in name else YOLO(str(model_path))
    return YOLO(str(model_path))


class HFRFDetrDetector:
    """Wraps a HuggingFace transformers RF-DETR model so .predict() mimics ultralytics usage.

    Returns a lightweight object exposing .boxes (list of small objects with
    .xyxy[0], .conf[0], .cls[0]) and .names, so detections_from_result works unchanged.
    """

    def __init__(self, model_dir: Path) -> None:
        import torch  # type: ignore
        from transformers import AutoModelForObjectDetection, AutoImageProcessor  # type: ignore
        self._torch = torch
        self.proc = AutoImageProcessor.from_pretrained(str(model_dir))
        self.device = os.environ.get("VISION_DEVICE", "cuda")
        self.model = AutoModelForObjectDetection.from_pretrained(str(model_dir)).to(self.device)
        if str(self.device).startswith("cuda"):
            try:
                self.model = self.model.half()
            except Exception:
                pass
        self.model.eval()
        self.names = {int(k): v for k, v in self.model.config.id2label.items()}
        from PIL import Image  # type: ignore
        self._Image = Image

    class _Box:
        def __init__(self, xyxy, conf, cls_id) -> None:
            import torch  # type: ignore
            self._xyxy = torch.tensor([xyxy])
            self._conf = torch.tensor([conf])
            self._cls = torch.tensor([cls_id])

        @property
        def xyxy(self):
            return self._xyxy

        @property
        def conf(self):
            return self._conf

        @property
        def cls(self):
            return self._cls

    class _Result:
        def __init__(self, boxes_list, names) -> None:
            self.boxes = boxes_list
            self.names = names

    def predict(self, frame, conf: float = 0.3, verbose: bool = False, **_):
        torch = self._torch
        img = self._Image.fromarray(frame[:, :, ::-1])
        inp = self.proc(images=img, return_tensors="pt").to(self.model.device)
        target = list(img.size[::-1])
        with torch.no_grad():
            out = self.model(**inp)
        res = self.proc.post_process_object_detection(out, threshold=conf, target_sizes=[target])[0]
        boxes_list = []
        for xyxy, score, cls_id in zip(res["boxes"].tolist(), res["scores"].tolist(), res["labels"].tolist()):
            boxes_list.append(self._Box(xyxy, score, cls_id))
        return [self._Result(boxes_list, self.names)]


def load_tracker(frame_rate: float):
    """Build a boxmot tracker. Default OccluBoost (best SportsMOT IDF1, occlusion
    recovery) — fixes the ID fragmentation BotSort produced. VISION_TRACKER=botsort
    to fall back. API is identical: tracker.update(dets, img)."""
    import boxmot.trackers as bt  # type: ignore
    name = os.environ.get("VISION_TRACKER", "occluboost").lower()
    tracker_cls = {"occluboost": getattr(bt, "OccluBoost", None),
                   "botsort": getattr(bt, "BotSort", None),
                   "boosttrack": getattr(bt, "BoostTrack", None),
                   "hybridsort": getattr(bt, "HybridSort", None)}.get(name)
    if tracker_cls is None:
        raise RuntimeError(f"unknown tracker {name!r}; pip install boxmot")
    # ponytail: ReID optional. Pass the *backend* (ReID(...).model, has get_features),
    # not the high-level ReID wrapper (only preprocess/process/postprocess) — the
    # wrapper raised "'ReID' object has no attribute 'get_features'" every frame.
    use_reid = os.environ.get("VISION_REID", "0") in ("1", "true", "True")
    reid_model = None
    if use_reid:
        # ponytail: default osnet_x1_0 (stronger discrimination than x0_25) — re-merges players
        # after occlusion/overlap where IoU association fails. boxmot auto-downloads on first use.
        from boxmot.reid.core.reid import ReID  # type: ignore
        dev = os.environ.get("VISION_DEVICE", "0")
        reid_name = os.environ.get("VISION_REID_MODEL", "osnet_x1_0_msmt17.pt")
        reid_model = ReID(reid_name, device=dev, half=True).model
    # ponytail: both trackers accept reid_model + frame_rate; rely on their tuned SOTA defaults.
    # OccluBoost-specific knobs only applied when that tracker is chosen:
    #   - recovery_appearance_thresh: default 0.99 is so strict the occlusion-recovery pass
    #     almost never fires; 0.6 actually reconnects fragmented tracklets (needs ReID on).
    #   - confirm_hits: consecutive hits to confirm a track; 3 kills 1-2 frame ghost tracks.
    # with_reid=True MUST be passed explicitly — boxmot loads the model but leaves ReID
    # association OFF by default (with_reid=False), so passing reid_model alone is a no-op.
    kwargs: dict[str, object] = {"reid_model": reid_model, "frame_rate": int(frame_rate) if frame_rate else 30}
    if use_reid:
        kwargs["with_reid"] = True
    if name == "occluboost":
        # ponytail: overlap → new id → never recovers. Three gates fix it (all need ReID on):
        #   - recovery_iou_thresh: default 0.1 too strict when KF prediction drifts in fast motion.
        #   - gta_appearance_thresh: GTA is the ONLY appearance-only (no-IoU) recovery pass that
        #     reconnects lost tracks after drift — the IoU-gated recovery misses these. Lower it
        #     so same-jersey players get matched back to their original id.
        #   - second_pass: extra association round on unmatched dets/trks.
        kwargs["recovery_appearance_thresh"] = float(os.environ.get("VISION_RECOVERY_THRESH", "0.6"))
        kwargs["recovery_iou_thresh"] = float(os.environ.get("VISION_RECOVERY_IOU", "0.0"))
        kwargs["recovery_max_age"] = int(os.environ.get("VISION_RECOVERY_MAX_AGE", "8"))
        kwargs["tentative_max_age"] = int(os.environ.get("VISION_TENTATIVE_MAX_AGE", "8"))
        kwargs["gta_appearance_thresh"] = float(os.environ.get("VISION_GTA_THRESH", "0.35"))
        kwargs["use_second_pass"] = os.environ.get("VISION_SECOND_PASS", "1") in ("1", "true", "True")
        kwargs["confirm_hits"] = int(os.environ.get("VISION_CONFIRM_HITS", "3"))
        # ponytail: reduce cross-player ID switches during overlap. Higher new_track_thresh
        # suppresses fragile ghost tracks that steal ids; duplicate_iou_thresh merges two boxes
        # that latch onto the same player; gta_max_gap lets GTA pull back a switched id over a
        # longer drift window. All defaults are OccluBoost-tuned; env overrides for experiments.
        kwargs["new_track_thresh"] = float(os.environ.get("VISION_NEW_TRACK_THRESH", "0.6"))
        kwargs["duplicate_iou_thresh"] = float(os.environ.get("VISION_DUP_IOU", "0.7"))
        kwargs["gta_max_gap"] = int(os.environ.get("VISION_GTA_MAX_GAP", "60"))
        # ponytail: id串号 = 球员交错时IoU关联把号码跟到错的人. ReID嵌入(球衣外观)才能区分
        # 两个位置交错的球员. lambda_emb_multiplier 放大嵌入权重压过IoU; asso_func=embedding
        # 让关联直接比较外观而非纯几何. 仅在 ReID 开启时有效.
        kwargs["lambda_emb_multiplier"] = float(os.environ.get("VISION_LAMBDA_EMB", "1.5"))
        kwargs["asso_func"] = os.environ.get("VISION_ASSO_FUNC", "iou")
    try:
        return tracker_cls(**kwargs)
    except TypeError:
        # ponytail: older boxmot signature lacks some kwargs — keep with_reid on so ReID still active.
        return tracker_cls(reid_model=reid_model, with_reid=use_reid)




def detections_from_result(result, model_names) -> tuple[np.ndarray, list[tuple[int, int, int, int, float, str]]]:
    tracker_rows = []
    passthrough = []
    for box in result.boxes:
        x1, y1, x2, y2 = [float(v) for v in box.xyxy[0].cpu().numpy()]
        score = float(box.conf[0].cpu().numpy())
        cls_id = int(box.cls[0].cpu().numpy())
        cls_name = model_names.get(cls_id, CLASS_NAMES.get(cls_id, str(cls_id)))
        if cls_name in TRACKED_CLASSES:
            tracker_rows.append([x1, y1, x2, y2, score, float(cls_id)])
        else:
            passthrough.append((int(x1), int(y1), int(x2), int(y2), score, cls_name))
    arr = np.array(tracker_rows, dtype=float) if tracker_rows else np.empty((0, 6))
    return arr, passthrough


def detections_from_rfdetr(detections, names) -> list[tuple[int, int, int, int, float, str]]:
    out = []
    if not hasattr(detections, "xyxy"):
        return out
    xyxy = detections.xyxy
    conf = getattr(detections, "confidence", None)
    cls_id_arr = getattr(detections, "class_id", None)
    n = len(xyxy)
    for i in range(n):
        x1, y1, x2, y2 = [float(v) for v in xyxy[i]]
        score = float(conf[i]) if conf is not None else 0.0
        cid = int(cls_id_arr[i]) if cls_id_arr is not None else -1
        cname = names.get(cid, str(cid)) if names else str(cid)
        out.append((int(x1), int(y1), int(x2), int(y2), score, cname))
    return out


def read_gpu_temp() -> float | None:
    if shutil.which("nvidia-smi") is None:
        return None
    try:
        r = subprocess.run(
            ["nvidia-smi", "--query-gpu=temperature.gpu", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=5,
        )
        return float(r.stdout.strip().splitlines()[0])
    except Exception:
        return None


def read_cpu_temp() -> float | None:
    base = Path("/sys/class/thermal")
    if not base.exists():
        return None
    temps = []
    for tz in base.glob("thermal_zone*/temp"):
        try:
            t = int(tz.read_text().strip())
            if t > 1000:
                t = t / 1000.0
            temps.append(t)
        except Exception:
            pass
    return max(temps) if temps else None


def throttle_if_hot() -> None:
    gpu = read_gpu_temp()
    cpu = read_cpu_temp()
    over = []
    if gpu is not None and gpu >= GPU_TEMP_LIMIT:
        over.append(f"GPU {gpu:.0f}C")
    if cpu is not None and cpu >= CPU_TEMP_LIMIT:
        over.append(f"CPU {cpu:.0f}C")
    if over:
        print(f"hot ({', '.join(over)}) >= limit, sleep {TEMP_SLEEP}s", flush=True)
        time.sleep(TEMP_SLEEP)


def write_progress(out: Path, frame_idx: int, total: int | None) -> None:
    (out / "progress.json").write_text(json.dumps({"frame_idx": frame_idx, "total": total, "ts": time.time()}))


def read_progress(out: Path) -> int:
    p = out / "progress.json"
    if not p.exists():
        return 0
    try:
        return int(json.loads(p.read_text()).get("frame_idx", 0))
    except Exception:
        return 0


def write_one(f, frame_idx: int, obj_id: int, cls_name: str, x1: int, y1: int, x2: int, y2: int, score: float) -> None:
    write_track_record(f, TrackRecord(frame_idx, obj_id, cls_name, x1, y1, x2, y2, score))


def main() -> int:
    if not VIDEO.exists():
        raise FileNotFoundError(f"video not found: {VIDEO}")
    # ponytail: ultralytics accepts short model names (e.g. yolov8n.pt) and downloads them;
    # only enforce exists() for real filesystem paths (contain a separator or existing file).
    model_is_path = "/" in str(MODEL) or "\\" in str(MODEL) or MODEL.exists()
    if model_is_path and not MODEL.exists():
        raise FileNotFoundError(f"model not found: {MODEL}")

    OUT.mkdir(parents=True, exist_ok=True)
    detector = load_detector(MODEL)

    cap = cv2.VideoCapture(str(VIDEO))
    if not cap.isOpened():
        raise RuntimeError(f"cannot open video: {VIDEO}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    n_total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    tracker = None
    if not NO_TRACK:
        try:
            tracker = load_tracker(fps)
        except RuntimeError as exc:
            print(f"tracker unavailable, falling back to detection-only: {exc}", flush=True)
    ids = SimpleIdManager()

    start_frame = read_progress(OUT) if RESUME else 0
    if start_frame:
        print(f"resume from frame {start_frame}", flush=True)

    tracks_path = OUT / "tracks.jsonl"
    write_mode = "a" if (RESUME and start_frame > 0) else "w"
    with tracks_path.open(write_mode) as f:
        frame_idx = 0
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if frame_idx < start_frame:
                frame_idx += 1
                continue
            if MAX_FRAMES and (frame_idx - start_frame) >= MAX_FRAMES:
                print(f"hit MAX_FRAMES={MAX_FRAMES} at frame {frame_idx}", flush=True)
                break
            try:
                if hasattr(detector, "predict"):
                    result = detector.predict(frame, conf=CONF, verbose=False)[0]
                    model_names = result.names
                    if tracker is not None:
                        dets, passthrough = detections_from_result(result, model_names)
                        for trk in tracker.update(dets, frame):
                            x1, y1, x2, y2, raw_id, score, cls_id = trk[:7]
                            cls_name = model_names.get(int(cls_id), CLASS_NAMES.get(int(cls_id), str(int(cls_id))))
                            obj_id = ids.get_id(cls_name, int(raw_id))
                            if obj_id is None:
                                continue
                            write_one(f, frame_idx, obj_id, cls_name, int(x1), int(y1), int(x2), int(y2), float(score))
                        for x1, y1, x2, y2, score, cls_name in passthrough:
                            if cls_name in BALL_ALIASES:
                                write_one(f, frame_idx, 0, cls_name, x1, y1, x2, y2, score)
                    else:
                        _, passthrough = detections_from_result(result, model_names)
                        for x1, y1, x2, y2, score, cls_name in passthrough:
                            if cls_name in BALL_ALIASES:
                                write_one(f, frame_idx, 0, cls_name, x1, y1, x2, y2, score)
                            elif cls_name in TRACKED_CLASSES:
                                write_one(f, frame_idx, -1, cls_name, x1, y1, x2, y2, score)
                else:
                    rfdetr_dets = detector.predict(frame, threshold=CONF)
                    names = getattr(detector, "class_names", {})
                    for x1, y1, x2, y2, score, cls_name in detections_from_rfdetr(rfdetr_dets, names):
                        if cls_name in BALL_ALIASES:
                            write_one(f, frame_idx, 0, cls_name, x1, y1, x2, y2, score)
                        elif cls_name in TRACKED_CLASSES:
                            write_one(f, frame_idx, -1, cls_name, x1, y1, x2, y2, score)
            except Exception as exc:
                print(f"frame {frame_idx} failed: {exc}", flush=True)

            frame_idx += 1
            if frame_idx % PROGRESS_EVERY == 0:
                write_progress(OUT, frame_idx, n_total)
                print(f"frame {frame_idx} / {n_total} gpu={read_gpu_temp()} cpu={read_cpu_temp()}", flush=True)
                throttle_if_hot()

    write_progress(OUT, frame_idx, n_total)
    cap.release()
    n_rows = sum(1 for _ in tracks_path.open())
    print(f"tracks -> {tracks_path} (rows={n_rows})", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
