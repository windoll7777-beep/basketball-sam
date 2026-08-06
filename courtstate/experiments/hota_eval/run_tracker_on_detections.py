"""Phase B — detections.jsonl → boxmot tracker → tracks.jsonl。

固定 detection cache 下跑多 tracker A/B，输出 TrackRecord schema 的 tracks.jsonl，
再用 build_eval_seqs + run_eval 对齐 v1_cleanmerge GT。

Env:
  TRACK_DET       input detections.jsonl
  TRACK_VIDEO     source video（boxmot update 需要 frame image）
  TRACK_OUT       output tracks.jsonl
  TRACKER         occluboost | botsort | boosttrack | hybridsort | ocsort ...
  TRACK_MAX_FRAMES 0=all
  TRACK_REID      0/1
  TRACK_PER_CLASS 0/1, isolate tracker state by detector class, default 0
  TRACK_NR_CLASSES detector class count, default derived from CLS_TO_ID
  TRACK_FRAME_RATE video fps override
"""
from __future__ import annotations

import json
import os
import sys
from collections.abc import Mapping
from pathlib import Path
from types import MethodType

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[3]
CONSUMERS = ROOT / "courtstate" / "consumers"
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(CONSUMERS))

from rfdetr_botsort_run import CLASS_NAMES  # noqa: E402
from bbox_overlap import intersection_over_area  # noqa: E402
from tracks_writer import TrackRecord, write_track_record  # noqa: E402


def class_tracking_kwargs(per_class: bool, nr_classes: int) -> dict[str, object]:
    if nr_classes < 1:
        raise ValueError("TRACK_NR_CLASSES must be positive")
    return {"per_class": per_class, "nr_classes": nr_classes}


def occluboost_recovery_switches(environment: Mapping[str, str]) -> dict[str, object]:
    """Return explicit recovery switches used by fixed-input ablations."""
    enabled_values = ("1", "true", "True")
    return {
        "gta_enabled": environment.get("VISION_GTA_ENABLED", "1") in enabled_values,
        "use_second_pass": environment.get("VISION_SECOND_PASS", "1") in enabled_values,
    }


def overlap_contaminated_indices(dets: np.ndarray, threshold: float) -> set[int]:
    """Return same-class detections whose crops contain another detection."""
    if threshold <= 0:
        return set()
    if threshold > 1:
        raise ValueError("VISION_REID_OVERLAP_IOA must be in (0, 1]")
    contaminated: set[int] = set()
    for left_index, left in enumerate(dets):
        for right_index in range(left_index + 1, len(dets)):
            right = dets[right_index]
            if int(left[5]) != int(right[5]):
                continue
            left_box = [int(value) for value in left[:4]]
            right_box = [int(value) for value in right[:4]]
            if max(
                intersection_over_area(left_box, right_box),
                intersection_over_area(right_box, left_box),
            ) >= threshold:
                contaminated.update((left_index, right_index))
    return contaminated


def contamination_sentinel(shape: tuple[int, ...], slot: int) -> np.ndarray:
    """Return a finite unit vector that changes across detections and frames."""
    sentinel = np.zeros(shape, dtype=float)
    sentinel.flat[slot % sentinel.size] = 1.0
    return sentinel


def install_overlap_update_guard(tracker: object) -> None:
    """Make the next appearance update skip dirty crops or initialize cleanly."""
    if bool(getattr(tracker, "_overlap_update_guard_installed", False)):
        return
    original_ams_update = tracker._ams_update

    def guarded_ams_update(self: object, track: object, det: np.ndarray) -> None:
        original_ams_update(track, det)
        contaminated = int(det[6]) in self._overlap_contaminated_indices
        if contaminated:
            def skip_once(emb: np.ndarray, alpha: float = 0.9) -> None:
                del track.update_emb

            track.update_emb = skip_once
        elif bool(getattr(track, "_appearance_untrusted", False)):
            def replace_once(emb: np.ndarray, alpha: float = 0.9) -> None:
                norm = float(np.linalg.norm(emb))
                if norm > 0:
                    track.emb = emb / norm
                    track._appearance_untrusted = False
                del track.update_emb

            track.update_emb = replace_once

    tracker._ams_update = MethodType(guarded_ams_update, tracker)
    tracker._overlap_update_guard_installed = True


def update_tracker(tracker: object, dets: np.ndarray, frame: np.ndarray) -> object:
    """Freeze appearance on overlapping crops and exclude them from recovery."""
    threshold = float(os.environ.get("VISION_REID_OVERLAP_IOA", "0"))
    if threshold <= 0 or not bool(getattr(tracker, "with_reid", False)) or not len(dets):
        return tracker.update(dets, frame)
    contaminated = overlap_contaminated_indices(dets, threshold)
    drop_overlap = os.environ.get("VISION_REID_OVERLAP_DROP", "0") in ("1", "true", "True")
    if drop_overlap and contaminated:
        clean_dets = np.delete(dets, sorted(contaminated), axis=0)
        return tracker.update(clean_dets, frame)
    embeddings = tracker.reid_model.get_features(dets[:, :4], frame)
    frame_slot = (int(getattr(tracker, "frame_count", 0)) + 1) * max(len(dets), 1)
    for index in contaminated:
        embeddings[index] = contamination_sentinel(embeddings[index].shape, frame_slot + index)
    install_overlap_update_guard(tracker)
    tracker._overlap_contaminated_indices = contaminated
    existing_tracks = {id(track) for track in tracker.trackers}
    result = tracker.update(dets, frame, embs=embeddings)
    for track in tracker.trackers:
        if id(track) not in existing_tracks and int(track.det_ind) in contaminated:
            track._appearance_untrusted = True
    return result


def load_tracker(frame_rate: float):
    """Build boxmot tracker by TRACKER env. Reuses boxmot directly (sam3_venv 19.0.0).

    occluboost 复用 consumers 的调参（env 透传），其余 tracker 走默认。
    """
    import boxmot.trackers as bt  # type: ignore
    name = os.environ.get("TRACKER", "occluboost").lower()
    table = {
        "occluboost": getattr(bt, "OccluBoost", None),
        "botsort": getattr(bt, "BotSort", None),
        "boosttrack": getattr(bt, "BoostTrack", None),
        "hybridsort": getattr(bt, "HybridSort", None),
        "ocsort": getattr(bt, "OcSort", None),
        "bytetrack": getattr(bt, "ByteTrack", None),
        "deepocsort": getattr(bt, "DeepOcSort", None),
        "strongsort": getattr(bt, "StrongSort", None),
        "sfsort": getattr(bt, "SFSORT", None),
    }
    cls = table.get(name)
    if cls is None:
        raise RuntimeError(f"unknown tracker {name!r}; available={list(table.keys())}")
    use_reid = os.environ.get("TRACK_REID", "0") in ("1", "true", "True")
    per_class = os.environ.get("TRACK_PER_CLASS", "0") in ("1", "true", "True")
    nr_classes = int(os.environ.get("TRACK_NR_CLASSES", str(max(CLS_TO_ID.values()) + 1)))
    reid_model = None
    if use_reid:
        backend = os.environ.get("TRACK_REID_BACKEND", "boxmot")
        if backend == "handcrafted":
            # 实验:手工特征 re-id(需 TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1)。
            from handcrafted_reid_backend import HandcraftedReIDBackend

            pose_weights = os.environ.get(
                "HANDCRAFTED_POSE_WEIGHTS", str(Path.home() / "basketball-sam" / "yolov8m-pose.pt")
            )
            reid_model = HandcraftedReIDBackend(
                pose_weights, device=os.environ.get("VISION_DEVICE", "0")
            )
        else:
            from boxmot.reid.core.reid import ReID  # type: ignore
            dev = os.environ.get("VISION_DEVICE", "0")
            reid_name = os.environ.get("VISION_REID_MODEL", "osnet_x1_0_msmt17.pt")
            reid_model = ReID(reid_name, device=dev, half=True).model
    kwargs: dict[str, object] = {
        "reid_model": reid_model,
        "frame_rate": int(frame_rate) if frame_rate else 30,
        **class_tracking_kwargs(per_class, nr_classes),
    }
    if use_reid:
        kwargs["with_reid"] = True
    if name == "occluboost":
        kwargs.update(occluboost_recovery_switches(os.environ))
        kwargs["recovery_appearance_thresh"] = float(os.environ.get("VISION_RECOVERY_THRESH", "0.6"))
        kwargs["recovery_iou_thresh"] = float(os.environ.get("VISION_RECOVERY_IOU", "0.0"))
        kwargs["recovery_max_age"] = int(os.environ.get("VISION_RECOVERY_MAX_AGE", "8"))
        kwargs["tentative_max_age"] = int(os.environ.get("VISION_TENTATIVE_MAX_AGE", "8"))
        kwargs["gta_appearance_thresh"] = float(os.environ.get("VISION_GTA_THRESH", "0.35"))
        kwargs["confirm_hits"] = int(os.environ.get("VISION_CONFIRM_HITS", "3"))
        kwargs["new_track_thresh"] = float(os.environ.get("VISION_NEW_TRACK_THRESH", "0.6"))
        kwargs["duplicate_iou_thresh"] = float(os.environ.get("VISION_DUP_IOU", "0.7"))
        kwargs["gta_max_gap"] = int(os.environ.get("VISION_GTA_MAX_GAP", "60"))
        kwargs["lambda_emb_multiplier"] = float(os.environ.get("VISION_LAMBDA_EMB", "1.5"))
        kwargs["asso_func"] = os.environ.get("VISION_ASSO_FUNC", "iou")
    try:
        tracker = cls(**kwargs)
    except TypeError as error:
        if per_class:
            raise RuntimeError("selected tracker does not support required per-class isolation") from error
        tracker = cls(reid_model=reid_model, with_reid=use_reid)
    if bool(getattr(tracker, "per_class", False)) != per_class:
        raise RuntimeError(f"tracker per_class state mismatch: requested={per_class}")
    return tracker

DET = Path(os.environ.get("TRACK_DET", "/tmp/cba_tracking_cycle/detections/clip1_detections.jsonl"))
VIDEO = Path(os.environ.get("TRACK_VIDEO", "courtstate/experiments/hota_eval/clip1_clip_clean.mp4"))
OUT = Path(os.environ.get("TRACK_OUT", "/tmp/cba_tracking_cycle/tracks/clip1_occluboost/tracks.jsonl"))
MAX_FRAMES = int(os.environ.get("TRACK_MAX_FRAMES", "0"))
FRAME_RATE = float(os.environ.get("TRACK_FRAME_RATE", "0"))

# detections.jsonl 存 cls 字符串；boxmot 透传 cls_id，输出时按同表反查。
CLS_TO_ID = {"basketball": 0, "net": 1, "player": 2, "referee": 3, "ball": 4}
ID_TO_CLS = {v: k for k, v in CLS_TO_ID.items()}


def load_detections(path: Path) -> dict[int, list[list[float]]]:
    """frame_idx -> list of [x1,y1,x2,y2,score,cls_id]."""
    by_frame: dict[int, list[list[float]]] = {}
    for line in path.read_text().splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        cid = CLS_TO_ID.get(r["cls"], -1)
        if cid < 0:
            continue
        fi = int(r["frame_idx"])
        by_frame.setdefault(fi, []).append(
            [float(r["x1"]), float(r["y1"]), float(r["x2"]), float(r["y2"]), float(r["score"]), float(cid)]
        )
    return by_frame


class StableIdManager:
    """1:1 (cls, raw_id) -> 输出 id，稳定单调，回收无关。"""

    def __init__(self) -> None:
        self.map: dict[tuple[str, int], int] = {}
        self.count: dict[str, int] = {}

    def get(self, cls_name: str, raw_id: int) -> int:
        key = (cls_name, raw_id)
        if key in self.map:
            return self.map[key]
        n = self.count.get(cls_name, 0) + 1
        self.count[cls_name] = n
        self.map[key] = n
        return n


def main() -> int:
    if not DET.exists():
        raise FileNotFoundError(f"detections not found: {DET}")
    if not VIDEO.exists():
        raise FileNotFoundError(f"video not found: {VIDEO}")

    OUT.parent.mkdir(parents=True, exist_ok=True)
    by_frame = load_detections(DET)

    cap = cv2.VideoCapture(str(VIDEO))
    if not cap.isOpened():
        raise RuntimeError(f"cannot open video: {VIDEO}")
    fps = FRAME_RATE or cap.get(cv2.CAP_PROP_FPS) or 30.0

    tracker = load_tracker(fps)
    ids = StableIdManager()

    rows = 0
    frame_idx = 0
    with OUT.open("w") as f:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if MAX_FRAMES and frame_idx >= MAX_FRAMES:
                break
            dets_list = by_frame.get(frame_idx, [])
            dets = np.array(dets_list, dtype=float) if dets_list else np.empty((0, 6))
            for trk in update_tracker(tracker, dets, frame):
                x1, y1, x2, y2, raw_id, score, cls_id = trk[:7]
                cls_name = ID_TO_CLS.get(int(cls_id), str(int(cls_id)))
                oid = ids.get(cls_name, int(raw_id))
                write_track_record(
                    f, TrackRecord(frame_idx, oid, cls_name, int(x1), int(y1), int(x2), int(y2), float(score))
                )
                rows += 1
            frame_idx += 1
            if frame_idx % 50 == 0:
                print(f"frame {frame_idx} rows={rows}", flush=True)
    cap.release()
    print(f"tracks -> {OUT} rows={rows}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
