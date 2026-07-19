"""Phase C — per-shot tracker，输出 tracklets.jsonl。

读 shots.jsonl + detections.jsonl：每个 live shot 独立 tracker + 独立 id 空间，
非 live 段跳过。切镜处 online ID 必重置。

tracklet schema（design.md）：
  {shot_id, tracklet_id, frame_idx, obj_id, cls, x1,y1,x2,y2, score, team_id:null, court_x:null, court_y:null}

tracklet_id 仅 shot 内唯一；全局引用用 (shot_id, tracklet_id)。

Env:
  TS_VIDEO     input video
  TS_DETECTIONS detections.jsonl
  TS_SHOTS     shots.jsonl
  TS_OUT       tracklets.jsonl
  TS_TRACKER   default occluboost
  TS_REID      0/1
  TS_FRAME_START optional inclusive source-frame lower bound
  TS_FRAME_END optional inclusive source-frame upper bound
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[3]
CONSUMERS = ROOT / "courtstate" / "consumers"
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(CONSUMERS))

from run_tracker_on_detections import load_detections, update_tracker  # noqa: E402
from tracks_writer import TrackRecord  # noqa: E402

VIDEO = Path(os.environ.get("TS_VIDEO", "input_video/cba_test3.mp4"))
DETECTIONS = Path(os.environ.get("TS_DETECTIONS", "/tmp/cba_c/det/cba_test3_detections.jsonl"))
SHOTS = Path(os.environ.get("TS_SHOTS", "/tmp/cba_c/shots.jsonl"))
OUT = Path(os.environ.get("TS_OUT", "/tmp/cba_c/tracklets.jsonl"))
TRACKER_NAME = os.environ.get("TS_TRACKER", "occluboost")
REID_ENABLED = os.environ.get("TS_REID", "0") in ("1", "true", "True")
FRAME_START = int(os.environ.get("TS_FRAME_START", "0"))
FRAME_END = int(os.environ.get("TS_FRAME_END", str(2**31 - 1)))


def load_shots(path: Path) -> list[dict]:
    return [json.loads(ln) for ln in path.read_text().splitlines() if ln.strip()]


def intersect_shot_range(shot: dict, frame_start: int, frame_end: int) -> tuple[int, int] | None:
    if frame_start < 0 or frame_end < frame_start:
        raise ValueError("invalid source frame range")
    start = max(int(shot["start_frame"]), frame_start)
    end = min(int(shot["end_frame"]), frame_end)
    return (start, end) if start <= end else None


def tracker_environment(name: str, reid_enabled: bool) -> dict[str, str]:
    """Translate per-shot runner settings to the shared tracker contract."""
    return {"TRACKER": name, "TRACK_REID": "1" if reid_enabled else "0"}


def new_tracker(name: str, fps: float, reid_enabled: bool) -> object:
    """每个 shot 新建 tracker 实例，确保 online ID 重置。"""
    # 复用 run_tracker_on_detections 的 load_tracker（读 TRACKER env）
    from run_tracker_on_detections import load_tracker
    os.environ.update(tracker_environment(name, reid_enabled))
    return load_tracker(fps)


class ShotIdSpace:
    """单 shot 内 (cls, raw_id) -> tracklet_id，从 1 起。"""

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
    for p in (VIDEO, DETECTIONS, SHOTS):
        if not p.exists():
            raise FileNotFoundError(f"missing: {p}")

    shots = load_shots(SHOTS)
    by_frame = load_detections(DETECTIONS)

    cap = cv2.VideoCapture(str(VIDEO))
    if not cap.isOpened():
        raise RuntimeError(f"cannot open video: {VIDEO}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0

    OUT.parent.mkdir(parents=True, exist_ok=True)
    n_rows = 0
    shots_written = 0
    with OUT.open("w") as f:
        for sh in shots:
            if sh["kind"] != "live":
                # 非 live 段：跳过，tracker 不跑（design：不伪造球员记录）
                continue
            shot_id = sh["shot_id"]
            selected_range = intersect_shot_range(sh, FRAME_START, FRAME_END)
            if selected_range is None:
                continue
            start, end = selected_range
            # 定位到 start 帧
            cap.set(cv2.CAP_PROP_POS_FRAMES, start)
            tracker = new_tracker(TRACKER_NAME, fps, REID_ENABLED)
            ids = ShotIdSpace()
            for frame_idx in range(start, end + 1):
                ok, frame = cap.read()
                if not ok:
                    break
                dets_list = by_frame.get(frame_idx, [])
                dets = np.array(dets_list, dtype=float) if dets_list else np.empty((0, 6))
                for trk in update_tracker(tracker, dets, frame):
                    x1, y1, x2, y2, raw_id, score, cls_id = trk[:7]
                    from run_tracker_on_detections import ID_TO_CLS
                    cls_name = ID_TO_CLS.get(int(cls_id), str(int(cls_id)))
                    if cls_name != "player":
                        continue
                    tid = ids.get(cls_name, int(raw_id))
                    rec = {
                        "shot_id": shot_id,
                        "tracklet_id": tid,
                        "frame_idx": frame_idx,
                        "obj_id": tid,  # 兼容旧字段，= tracklet_id（shot 内）
                        "cls": cls_name,
                        "x1": int(x1), "y1": int(y1), "x2": int(x2), "y2": int(y2),
                        "score": float(score),
                        "team_id": None, "court_x": None, "court_y": None,
                    }
                    f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    n_rows += 1
            shots_written += 1
            print(f"shot{shot_id} live f{start}-{end} done (rows so far={n_rows})", flush=True)
    cap.release()
    print(
        f"tracklets -> {OUT} rows={n_rows} live_shots={shots_written} "
        f"source_range={FRAME_START}-{FRAME_END}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
