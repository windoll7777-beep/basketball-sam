"""Phase D — 逐帧 OSNet appearance embedding。

每帧所有 player bbox 用 OSNet 抽 512d embedding（boxmot ReID，GPU）。
输出 embeddings.jsonl：每 player 行加 embedding 字段。

Env:
  EMB_VIDEO     input video
  EMB_TRACKLETS tracklets_court.jsonl（含 bbox）
  EMB_OUT       embeddings.jsonl
  EMB_REID      osnet 权重名, default osnet_x1_0_msmt17.pt
  EMB_DEVICE    default cuda
"""
from __future__ import annotations

import os
import sys
# 清掉无效 CUDA_VISIBLE_DEVICES（198 环境全局设 "cuda"，导致 torch 看不到 GPU）
os.environ.pop("CUDA_VISIBLE_DEVICES", None)
os.environ["CUDA_VISIBLE_DEVICES"] = "0"

import json
from pathlib import Path

import cv2
import numpy as np

VIDEO = Path(os.environ.get("EMB_VIDEO", "input_video/cba_test3.mp4"))
TRACKLETS = Path(os.environ.get("EMB_TRACKLETS", "/tmp/cba_c/tracklets_court.jsonl"))
OUT = Path(os.environ.get("EMB_OUT", "/tmp/cba_c/embeddings.jsonl"))
REID = os.environ.get("EMB_REID", "osnet_x1_0_msmt17.pt")
DEVICE = os.environ.get("EMB_DEVICE", "0")  # boxmot 要索引，不接受 "cuda"


def main() -> int:
    if not VIDEO.exists() or not TRACKLETS.exists():
        raise FileNotFoundError("video or tracklets missing")

    from boxmot.reid.core.reid import ReID
    model = ReID(REID, device=DEVICE, half=True).model

    rows = [json.loads(l) for l in TRACKLETS.read_text().splitlines() if l.strip()]
    by_frame: dict[int, list[dict]] = {}
    for r in rows:
        by_frame.setdefault(r["frame_idx"], []).append(r)
    sorted_frames = sorted(by_frame.keys())

    cap = cv2.VideoCapture(str(VIDEO))
    if not cap.isOpened():
        raise RuntimeError(f"cannot open {VIDEO}")

    OUT.parent.mkdir(parents=True, exist_ok=True)
    n_rows = 0
    with OUT.open("w") as f:
        for fi in sorted_frames:
            cap.set(cv2.CAP_PROP_POS_FRAMES, fi)
            ok, frame = cap.read()
            if not ok:
                continue
            players = [r for r in by_frame[fi] if r.get("cls") == "player"]
            if not players:
                continue
            bboxes = np.array([[r["x1"], r["y1"], r["x2"], r["y2"]] for r in players], dtype=float)
            feats = model.get_features(bboxes, frame)
            for r, feat in zip(players, feats):
                rec = dict(r)
                rec["embedding"] = [round(float(x), 4) for x in feat]
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                n_rows += 1
            if fi % 200 == 0:
                print(f"frame {fi} players={len(players)} rows={n_rows}", flush=True)
    cap.release()
    print(f"embeddings -> {OUT} rows={n_rows}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
