"""Phase D.3 — court projection：对 tracklets 回填 court_x/court_y + court velocity。

策略：每 live shot 抽样 N 帧算 H，取成功最多的 H 作 shot 代表（journal 2026-07-09 证 H 稳）。
对每 tracklet 首末帧 bbox 底中（脚，最稳取法）投影到 court cm。

输出 tracklets_court.jsonl：原 tracklet + court_x/court_y（每行）。
输出 court_H.jsonl：每 shot 代表 H + 采样成功率。

Env:
  CP_VIDEO     input video
  CP_TRACKLETS tracklets.jsonl
  CP_OUT       tracklets_court.jsonl
  CP_H_OUT     court_H.jsonl
  CP_MODEL     KaliCalib model_test.pth
  CP_KALI_ROOT KaliCalib 代码根
  CP_DEVICE    default cuda
  CP_SAMPLE    每 shot 采样帧数, default 5
"""
from __future__ import annotations

import json
import os
import sys
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "courtstate" / "consumers"))

VIDEO = Path(os.environ.get("CP_VIDEO", "input_video/cba_test3.mp4"))
TRACKLETS = Path(os.environ.get("CP_TRACKLETS", "/tmp/cba_c/tracklets.jsonl"))
OUT = Path(os.environ.get("CP_OUT", "/tmp/cba_c/tracklets_court.jsonl"))
H_OUT = Path(os.environ.get("CP_H_OUT", "/tmp/cba_c/court_H.jsonl"))
MODEL = os.environ.get("CP_MODEL", "/home/d0ng/kalic/2022-winners-camera-calibration-challenge/models/model_test.pth")
KALI_ROOT = os.environ.get("CP_KALI_ROOT", "/tmp/KaliCalib-main")
DEVICE = os.environ.get("CP_DEVICE", "cuda")
SAMPLE = int(os.environ.get("CP_SAMPLE", "5"))


def load_shots_and_tracklets(path: Path) -> list[dict]:
    return [json.loads(l) for l in path.read_text().splitlines() if l.strip()]


def shot_frame_range(tracklets: list[dict]) -> dict[int, tuple[int, int]]:
    by_shot: dict[int, list[int]] = defaultdict(list)
    for r in tracklets:
        by_shot[r["shot_id"]].append(r["frame_idx"])
    return {sid: (min(fs), max(fs)) for sid, fs in by_shot.items()}


def sample_H_per_shot(estimator, video: Path, shot_ranges: dict[int, tuple[int, int]], sample_n: int) -> dict:
    """每 shot 抽样 sample_n 帧算 H，选 keypoints 最多（成功最稳）的代表 H。"""
    cap = cv2.VideoCapture(str(video))
    H_by_shot: dict[int, dict] = {}
    for sid, (s, e) in shot_ranges.items():
        step = max(1, (e - s) // sample_n)
        candidates = []
        for f in range(s, e + 1, step):
            cap.set(cv2.CAP_PROP_POS_FRAMES, f)
            ok, frame = cap.read()
            if not ok:
                continue
            est = estimator.estimate(frame)
            if est.H is not None:
                candidates.append((est.n_keypoints, f, est.H.tolist() if hasattr(est.H, "tolist") else est.H))
        if candidates:
            candidates.sort(key=lambda c: -c[0])
            kp, f, H = candidates[0]
            H_by_shot[sid] = {"H": H, "ref_frame": f, "n_keypoints": kp, "n_sampled": len(candidates)}
            print(f"  shot{sid} H ok ref=f{f} kp={kp} ({len(candidates)}/{sample_n} sampled)", flush=True)
        else:
            H_by_shot[sid] = {"H": None, "ref_frame": None, "n_keypoints": 0, "n_sampled": 0}
            print(f"  shot{sid} H FAILED (0/{sample_n})", flush=True)
    cap.release()
    return H_by_shot


def main() -> int:
    if not VIDEO.exists():
        raise FileNotFoundError(f"missing: {VIDEO}")
    if not TRACKLETS.exists():
        raise FileNotFoundError(f"missing: {TRACKLETS}")
    tracklets = load_shots_and_tracklets(TRACKLETS)
    shot_ranges = shot_frame_range(tracklets)

    from kali_court import KaliCourtEstimator
    est = KaliCourtEstimator(model_path=MODEL, kalicalib_root=KALI_ROOT, device=DEVICE)

    H_by_shot = sample_H_per_shot(est, VIDEO, shot_ranges, SAMPLE)

    H_OUT.parent.mkdir(parents=True, exist_ok=True)
    with H_OUT.open("w") as f:
        for sid, h in H_by_shot.items():
            f.write(json.dumps({"shot_id": sid, **h}, ensure_ascii=False) + "\n")

    # 对每 tracklet 投影：用 shot 代表 H 投 bbox 底中
    # 注：pixel_to_court 用 _last H，这里手动用 shot H
    cap = cv2.VideoCapture(str(VIDEO))
    OUT.parent.mkdir(parents=True, exist_ok=True)
    n_with_court = 0
    with OUT.open("w") as f:
        for r in tracklets:
            H_info = H_by_shot.get(r["shot_id"])
            court_x = court_y = None
            if H_info and H_info["H"] is not None:
                H = np.asarray(H_info["H"])
                # bbox 底中
                px = (r["x1"] + r["x2"]) / 2
                py = r["y2"]
                src = np.array([[[px, py]]], dtype=np.float32)
                dst = cv2.perspectiveTransform(src, H)[0][0]
                court_x, court_y = round(float(dst[0]), 1), round(float(dst[1]), 1)
                n_with_court += 1
            rec = dict(r)
            rec["court_x"] = court_x
            rec["court_y"] = court_y
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    cap.release()
    print(f"tracklets_court -> {OUT} with_court={n_with_court}/{len(tracklets)}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
