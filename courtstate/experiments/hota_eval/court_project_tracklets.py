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
  CP_FRAME_KEY 视频取帧字段：frame_idx 或 clip_frame, default frame_idx
  CP_COURT_MARGIN_CM 球场边界安全余量, default 100
  CP_DROP_OUTSIDE 删除明确场外的 player, default 0
  CP_H_STRIDE 逐 shot 动态 H 间隔帧数；0 使用单个代表 H, default 0
  CP_OUTSIDE_TRACK_RATIO 整段判场外的最小比例, default 0.8
  CP_OUTSIDE_MIN_ROWS 整段过滤的最少行数, default 5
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
FRAME_KEY = os.environ.get("CP_FRAME_KEY", "frame_idx")
COURT_MARGIN_CM = float(os.environ.get("CP_COURT_MARGIN_CM", "100"))
DROP_OUTSIDE = os.environ.get("CP_DROP_OUTSIDE", "0") in {"1", "true", "True"}
H_STRIDE = int(os.environ.get("CP_H_STRIDE", "0"))
OUTSIDE_TRACK_RATIO = float(os.environ.get("CP_OUTSIDE_TRACK_RATIO", "0.8"))
OUTSIDE_MIN_ROWS = int(os.environ.get("CP_OUTSIDE_MIN_ROWS", "5"))


def load_shots_and_tracklets(path: Path) -> list[dict]:
    return [json.loads(l) for l in path.read_text().splitlines() if l.strip()]


def shot_frame_range(tracklets: list[dict], frame_key: str = "frame_idx") -> dict[int, tuple[int, int]]:
    if frame_key not in {"frame_idx", "clip_frame"}:
        raise ValueError(f"unsupported frame key: {frame_key}")
    by_shot: dict[int, list[int]] = defaultdict(list)
    for r in tracklets:
        by_shot[r["shot_id"]].append(r[frame_key])
    return {sid: (min(fs), max(fs)) for sid, fs in by_shot.items()}

def project_foot_to_court_status(
    H: np.ndarray, row: dict, margin_cm: float = COURT_MARGIN_CM
) -> tuple[float | None, float | None, str]:
    """Project bbox foot to court centimeters and classify inside/outside."""
    px = (row["x1"] + row["x2"]) / 2
    py = row["y2"]
    Hinv = np.linalg.inv(H)
    dst = cv2.perspectiveTransform(np.array([[[px, py]]], dtype=np.float32), Hinv)[0][0]
    court_x, court_y = float(dst[0]), float(dst[1])
    if not (-margin_cm <= court_x <= 2800 + margin_cm and -margin_cm <= court_y <= 1500 + margin_cm):
        return None, None, "outside"
    return round(court_x, 1), round(court_y, 1), "inside"

def project_foot_to_court(H: np.ndarray, row: dict, margin_cm: float = COURT_MARGIN_CM) -> tuple[float | None, float | None]:
    court_x, court_y, _ = project_foot_to_court_status(H, row, margin_cm)
    return court_x, court_y


def sample_H_per_shot(
    estimator, video: Path, shot_ranges: dict[int, tuple[int, int]], sample_n: int, h_stride: int = 0
) -> dict:
    """每 shot 抽样 sample_n 帧算 H，选 keypoints 最多（成功最稳）的代表 H。"""
    cap = cv2.VideoCapture(str(video))
    H_by_shot: dict[int, dict] = {}
    for sid, (s, e) in shot_ranges.items():
        step = h_stride or max(1, (e - s) // sample_n)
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
            keyframes = [
                {"frame_idx": frame_idx, "n_keypoints": n_keypoints, "H": candidate_H}
                for n_keypoints, frame_idx, candidate_H in sorted(candidates, key=lambda c: c[1])
            ] if h_stride else []
            H_by_shot[sid] = {
                "H": H,
                "ref_frame": f,
                "n_keypoints": kp,
                "n_sampled": len(candidates),
                "keyframes": keyframes,
            }
            print(f"  shot{sid} H ok ref=f{f} kp={kp} ({len(candidates)}/{sample_n} sampled)", flush=True)
        else:
            H_by_shot[sid] = {"H": None, "ref_frame": None, "n_keypoints": 0, "n_sampled": 0, "keyframes": []}
            print(f"  shot{sid} H FAILED (0/{sample_n})", flush=True)
    cap.release()
    return H_by_shot


def main() -> int:
    if not VIDEO.exists():
        raise FileNotFoundError(f"missing: {VIDEO}")
    if not TRACKLETS.exists():
        raise FileNotFoundError(f"missing: {TRACKLETS}")
    tracklets = load_shots_and_tracklets(TRACKLETS)
    shot_ranges = shot_frame_range(tracklets, FRAME_KEY)

    from kali_court import KaliCourtEstimator
    est = KaliCourtEstimator(model_path=MODEL, kalicalib_root=KALI_ROOT, device=DEVICE)

    H_by_shot = sample_H_per_shot(est, VIDEO, shot_ranges, SAMPLE, H_STRIDE)

    H_OUT.parent.mkdir(parents=True, exist_ok=True)
    with H_OUT.open("w") as f:
        for sid, h in H_by_shot.items():
            f.write(json.dumps({"shot_id": sid, **h}, ensure_ascii=False) + "\n")

    projected = []
    n_with_court = 0
    n_outside = 0
    for r in tracklets:
        H_info = H_by_shot.get(r["shot_id"])
        court_x = court_y = None
        court_region = "unknown"
        if H_info and H_info["H"] is not None:
            keyframes = H_info.get("keyframes") or []
            h_value = min(
                keyframes,
                key=lambda item: abs(item["frame_idx"] - r[FRAME_KEY]),
            )["H"] if keyframes else H_info["H"]
            court_x, court_y, court_region = project_foot_to_court_status(np.asarray(h_value), r)
            n_with_court += int(court_x is not None)
            n_outside += int(court_region == "outside")
        projected.append({**r, "court_x": court_x, "court_y": court_y, "court_region": court_region})

    by_tracklet: dict[tuple[int, int], list[dict]] = defaultdict(list)
    for row in projected:
        if row.get("cls") == "player":
            by_tracklet[(row["shot_id"], row["tracklet_id"])].append(row)
    drop_keys = {
        key for key, rows in by_tracklet.items()
        if len(rows) >= OUTSIDE_MIN_ROWS
        and sum(row["court_region"] == "outside" for row in rows) / len(rows) >= OUTSIDE_TRACK_RATIO
    } if DROP_OUTSIDE else set()

    OUT.parent.mkdir(parents=True, exist_ok=True)
    n_dropped = 0
    with OUT.open("w") as f:
        for rec in projected:
            if (rec["shot_id"], rec["tracklet_id"]) in drop_keys:
                n_dropped += 1
                continue
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    print(
        f"tracklets_court -> {OUT} with_court={n_with_court}/{len(tracklets)} "
        f"outside_rows={n_outside} dropped_tracks={len(drop_keys)} dropped_rows={n_dropped}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
