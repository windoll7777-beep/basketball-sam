"""Phase B — 对齐 v1_cleanmerge GT 评测多 tracker。

只取 player 行（GT 是 player-only），转 MOT seq，复用 v1_cleanmerge GT，
跑 TrackEval，输出 per-tracker per-clip + combined 指标。

Env:
  ETAB_GT_ROOT   v1_cleanmerge 根
  ETAB_TRACKS    tracks 根（含 clipN_tracker/tracks.jsonl）
  ETAB_TRACKERS  逗号分隔，默认 occluboost,ocsort
  ETAB_OUT       metrics 输出 json
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

GT_ROOT = Path(os.environ.get("ETAB_GT_ROOT", "/tmp/cba_tracking_cycle/gt/v1_cleanmerge"))
TRACKS_ROOT = Path(os.environ.get("ETAB_TRACKS", "/tmp/cba_tracking_cycle/tracks"))
TRACKERS = os.environ.get("ETAB_TRACKERS", "occluboost,ocsort").split(",")
OUT = Path(os.environ.get("ETAB_OUT", "/tmp/cba_tracking_cycle/eval/ab_metrics.json"))
CLIPS = ["clip1", "clip2", "clip3"]


def tracks_to_mot_player(tracks_jsonl: Path, offset: int = 0) -> list[str]:
    """读 tracks.jsonl，只取 player，转 MOT 行（1-indexed frame, conf=1）。"""
    rows = []
    for line in tracks_jsonl.read_text().splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        if r.get("cls") != "player":
            continue
        # R8 associated tracks retain the global source frame for provenance
        # and carry clip_frame for the fixed 100-frame TrackEval sequence.
        frame = int(r.get("clip_frame", r["frame_idx"])) + 1 + offset  # 1-indexed
        oid = int(r["obj_id"])
        x1, y1 = float(r["x1"]), float(r["y1"])
        w = float(r["x2"]) - x1
        h = float(r["y2"]) - y1
        # frame,id,x,y,w,h,conf,cls,vis
        rows.append(f"{frame},{oid},{x1:.2f},{y1:.2f},{w:.2f},{h:.2f},1.0000,1,1")
    return rows


def build_seq_dir(tracker: str, tmp: Path) -> Path:
    """为 tracker 建 MOT 目录：per-clip + combined seq，复用 GT_ROOT 的 GT。"""
    seqdir = tmp / tracker
    trackers_data = seqdir / "trackers" / tracker / "data"
    trackers_data.mkdir(parents=True, exist_ok=True)
    # GT 复用 v1_cleanmerge（per-clip + combined）
    for clip in CLIPS:
        gt_src = GT_ROOT / clip / "gt" / "gt.txt"
        if gt_src.exists():
            dst_gt = seqdir / clip / "gt"
            dst_gt.mkdir(parents=True, exist_ok=True)
            dst_gt.joinpath("gt.txt").write_text(gt_src.read_text())
    # combined GT
    comb_gt_src = GT_ROOT / "combined" / "gt" / "gt.txt"
    if comb_gt_src.exists():
        dst = seqdir / "combined" / "gt"
        dst.mkdir(parents=True, exist_ok=True)
        dst.joinpath("gt.txt").write_text(comb_gt_src.read_text())

    # 每 clip 的 tracks → MOT
    for clip in CLIPS:
        tj = TRACKS_ROOT / f"{clip}_{tracker}" / "tracks.jsonl"
        if not tj.exists():
            print(f"  [warn] missing {tj}", flush=True)
            continue
        rows = tracks_to_mot_player(tj)
        (trackers_data / f"{clip}.txt").write_text("\n".join(rows) + "\n")
    # combined tracks: clip1 offset0, clip2 offset100, clip3 offset200
    combined = []
    for idx, clip in enumerate(CLIPS):
        tj = TRACKS_ROOT / f"{clip}_{tracker}" / "tracks.jsonl"
        if tj.exists():
            combined.extend(tracks_to_mot_player(tj, offset=idx * 100))
    (trackers_data / "combined.txt").write_text("\n".join(combined) + "\n")
    return seqdir


def run_eval(seqdir: Path, tracker: str, seqname: str) -> dict:
    out_json = seqdir / f"metrics_{seqname}.json"
    env = dict(os.environ,
               EVAL_SEQ_DIR=str(seqdir),
               EVAL_SEQNAME=seqname,
               EVAL_TRACKER=tracker,
               EVAL_OUT=str(out_json),
               PLOT_CURVES="False")
    r = subprocess.run([sys.executable, "run_eval.py"], env=env, capture_output=True, text=True)
    if not out_json.exists():
        return {"error": r.stderr[-500:] or r.stdout[-500:]}
    return json.loads(out_json.read_text())


def main() -> int:
    results = {}
    with tempfile.TemporaryDirectory() as t:
        tmp = Path(t)
        for tracker in TRACKERS:
            seqdir = build_seq_dir(tracker, tmp)
            results[tracker] = {}
            for seq in CLIPS + ["combined"]:
                results[tracker][seq] = run_eval(seqdir, tracker, seq)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(results, ensure_ascii=False, indent=2))
    print(json.dumps(results, ensure_ascii=False, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
