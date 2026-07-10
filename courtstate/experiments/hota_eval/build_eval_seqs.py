"""Phase A — 从 clipN_tracks_window.json 生成评测用 MOT 序列目录。

每个 clip:
  gt/gt.txt          player GT 草稿 (1-indexed, MOT 格式)
  trackers/cba2_occ_rec2/data/tracks.txt  同口径 predictions (fake-GT sanity 用)

combined:
  把三 clip 拼成单一序列 (帧号连续), 供 TrackEval COMBINED_SEQ。

输出结构:
  <OUT>/clip1/gt/gt.txt
  <OUT>/clip1/trackers/cba2_occ_rec2/data/tracks.txt
  <OUT>/clip1/seqinfo.ini
  <OUT>/combined/gt/gt.txt
  <OUT>/combined/trackers/cba2_occ_rec2/data/tracks.txt
  <OUT>/combined/seqinfo.ini
  <OUT>/manifest.json

Env:
  BUILD_OUT  输出根目录, default /tmp/cba_tracking_cycle/gt/v1
  BUILD_CLIP_DIR  clipN_tracks_window.json 所在目录
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
from pathlib import Path

OUT = Path(os.environ.get("BUILD_OUT", "/tmp/cba_tracking_cycle/gt/v1"))
CLIP_DIR = Path(
    os.environ.get(
        "BUILD_CLIP_DIR",
        str(Path(__file__).parent),
    )
)
TRACKER = "cba2_occ_rec2"
CLIPS = ["clip1", "clip2", "clip3"]


def _mot_line(frame: int, oid: int, row: dict) -> str:
    x1 = float(row["x1"])
    y1 = float(row["y1"])
    w = float(row["x2"]) - x1
    h = float(row["y2"]) - y1
    # MOT: frame,id,x,y,w,h,conf,cls,vis  (GT: conf=-1,cls=1,vis=1)
    return f"{frame},{oid},{x1:.2f},{y1:.2f},{w:.2f},{h:.2f},-1.0000,1,1"


def _md5(path: Path) -> str:
    h = hashlib.md5()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _write_seq(gt_rows: list[str], tracker_rows: list[str], root: Path, name: str, n_frames: int) -> None:
    """TrackEval 原生布局: <root>/<name>/gt/gt.txt, <root>/trackers/<T>/data/<name>.txt"""
    seq_dir = root / name
    gt_dir = seq_dir / "gt"
    gt_dir.mkdir(parents=True, exist_ok=True)
    (gt_dir / "gt.txt").write_text("\n".join(gt_rows) + ("\n" if gt_rows else ""))

    trk_dir = root / "trackers" / TRACKER / "data"
    trk_dir.mkdir(parents=True, exist_ok=True)
    (trk_dir / f"{name}.txt").write_text("\n".join(tracker_rows) + ("\n" if tracker_rows else ""))

    ini = (
        f"[Sequence]\nname={name}\nimDir=img1\nframeRate=25\nseqLength={n_frames}\n"
        f"imWidth=1280\nimHeight=720\nimExt=.jpg\n"
    )
    (seq_dir / "seqinfo.ini").write_text(ini)


def _load_clip(clip: str) -> dict:
    path = CLIP_DIR / f"{clip}_tracks_window.json"
    if not path.exists():
        raise FileNotFoundError(f"{clip} window json not found: {path}")
    return json.loads(path.read_text())


def _clip_rows(payload: dict, frame_offset: int = 0) -> tuple[list[str], list[str], dict]:
    """Returns (gt_rows, pred_rows, meta). GT 和 pred 同口径 (都来自 tracks)。"""
    start = int(payload["start_frame"])
    end = int(payload["end_frame"])
    gt_rows: list[str] = []
    pred_rows: list[str] = []
    ids: set[int] = set()
    teams: dict[str, int] = {}
    for fr in payload["frames"]:
        clip_frame = int(fr["clip_frame"]) + 1 + frame_offset  # 1-indexed
        src_frame = int(fr["frame_idx"])
        for r in fr["rows"]:
            oid = int(r["obj_id"])
            line = _mot_line(clip_frame, oid, r)
            gt_rows.append(line)
            # pred 保留 conf=1 (tracks.jsonl 原 score 这里 window json 没存, 用 1)
            pred_line = line.replace(",-1.0000,", ",1.0000,")
            pred_rows.append(pred_line)
            ids.add(oid)
            t = str(r.get("team", ""))
            teams[t] = teams.get(t, 0) + 1
    meta = {
        "start_frame": start,
        "end_frame": end,
        "n_frames": end - start + 1,
        "unique_ids": len(ids),
        "team_counts": teams,
    }
    return gt_rows, pred_rows, meta


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)

    manifest: dict = {
        "clips": {},
        "source_tracks": "runs/cba2_occ_rec2/tracks.jsonl",
        "source_video": "input_video/cba_test1.mov",
        "tracker": TRACKER,
        "provenance": "tracks_window.json → MOT (半自动预标注, 未人工抽检)",
        "reviewer": "",  # 留空待人工签
        "note": "GT 身份来自 tracker predictions, 连续性未经人工抽检, needs_human",
    }

    combined_frames = 0

    for clip in CLIPS:
        payload = _load_clip(clip)
        gt_rows, pred_rows, meta = _clip_rows(payload)
        _write_seq(gt_rows, pred_rows, OUT, clip, meta["n_frames"])

        manifest["clips"][clip] = {
            **meta,
            "gt_md5": _md5(OUT / clip / "gt" / "gt.txt"),
            "tracks_md5": _md5(OUT / "trackers" / TRACKER / "data" / f"{clip}.txt"),
            "start_frame": int(payload["start_frame"]),
            "end_frame": int(payload["end_frame"]),
        }
        combined_frames += meta["n_frames"]
        print(f"{clip}: frames={meta['n_frames']} ids={meta['unique_ids']} teams={meta['team_counts']}", flush=True)

    # combined: 三 clip 帧号各自 1-indexed, offset 成 1-100, 101-200, 201-300
    combined_gt_off: list[str] = []
    combined_pred_off: list[str] = []
    offset = 0
    for clip in CLIPS:
        payload = _load_clip(clip)
        gt_rows, pred_rows, _ = _clip_rows(payload, frame_offset=offset)
        combined_gt_off.extend(gt_rows)
        combined_pred_off.extend(pred_rows)
        offset += int(payload["end_frame"]) - int(payload["start_frame"]) + 1

    _write_seq(combined_gt_off, combined_pred_off, OUT, "combined", combined_frames)
    manifest["combined"] = {
        "n_frames": combined_frames,
        "n_clips": len(CLIPS),
        "gt_md5": _md5(OUT / "combined" / "gt" / "gt.txt"),
        "tracks_md5": _md5(OUT / "trackers" / TRACKER / "data" / "combined.txt"),
    }

    man_path = OUT / "manifest.json"
    man_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2))
    print(f"manifest -> {man_path}", flush=True)
    print(f"combined frames={combined_frames} gt_lines={len(combined_gt_off)}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
