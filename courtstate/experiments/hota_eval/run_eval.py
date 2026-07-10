"""Phase 1 — 用 TrackEval 跑 HOTA/IDF1/CLEAR,输出指标 JSON。

读一个 MOT 序列目录 (含 gt/gt.txt 和 trackers/<name>/data/tracks.txt),
调 TrackEval 的 MOTChallenge 评测器,输出 HOTA/AssA/DetA/IDF1/IDsw 等。

Env:
    EVAL_SEQ_DIR   序列目录 (GT 在 <dir>/gt/gt.txt)
    EVAL_TRACKS    tracks.txt 路径 (会被软链成 tracker 辬出)
    EVAL_TRACKER   tracker 名, default "cba2_occ_rec2"
    EVAL_OUT       指标输出 JSON 路径
    TRACK_EVAL     TrackEval 仓库根, default ~/TrackEval
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np
# ponytail: TrackEval 老代码用 np.float/np.int/np.bool(np>=1.24 已删),monkeypatch 回来。
if not hasattr(np, "float"):
    np.float = np.float64
    np.int = np.int64
    np.bool = np.bool_

SEQ_DIR = Path(os.environ.get("EVAL_SEQ_DIR", "/tmp/mot/seq"))
TRACKS = Path(os.environ.get("EVAL_TRACKS", "/tmp/mot/tracks.txt"))
TRACKER = os.environ.get("EVAL_TRACKER", "cba2_occ_rec2")
SEQNAME = os.environ.get("EVAL_SEQNAME", "cba_test1")
OUT = Path(os.environ.get("EVAL_OUT", "/tmp/mot/metrics.json"))
TE_ROOT = Path(os.environ.get("TRACK_EVAL", str(Path.home() / "TrackEval")))


def main() -> int:
    # TE_ROOT 存在则插路径用源码版；否则依赖 site-packages (pip 安装)。
    if TE_ROOT.exists():
        sys.path.insert(0, str(TE_ROOT))
    else:
        try:
            import trackeval  # noqa: F401
        except ImportError:
            print(f"TrackEval not found at {TE_ROOT} nor site-packages", file=sys.stderr)
            return 1

    # build_eval_seqs.py 产出 TrackEval 原生布局:
    #   <SEQ_DIR>/<seqname>/gt/gt.txt
    #   <SEQ_DIR>/<seqname>/seqinfo.ini
    #   <SEQ_DIR>/trackers/<T>/data/<seqname>.txt
    seqname = SEQNAME
    gt_path = SEQ_DIR / seqname / "gt" / "gt.txt"
    if not gt_path.exists():
        print(f"no GT found: {gt_path}", file=sys.stderr); return 1
    tracks_path = SEQ_DIR / "trackers" / TRACKER / "data" / f"{seqname}.txt"
    if tracks_path.exists():
        pass  # build_eval_seqs 已就位
    elif TRACKS.exists():
        tracks_path.parent.mkdir(parents=True, exist_ok=True)
        if tracks_path.exists() or tracks_path.is_symlink():
            tracks_path.unlink()
        tracks_path.symlink_to(TRACKS.resolve())
    else:
        print(f"tracks not found: {tracks_path} nor {TRACKS}", file=sys.stderr); return 1

    seqmap = SEQ_DIR / "seqmaps" / "seqmap.txt"
    seqmap.parent.mkdir(parents=True, exist_ok=True)
    seqmap.write_text(f"name\n{seqname}\n")

    # seqinfo.ini (seqLength 从 tracks 最大帧推, frameRate 从视频, imw/imh 固定)
    max_frame = 0
    src_tracks = tracks_path if tracks_path.exists() else TRACKS
    for line in src_tracks.open():
        if not line.strip():
            continue
        max_frame = max(max_frame, int(line.split(",", 1)[0]))
    ini = SEQ_DIR / seqname / "seqinfo.ini"
    ini.write_text(
        "[Sequence]\n"
        f"name={seqname}\n"
        f"imDir=img1\n"
        f"frameRate=25\n"
        f"seqLength={max_frame}\n"
        "imWidth=1280\n"
        "imHeight=720\n"
        "imExt=.jpg\n"
    )

    from trackeval import Evaluator
    from trackeval.datasets import MotChallenge2DBox
    from trackeval.metrics import HOTA, CLEAR, Identity

    dataset_config = {
        "GT_FOLDER": str(SEQ_DIR), "TRACKERS_FOLDER": str(SEQ_DIR / "trackers"),
        "TRACKERS_TO_EVAL": [TRACKER], "BENCHMARK": "MOT20", "SPLIT_TO_EVAL": "train",
        "SKIP_SPLIT_FOL": True, "SEQMAP_FILE": str(seqmap),
        "DO_PREPROC": False, "PRINT_CONFIG": False,
    }
    evaluator = Evaluator({"PLOT_CURVES": False})
    dataset = MotChallenge2DBox(dataset_config)
    metrics = [HOTA(), CLEAR(), Identity()]
    raw_res, raw_msg = evaluator.evaluate([dataset], metrics)

    # 结构: res[seq]['COMBINED_SEQ'][metric_group][field]
    out = {}
    try:
        # 结构: [ds][tracker][seq][cls="pedestrian"][metric_group][field]
        # 各 field 是逐帧 numpy array,取均值转 float
        def _mean(d: dict, k: str) -> float | None:
            v = d.get(k)
            return float(v.mean()) if hasattr(v, "mean") else (float(v) if v is not None else None)

        def _first_mean(d: dict, *keys: str) -> float | None:
            for key in keys:
                if key in d:
                    return _mean(d, key)
            return None

        cls_res = raw_res["MotChallenge2DBox"][TRACKER][seqname]["pedestrian"]
        hota = cls_res["HOTA"]; clear = cls_res["CLEAR"]; ident = cls_res["Identity"]
        out = {
            "HOTA": _mean(hota, "HOTA"),
            "DetA": _mean(hota, "DetA"),
            "AssA": _mean(hota, "AssA"),
            "IDF1": _mean(ident, "IDF1"),
            "IDsw": _first_mean(clear, "IDSW", "IDs"),
            "MOTA": _mean(clear, "MOTA"),
            "MOTP": _mean(clear, "MOTP"),
            "precision": _first_mean(clear, "CLR_Pr", "precision"),
            "recall": _first_mean(clear, "CLR_Re", "recall"),
        }
    except (KeyError, TypeError) as e:
        out = {"error": str(e),
               "msg": (raw_msg[:200] if isinstance(raw_msg, str) else str(raw_msg)[:200])}

    OUT.write_text(json.dumps(out, ensure_ascii=False, indent=2))
    print("METRICS:", json.dumps(out, ensure_ascii=False), flush=True)
    print(f"-> {OUT}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
