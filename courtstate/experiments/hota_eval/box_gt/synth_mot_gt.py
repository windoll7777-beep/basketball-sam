"""Replay box-GT corrections onto production prefill boxes and emit TrackEval MOT GT.

用途：审核员在修正包（build_box_gt_package.py 产物）里导出的 corrections.jsonl，
按 patch-replay 哲学顺序应用到预填框上（预填永不改），合成 w1..w4 四个 seq 的
TrackEval MOT 布局 GT：<out>/<seq>/gt/gt.txt，行格式 `frame,id,x,y,w,h,-1,1,1`
（frame 为窗口内 1-indexed，id 为 gid，x,y 左上，w,h 宽高）。

Replay 语义（与修正 UI 完全一致）：
  delete  — 删该帧当前 gid 的框；modify — 改该帧当前 gid 框的位置；
  add     — 追加一个框（gid 为记录值）；relabel — old_gid 框改挂新 gid（可顺带改位置）。
  同一 (frame, 原 gid) 的多条 correction 按 jsonl 文件顺序依次应用。
  约定：gid 0 = uncertain（审核员拿不准身份），gid > max(identities) = 新增人物；
  无 corrections 时输出预填原样，可作 v0 基线。

Env: Python 3.9+ 标准库；本机 macOS（bb3）。
Usage:
    python3 synth_mot_gt.py --prefill /tmp/box-gt-cba-test1/prefill.json \
        --corrections corrections.jsonl --out /tmp/box-gt-cba-test1/gt-v1
    python3 synth_mot_gt.py --selftest
"""
from __future__ import annotations

import argparse
import json
import sys
import tempfile
from pathlib import Path

OPS = {"modify", "delete", "add", "relabel"}


def derive_windows(frame_indices: list[int]) -> list[tuple[str, int, int]]:
    """w1..wN from contiguous runs of sorted frame indices (same rule as the package builder)."""
    runs: list[list[int]] = []
    for f in sorted(frame_indices):
        if runs and f == runs[-1][-1] + 1:
            runs[-1].append(f)
        else:
            runs.append([f])
    return [(f"w{i}", run[0], run[-1]) for i, run in enumerate(runs, 1)]


def load_prefill(path: Path) -> dict[int, list[dict]]:
    by_frame: dict[int, list[dict]] = {}
    for r in json.loads(path.read_text()):
        frame_idx = r["frame_idx"]
        boxes = by_frame.setdefault(frame_idx, [])
        box_key = r.get("box_key", f"p:{frame_idx}:{len(boxes)}")
        if any(b["box_key"] == box_key for b in boxes):
            raise RuntimeError(f"duplicate box_key {box_key!r} on frame {frame_idx}")
        boxes.append(
            {"box_key": box_key, "gid": r["gid"], "x1": r["x1"], "y1": r["y1"],
             "x2": r["x2"], "y2": r["y2"]}
        )
    return by_frame


def load_corrections(path: Path | None) -> list[dict]:
    if path is None or not path.exists():
        print(f"warn: corrections file {path} not found; emitting prefill as-is (v0 baseline)", file=sys.stderr)
        return []
    rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    for i, c in enumerate(rows, 1):
        if c.get("op") not in OPS:
            raise RuntimeError(f"corrections line {i}: unknown op {c.get('op')!r}")
        if c["op"] == "relabel" and "old_gid" not in c:
            raise RuntimeError(f"corrections line {i}: relabel requires old_gid")
    return rows


def replay(prefill: dict[int, list[dict]], corrections: list[dict]) -> dict[int, list[dict]]:
    """Apply corrections in file order.

    New corrections target one concrete box through ``box_key``. Legacy logs
    without a key remain supported when the target gid is unique on the frame;
    an ambiguous legacy operation is skipped instead of editing the wrong box.
    """
    state = {f: [dict(b) for b in boxes] for f, boxes in prefill.items()}
    for i, c in enumerate(corrections, 1):
        boxes = state.setdefault(c["frame_idx"], [])
        op = c["op"]
        if op == "add":
            box_key = c.get("box_key", f"a:{c['frame_idx']}:{i}")
            if any(b["box_key"] == box_key for b in boxes):
                raise RuntimeError(f"line {i}: duplicate added box_key {box_key!r}")
            boxes.append({"box_key": box_key, "gid": c["gid"], "x1": c["box"][0],
                          "y1": c["box"][1], "x2": c["box"][2], "y2": c["box"][3]})
            continue
        target_gid = c["old_gid"] if op == "relabel" else c["gid"]
        if c.get("box_key"):
            hits = [b for b in boxes if b["box_key"] == c["box_key"]]
        else:
            hits = [b for b in boxes if b["gid"] == target_gid]
        if len(hits) != 1:
            reason = "no target" if not hits else "ambiguous legacy target"
            print(f"warn: line {i} ({op}) {reason} for gid {target_gid} on "
                  f"frame {c['frame_idx']}; skipped", file=sys.stderr)
            continue
        hit = hits[0]
        if op == "delete":
            boxes.remove(hit)
        elif op == "modify":
            hit.update(x1=c["box"][0], y1=c["box"][1], x2=c["box"][2], y2=c["box"][3])
        elif op == "relabel":
            hit["gid"] = c["gid"]
            if c.get("box"):
                hit.update(x1=c["box"][0], y1=c["box"][1], x2=c["box"][2], y2=c["box"][3])
    return state


def write_gt(state: dict[int, list[dict]], windows: list[tuple[str, int, int]], out: Path) -> dict[str, int]:
    counts: dict[str, int] = {}
    for name, start, end in windows:
        lines = []
        for f in sorted(state):
            if not (start <= f <= end):
                continue
            for b in state[f]:
                x, y = round(b["x1"]), round(b["y1"])
                w, h = round(b["x2"]) - x, round(b["y2"]) - y
                if w <= 0 or h <= 0:
                    print(f"warn: degenerate box gid {b['gid']} frame {f}; skipped", file=sys.stderr)
                    continue
                lines.append((f - start + 1, b["gid"], f"{f - start + 1},{b['gid']},{x},{y},{w},{h},-1,1,1"))
        lines.sort()
        gt_path = out / name / "gt"
        gt_path.mkdir(parents=True, exist_ok=True)
        (gt_path / "gt.txt").write_text("".join(line + "\n" for _, _, line in lines))
        counts[name] = len(lines)
    return counts


def run(prefill_path: Path, corrections_path: Path | None, out: Path) -> dict[str, int]:
    prefill = load_prefill(prefill_path)
    corrections = load_corrections(corrections_path)
    windows = derive_windows(prefill.keys())
    state = replay(prefill, corrections)
    return write_gt(state, windows, out)


def selftest() -> None:
    """Exercise all ops and box-key targeting with a duplicate-gid prefill."""
    prefill = [
        {"frame_idx": 40, "gid": 1, "x1": 0, "y1": 0, "x2": 10, "y2": 10},
        {"frame_idx": 40, "gid": 2, "x1": 20, "y1": 20, "x2": 40, "y2": 40},
        {"frame_idx": 40, "gid": 2, "x1": 60, "y1": 60, "x2": 80, "y2": 80},
        {"frame_idx": 41, "gid": 1, "x1": 1, "y1": 1, "x2": 11, "y2": 11},
    ]
    corrections = [
        {"frame_idx": 40, "op": "modify", "box_key": "p:40:1",
         "box": [22, 24, 44, 48], "gid": 2},
        {"frame_idx": 40, "op": "relabel", "box_key": "p:40:1", "old_gid": 2, "gid": 7},
        {"frame_idx": 40, "op": "delete", "box_key": "p:40:2",
         "box": [60, 60, 80, 80], "gid": 2},
        {"frame_idx": 40, "op": "delete", "box_key": "p:40:0",
         "box": [0, 0, 10, 10], "gid": 1},
        {"frame_idx": 41, "op": "add", "box_key": "a:test",
         "box": [100, 100, 150, 200], "gid": 9},
    ]
    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        pp = td / "prefill.json"
        cp = td / "corrections.jsonl"
        pp.write_text(json.dumps(prefill))
        cp.write_text("".join(json.dumps(c) + "\n" for c in corrections))
        counts = run(pp, cp, td / "out")
        assert counts == {"w1": 3}, counts
        gt = (td / "out" / "w1" / "gt" / "gt.txt").read_text()
        expected = (
            "1,7,22,24,22,24,-1,1,1\n"   # modify+relabel: gid2 box moved, then gid -> 7
            "2,1,1,1,10,10,-1,1,1\n"     # untouched prefill on frame 41
            "2,9,100,100,50,100,-1,1,1\n"  # add on frame 41
        )
        assert gt == expected, f"gt.txt mismatch:\n{gt!r}\nexpected:\n{expected!r}"
        # Exact output proves the second gid-2 duplicate, not the first, was deleted.
    print("SELFTEST OK: box-key modify/delete/add/relabel replay verified on 2 synthetic frames")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prefill", type=Path)
    parser.add_argument("--corrections", type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--selftest", action="store_true")
    args = parser.parse_args()

    if args.selftest:
        selftest()
        return 0
    if not args.prefill or not args.out:
        parser.error("--prefill and --out are required (unless --selftest)")
    counts = run(args.prefill, args.corrections, args.out)
    for name, n in counts.items():
        print(f"{name}: {n} GT rows -> {args.out / name / 'gt' / 'gt.txt'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
