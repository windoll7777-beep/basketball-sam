"""Replay box-GT corrections onto production prefill boxes and emit TrackEval MOT GT.

用途：审核员在修正包（build_box_gt_package.py 产物）里导出的 corrections.jsonl，
按 patch-replay 哲学顺序应用到预填框上（预填永不改），合成 w1..w4 四个 seq 的
TrackEval MOT 布局 GT：<out>/<seq>/gt/gt.txt，行格式 `frame,id,x,y,w,h,-1,1,1`
（frame 为窗口内 1-indexed，id 为 gid，x,y 左上，w,h 宽高）。

Replay 语义（与修正 UI 完全一致）：
  delete  — 删该帧当前 gid 的框；modify — 改该帧当前 gid 框的位置；
  add     — 追加一个框（gid 为记录值）；relabel — old_gid 框改挂新 gid（可顺带改位置）。
  attrs   — 保存 team/role/visibility/occlusion/ghost/duplicate 属性；
  frame_status — 保存审核员已逐帧确认的证据，不改变 MOT 框。
  同一 (frame, 原 gid) 的多条 correction 按 jsonl 文件顺序依次应用。
  约定：gid 0 = uncertain（审核员拿不准身份），gid > max(identities) = 新增人物；
  无 corrections 时输出预填原样，可作 v0 基线。

Env: Python 3.9+ 标准库；本机 macOS（bb3）。
Usage:
    python3 synth_mot_gt.py --prefill /tmp/box-gt-cba-test1/prefill.json \
        --manifest /tmp/box-gt-cba-test1/manifest.json \
        --corrections corrections.jsonl --out /tmp/box-gt-cba-test1/gt-v1
    python3 synth_mot_gt.py --selftest
"""
from __future__ import annotations

import argparse
import json
import sys
import tempfile
from collections import Counter
from pathlib import Path

OPS = {"modify", "delete", "add", "relabel", "attrs", "frame_status"}
ATTR_VALUES = {
    "team": {"A", "B", "unknown"},
    "role": {"player", "referee", "staff", "other", "unknown"},
    "visibility": {"full", "partial", "unknown"},
    "occlusion": {"none", "partial", "heavy", "unknown"},
}
BOOL_ATTRS = {"ghost", "duplicate"}
DELETE_REASONS = {"duplicate", "ghost", "not_target", "other"}


def validate_attrs(attrs: object, context: str, *, require_nonempty: bool = False) -> None:
    if not isinstance(attrs, dict) or (require_nonempty and not attrs):
        qualifier = "a non-empty object" if require_nonempty else "an object"
        raise RuntimeError(f"{context}: attrs must be {qualifier}")
    unknown = set(attrs) - set(ATTR_VALUES) - BOOL_ATTRS
    if unknown:
        raise RuntimeError(f"{context}: unknown attrs {sorted(unknown)}")
    for key, allowed in ATTR_VALUES.items():
        if key in attrs and attrs[key] not in allowed:
            raise RuntimeError(
                f"{context}: invalid {key}={attrs[key]!r}; expected one of {sorted(allowed)}"
            )
    for key in BOOL_ATTRS:
        if key in attrs and not isinstance(attrs[key], bool):
            raise RuntimeError(f"{context}: {key} must be boolean")


def derive_windows(frame_indices: list[int]) -> list[tuple[str, int, int]]:
    """w1..wN from contiguous runs of sorted frame indices (same rule as the package builder)."""
    runs: list[list[int]] = []
    for f in sorted(frame_indices):
        if runs and f == runs[-1][-1] + 1:
            runs[-1].append(f)
        else:
            runs.append([f])
    return [(f"w{i}", run[0], run[-1]) for i, run in enumerate(runs, 1)]


def load_windows(path: Path) -> list[tuple[str, int, int]]:
    """Read prepared window boundaries so frames with zero prefill boxes are retained."""
    raw = json.loads(path.read_text())
    windows = []
    occupied: set[int] = set()
    for i, row in enumerate(raw.get("windows", []), 1):
        name = row.get("name") or f"w{i}"
        start, end = int(row["start"]), int(row["end"])
        if start > end:
            raise RuntimeError(f"manifest window {name}: start {start} > end {end}")
        frames = set(range(start, end + 1))
        overlap = occupied & frames
        if overlap:
            raise RuntimeError(f"manifest window {name}: overlaps frame {min(overlap)}")
        occupied.update(frames)
        windows.append((name, start, end))
    if not windows:
        raise RuntimeError(f"manifest has no windows: {path}")
    return windows


def load_prefill(path: Path) -> dict[int, list[dict]]:
    by_frame: dict[int, list[dict]] = {}
    for row_number, r in enumerate(json.loads(path.read_text()), 1):
        frame_idx = r["frame_idx"]
        boxes = by_frame.setdefault(frame_idx, [])
        box_key = r.get("box_key", f"p:{frame_idx}:{len(boxes)}")
        if any(b["box_key"] == box_key for b in boxes):
            raise RuntimeError(f"duplicate box_key {box_key!r} on frame {frame_idx}")
        attrs = {
            "team": r.get("team") or "unknown",
            "role": r.get("role") or "player",
            "visibility": "full",
            "occlusion": "none",
            "ghost": False,
            "duplicate": False,
        }
        attrs.update(r.get("attrs", {}))
        validate_attrs(attrs, f"prefill row {row_number}")
        boxes.append(
            {"box_key": box_key, "gid": r["gid"], "x1": r["x1"], "y1": r["y1"],
             "x2": r["x2"], "y2": r["y2"], "attrs": attrs}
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
        if c["op"] == "delete" and "reason" in c and c["reason"] not in DELETE_REASONS:
            raise RuntimeError(
                f"corrections line {i}: invalid delete reason {c['reason']!r}; "
                f"expected one of {sorted(DELETE_REASONS)}"
            )
        if c["op"] == "frame_status":
            if c.get("status") != "reviewed":
                raise RuntimeError(f"corrections line {i}: frame_status must be reviewed")
            continue
        if "attrs" in c:
            validate_attrs(
                c["attrs"], f"corrections line {i}", require_nonempty=c["op"] == "attrs"
            )
        elif c["op"] == "attrs":
            raise RuntimeError(f"corrections line {i}: attrs must be a non-empty object")
    return rows


def replay(prefill: dict[int, list[dict]], corrections: list[dict]) -> dict[int, list[dict]]:
    """Apply corrections in file order.

    New corrections target one concrete box through ``box_key``. Legacy logs
    without a key remain supported when the target gid is unique on the frame;
    an ambiguous legacy operation is skipped instead of editing the wrong box.
    """
    state = {f: [dict(b) for b in boxes] for f, boxes in prefill.items()}
    for i, c in enumerate(corrections, 1):
        if c["frame_idx"] not in state:
            raise RuntimeError(
                f"line {i}: frame {c['frame_idx']} is outside the prepared review windows"
            )
        boxes = state[c["frame_idx"]]
        op = c["op"]
        if op == "frame_status":
            continue
        if op == "add":
            box_key = c.get("box_key", f"a:{c['frame_idx']}:{i}")
            if any(b["box_key"] == box_key for b in boxes):
                raise RuntimeError(f"line {i}: duplicate added box_key {box_key!r}")
            boxes.append({"box_key": box_key, "gid": c["gid"], "x1": c["box"][0],
                          "y1": c["box"][1], "x2": c["box"][2], "y2": c["box"][3],
                          "attrs": dict(c.get("attrs", {}))})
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
            hit.setdefault("attrs", {}).update(c.get("attrs", {}))
            if c.get("box"):
                hit.update(x1=c["box"][0], y1=c["box"][1], x2=c["box"][2], y2=c["box"][3])
        elif op == "attrs":
            hit.setdefault("attrs", {}).update(c["attrs"])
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


def write_reviewed_state(
    state: dict[int, list[dict]], corrections: list[dict], out: Path
) -> dict[str, int]:
    """Persist dense box attributes and explicit per-frame review coverage."""
    reviewed_frames = {
        c["frame_idx"] for c in corrections
        if c["op"] == "frame_status" and c.get("status") == "reviewed"
    }
    rows = []
    for frame_idx in sorted(state):
        for box in sorted(state[frame_idx], key=lambda row: (row["gid"], row["box_key"])):
            rows.append({
                "frame_idx": frame_idx,
                "reviewed": frame_idx in reviewed_frames,
                **box,
            })
    out.mkdir(parents=True, exist_ok=True)
    reviewed_path = out / "reviewed_boxes.jsonl"
    reviewed_path.write_text("".join(json.dumps(row, sort_keys=True) + "\n" for row in rows))
    (out / "applied_corrections.jsonl").write_text(
        "".join(json.dumps(row, sort_keys=True) + "\n" for row in corrections)
    )
    deletion_reasons = Counter(
        c.get("reason", "legacy_unspecified") for c in corrections if c["op"] == "delete"
    )
    summary = {
        "frames_total": len(state),
        "frames_reviewed": len(reviewed_frames & set(state)),
        "frames_unreviewed": len(set(state) - reviewed_frames),
        "boxes": len(rows),
        "uncertain_gid_boxes": sum(row["gid"] == 0 for row in rows),
        "correction_events": len(corrections),
        "delete_events": sum(deletion_reasons.values()),
        "deletions_by_reason": dict(sorted(deletion_reasons.items())),
    }
    (out / "review_summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    return summary


def run(
    prefill_path: Path,
    corrections_path: Path | None,
    out: Path,
    manifest_path: Path | None = None,
) -> dict[str, int]:
    prefill = load_prefill(prefill_path)
    corrections = load_corrections(corrections_path)
    windows = load_windows(manifest_path) if manifest_path else derive_windows(prefill.keys())
    prepared_frames = {frame for _, start, end in windows for frame in range(start, end + 1)}
    outside = set(prefill) - prepared_frames
    if outside:
        raise RuntimeError(f"prefill contains frames outside manifest windows: {sorted(outside)[:5]}")
    for frame_idx in prepared_frames:
        prefill.setdefault(frame_idx, [])
    state = replay(prefill, corrections)
    counts = write_gt(state, windows, out)
    write_reviewed_state(state, corrections, out)
    return counts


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
        {"frame_idx": 40, "op": "attrs", "box_key": "p:40:1", "gid": 7,
         "attrs": {"team": "A", "role": "player", "visibility": "partial",
                   "occlusion": "heavy", "ghost": False, "duplicate": False}},
        {"frame_idx": 40, "op": "delete", "box_key": "p:40:2",
         "box": [60, 60, 80, 80], "gid": 2, "reason": "duplicate"},
        {"frame_idx": 40, "op": "delete", "box_key": "p:40:0",
         "box": [0, 0, 10, 10], "gid": 1, "reason": "ghost"},
        {"frame_idx": 41, "op": "add", "box_key": "a:test",
         "box": [100, 100, 150, 200], "gid": 9},
        {"frame_idx": 40, "op": "frame_status", "status": "reviewed"},
        {"frame_idx": 41, "op": "frame_status", "status": "reviewed"},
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
        reviewed = [json.loads(line) for line in (td / "out" / "reviewed_boxes.jsonl").read_text().splitlines()]
        gid7 = next(row for row in reviewed if row["gid"] == 7)
        assert gid7["reviewed"] is True
        assert gid7["attrs"] == {
            "team": "A", "role": "player", "visibility": "partial",
            "occlusion": "heavy", "ghost": False, "duplicate": False,
        }
        summary = json.loads((td / "out" / "review_summary.json").read_text())
        assert summary == {
            "boxes": 3, "frames_reviewed": 2, "frames_total": 2,
            "frames_unreviewed": 0, "uncertain_gid_boxes": 0,
            "correction_events": 8, "delete_events": 2,
            "deletions_by_reason": {"duplicate": 1, "ghost": 1},
        }
        # Exact output proves the second gid-2 duplicate, not the first, was deleted.
    print("SELFTEST OK: box-key ops, attrs, delete reasons, and review status verified on 2 frames")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prefill", type=Path)
    parser.add_argument("--manifest", type=Path,
                        help="prepare manifest; required to retain frames with zero prefill boxes")
    parser.add_argument("--corrections", type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--selftest", action="store_true")
    args = parser.parse_args()

    if args.selftest:
        selftest()
        return 0
    if not args.prefill or not args.out:
        parser.error("--prefill and --out are required (unless --selftest)")
    counts = run(args.prefill, args.corrections, args.out, args.manifest)
    for name, n in counts.items():
        print(f"{name}: {n} GT rows -> {args.out / name / 'gt' / 'gt.txt'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
