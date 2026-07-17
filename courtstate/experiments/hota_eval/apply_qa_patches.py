"""Phase D.4 — QA patch log + replay → corrected tracks。

patch log 是 append-only JSONL，记录人工 QA 操作（merge/split/set_global/reject）。
replay = raw global assignment + patches → corrected tracks_global。

不覆盖原始 tracks_global.jsonl，corrected 独立输出。

patch schema（design.md）：
  {"op":"merge","tracklets":[["1:4","1:9"]],"global_id":3,"operator":"...","timestamp":"...","reason":"..."}
  {"op":"split","tracklet_key":"3:5","new_global_id":12,...}
  {"op":"reject","tracklet_key":"3:5",...}   # 该 tracklet 标 rejected，不进 corrected
  {"op":"set_global","tracklet_key":"3:5","global_id":12,...}

Env:
  QA_TRACKS_GLOBAL  raw tracks_global.jsonl（自动关联结果）
  QA_PATCHES        patches.jsonl（人工操作）
  QA_OUT            corrected_tracks_global.jsonl
  QA_TRACKLETS      可选，逐帧 tracklets.jsonl
  QA_TRACKLETS_OUT  可选，回填 corrected global_id 的逐帧输出
  QA_RENUMBER       patch 后重排连续 global_id，default 1
  QA_SELFTEST=1     内置 assert self-check
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

RAW = Path(os.environ.get("QA_TRACKS_GLOBAL", "/tmp/cba_c/assoc/tracks_global.jsonl"))
PATCHES = Path(os.environ.get("QA_PATCHES", "/tmp/cba_c/assoc/patches.jsonl"))
OUT = Path(os.environ.get("QA_OUT", "/tmp/cba_c/assoc/corrected_tracks_global.jsonl"))
TRACKLETS = Path(os.environ["QA_TRACKLETS"]) if os.environ.get("QA_TRACKLETS") else None
TRACKLETS_OUT = Path(os.environ["QA_TRACKLETS_OUT"]) if os.environ.get("QA_TRACKLETS_OUT") else None
RENUMBER = os.environ.get("QA_RENUMBER", "1") in {"1", "true", "True"}


def load_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(l) for l in path.read_text().splitlines() if l.strip()]


def replay(raw: list[dict], patches: list[dict], renumber: bool = True) -> tuple[list[dict], dict]:
    """raw + patches → corrected。返回 (corrected, stats)。"""
    by_key = {r["tracklet_key"]: dict(r) for r in raw}
    stats = {"merge": 0, "split": 0, "set_global": 0, "reject": 0, "unknown_op": 0}
    rejected: set[str] = set()

    # 先应用所有 patch 更新 global_id
    for p in patches:
        op = p["op"]
        if op == "merge":
            gid = p["global_id"]
            for keys in p["tracklets"]:
                for k in keys:
                    if k in by_key:
                        by_key[k]["global_id"] = gid
            stats["merge"] += 1
        elif op == "split":
            k = p["tracklet_key"]
            if k in by_key:
                by_key[k]["global_id"] = p["new_global_id"]
            stats["split"] += 1
        elif op == "set_global":
            k = p["tracklet_key"]
            if k in by_key:
                by_key[k]["global_id"] = p["global_id"]
            stats["set_global"] += 1
        elif op == "reject":
            rejected.add(p["tracklet_key"])
            stats["reject"] += 1
        else:
            stats["unknown_op"] += 1

    # 重排 global_id 连续编号（patch 产生的任意 id 全重映射）
    used = sorted({r["global_id"] for r in by_key.values() if r["tracklet_key"] not in rejected})
    remap = {old: new for new, old in enumerate(used, start=1)} if renumber else {old: old for old in used}
    corrected = []
    for r in by_key.values():
        if r["tracklet_key"] in rejected:
            r["association_status"] = "rejected"
            continue
        r["global_id"] = remap[r["global_id"]]
        r["qa_corrected"] = any(p["op"] != "reject" for p in patches)
        corrected.append(r)
    corrected.sort(key=lambda r: (r.get("start_frame", 0), r["tracklet_key"]))
    return corrected, stats


def selftest() -> int:
    raw = [
        {"tracklet_key": "1:1", "global_id": 1, "shot_id": 1},
        {"tracklet_key": "1:2", "global_id": 2, "shot_id": 1},
        {"tracklet_key": "3:1", "global_id": 3, "shot_id": 3},
    ]
    patches = [
        {"op": "merge", "tracklets": [["1:1", "3:1"]], "global_id": 99, "operator": "t", "reason": "same player"},
        {"op": "split", "tracklet_key": "1:2", "new_global_id": 50, "operator": "t", "reason": "wrong merge"},
    ]
    corrected, stats = replay(raw, patches, RENUMBER)
    # 1:1 和 3:1 合并到同一 global
    g1 = next(r for r in corrected if r["tracklet_key"] == "1:1")["global_id"]
    g3 = next(r for r in corrected if r["tracklet_key"] == "3:1")["global_id"]
    assert g1 == g3, f"merge failed: {g1} != {g3}"
    # 1:2 split 到独立
    g2 = next(r for r in corrected if r["tracklet_key"] == "1:2")["global_id"]
    assert g2 != g1, f"split failed: {g2} == {g1}"
    assert stats["merge"] == 1 and stats["split"] == 1, f"bad stats: {stats}"
    # global_id 连续（unique 集合连续）
    gids = sorted(set(r["global_id"] for r in corrected))
    assert gids == list(range(1, len(gids) + 1)), f"not continuous: {gids}"
    print("self-check passed", flush=True)
    return 0


def main() -> int:
    if os.environ.get("QA_SELFTEST", "0") in ("1", "true", "True"):
        return selftest()
    raw = load_jsonl(RAW)
    patches = load_jsonl(PATCHES)
    corrected, stats = replay(raw, patches)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with OUT.open("w") as f:
        for r in corrected:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    if TRACKLETS and TRACKLETS_OUT:
        gid_by_key = {r["tracklet_key"]: r["global_id"] for r in corrected}
        TRACKLETS_OUT.parent.mkdir(parents=True, exist_ok=True)
        with TRACKLETS.open() as src, TRACKLETS_OUT.open("w") as dst:
            for line in src:
                if not line.strip():
                    continue
                row = json.loads(line)
                key = f"{row['shot_id']}:{row['tracklet_id']}"
                if key not in gid_by_key:
                    continue
                row["source_obj_id"] = row.get("source_obj_id", row.get("obj_id"))
                row["global_id"] = gid_by_key[key]
                row["obj_id"] = gid_by_key[key]
                row["qa_corrected"] = True
                dst.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(f"raw={len(raw)} patches={len(patches)} corrected={len(corrected)} stats={stats}", flush=True)
    print(f"-> {OUT}", flush=True)
    if TRACKLETS_OUT:
        print(f"-> {TRACKLETS_OUT}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
