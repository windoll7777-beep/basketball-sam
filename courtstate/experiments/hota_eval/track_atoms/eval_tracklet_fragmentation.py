"""Tracklet fragmentation vs gold components (tracker re-id experiment metric).

输入一份 tracklets.jsonl(生产链 schema)和金标组件
component_tracklets.jsonl,输出:
- tracklets_total / garbage(≤2 帧)数
- 组件碎片化:每个金标组件被拆成几条 tracklet(理想 1),obs 加权
- tracklet 纯度:每条 tracklet 覆盖几个金标组件(>1 = 吞并了换号)
join 用 (frame_idx, bbox) 精确匹配(组件表由同一检测链派生,逐位一致);
未 join 的组件观测计数留痕。
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


class FragError(Exception):
    """输入缺失或格式非法,失败关闭。"""


def _load_rows(path: Path, description: str) -> list[dict]:
    if not path.is_file():
        raise FragError(f"{description} is missing: {path}")
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            row = json.loads(line)
            if not isinstance(row, dict):
                raise FragError(f"{description} rows must be JSON objects")
            rows.append(row)
    return rows


def _key(row: dict) -> tuple:
    return (row.get("frame_idx"), row.get("x1"), row.get("y1"), row.get("x2"), row.get("y2"))


def fragmentation_report(
    tracklets: list[dict], components: list[dict], join_l1_tolerance: int = 8
) -> dict:
    if not tracklets:
        raise FragError("tracklets is empty")
    tracklet_obs: dict[int, int] = {}
    for row in tracklets:
        tid = row.get("tracklet_id")
        if tid is None:
            raise FragError("tracklet row lacks tracklet_id")
        tracklet_obs[tid] = tracklet_obs.get(tid, 0) + 1
    garbage = sum(1 for count in tracklet_obs.values() if count <= 2)

    lookup = {}
    by_frame: dict[int, list[dict]] = {}
    for row in tracklets:
        lookup[_key(row)] = row["tracklet_id"]
        by_frame.setdefault(row["frame_idx"], []).append(row)

    def join(row: dict) -> int | None:
        """精确 (frame,bbox) 优先;reid 跑的 KF 平滑框用 L1≤容差唯一候选兜底。"""

        tid = lookup.get(_key(row))
        if tid is not None:
            return tid
        if join_l1_tolerance <= 0:
            return None
        candidates = [
            candidate
            for candidate in by_frame.get(row["frame_idx"], [])
            if abs(candidate["x1"] - row["x1"])
            + abs(candidate["y1"] - row["y1"])
            + abs(candidate["x2"] - row["x2"])
            + abs(candidate["y2"] - row["y2"])
            <= join_l1_tolerance
        ]
        tids = {candidate["tracklet_id"] for candidate in candidates}
        return tids.pop() if len(tids) == 1 else None

    eligible = [row for row in components if row.get("identity_component_id")]
    if not eligible:
        raise FragError("no gold component observations")
    comp_tracklets: dict[str, dict[int, int]] = {}
    tracklet_comps: dict[int, set] = {}
    joined = 0
    fuzzy = 0
    for row in eligible:
        tid = join(row)
        if tid is None:
            continue
        joined += 1
        if _key(row) not in lookup:
            fuzzy += 1
        cid = row["identity_component_id"]
        comp_tracklets.setdefault(cid, {})
        comp_tracklets[cid][tid] = comp_tracklets[cid].get(tid, 0) + 1
        tracklet_comps.setdefault(tid, set()).add(cid)

    per_component = []
    for cid in sorted(comp_tracklets):
        hits = comp_tracklets[cid]
        total = sum(hits.values())
        majority = max(hits.values())
        per_component.append(
            {
                "component_id": cid,
                "majority_share": round(majority / total, 4),
                "observations": total,
                "tracklets": len(hits),
            }
        )
    fragmented = [c for c in per_component if c["tracklets"] > 1]
    impure_tracklets = sum(1 for comps in tracklet_comps.values() if len(comps) > 1)
    touched_tracklets = len(tracklet_comps)
    mean_majority = (
        round(sum(c["majority_share"] for c in per_component) / len(per_component), 4)
        if per_component
        else None
    )
    mean_tracklets = (
        round(sum(c["tracklets"] for c in per_component) / len(per_component), 4)
        if per_component
        else None
    )
    return {
        "component_fragmentation": {
            "components": len(per_component),
            "fragmented_components": len(fragmented),
            "fragmented_detail": fragmented,
            "mean_majority_share": mean_majority,
            "mean_tracklets_per_component": mean_tracklets,
        },
        "gold_join": {
            "component_observations": len(eligible),
            "fuzzy_joined": fuzzy,
            "join_l1_tolerance": join_l1_tolerance,
            "joined": joined,
        },
        "tracklet_purity": {
            "impure_tracklets_spanning_2plus_components": impure_tracklets,
            "tracklets_touching_gold": touched_tracklets,
        },
        "tracklets": {
            "garbage_le_2_frames": garbage,
            "total": len(tracklet_obs),
        },
    }


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tracklets", required=True, type=Path)
    parser.add_argument("--components", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        report = fragmentation_report(
            _load_rows(args.tracklets, "tracklets"),
            _load_rows(args.components, "components"),
        )
    except (FragError, FileNotFoundError, ValueError) as exc:
        print(str(exc), file=sys.stderr)
        return 2
    report["schema_version"] = 1
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(report["tracklets"] | {
        "fragmented": report["component_fragmentation"]["fragmented_components"],
        "impure": report["tracklet_purity"]["impure_tracklets_spanning_2plus_components"],
    }, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
