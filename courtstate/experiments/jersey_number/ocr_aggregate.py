"""OCR diagnosis step 3 — aggregate predictions per tracklet, judge the gate.

Reads the predict csv (file_name, pred_number, pred_score, uncertainty) and the
diagnose_meta.json from step 1, then per obj_id shows:
- frame count
- pred_number distribution (counter)
- score mean / max
- top number and its vote share

Gate verdict (printed + written to <out>/gate_verdict.json):
  VOTABLE  — some tracklet has a clear majority number at above-noise score
  NO_SIGNAL — every tracklet全瞎猜 (score all低 / pred集中在单一号)
"""
from __future__ import annotations

import csv
import json
import os
import sys
from collections import Counter, defaultdict
from pathlib import Path

PRED_CSV = Path(os.environ.get("DIAG_PRED_CSV", "/tmp/ocr_diag/pred.csv"))
META = Path(os.environ.get("DIAG_META", "/tmp/ocr_diag/diagnose_meta.json"))
OUT_DIR = Path(os.environ.get("DIAG_OUT_DIR", "/tmp/ocr_diag"))

# gate thresholds — 松一点先看有没有信号,别误杀
SCORE_FLOOR = float(os.environ.get("DIAG_SCORE_FLOOR", "0.05"))  # 丢掉低于此 score 的帧
MAJORITY_MIN = float(os.environ.get("DIAG_MAJORITY_MIN", "0.30"))  # 某号占比 >=30% 算"有主见"


def parse_oid(fname: str) -> int:
    """'036_000007.jpg' -> 36."""
    return int(fname.split("_", 1)[0])


def main() -> int:
    if not PRED_CSV.exists():
        print(f"pred csv not found: {PRED_CSV}", file=sys.stderr)
        return 1

    per_id: dict[int, list[dict]] = defaultdict(list)
    with PRED_CSV.open() as f:
        reader = csv.DictReader(f)
        for row in reader:
            per_id[parse_oid(row["file_name"])].append({
                "frame": int(row["file_name"].split("_", 1)[1].split(".")[0]),
                "pred": row["pred_number"],
                "score": float(row["pred_score"]),
                "unc": float(row.get("uncertainty", "0") or "0"),
            })

    print(f"{'oid':>4} {'n':>4} {'top':>4} {'share':>6} {'sMean':>6} {'sMax':>6}  dist", flush=True)
    print("-" * 60, flush=True)

    votable_ids: list[int] = []
    rows_out: list[dict] = []
    for oid in sorted(per_id):
        recs = per_id[oid]
        kept = [r for r in recs if r["score"] >= SCORE_FLOOR]
        pool = kept if kept else recs  # 全低于 floor 就用全量看分布
        dist = Counter(r["pred"] for r in pool)
        top, top_n = dist.most_common(1)[0]
        share = top_n / len(pool) if pool else 0.0
        s_mean = sum(r["score"] for r in recs) / len(recs)
        s_max = max(r["score"] for r in recs)
        flag = "✓" if (share >= MAJORITY_MIN and kept) else " "
        print(f"{oid:>4} {len(recs):>4} {top:>4} {share:>5.0%} {s_mean:>6.3f} {s_max:>6.3f} {flag} "
              f"{dict(dist.most_common(4))}", flush=True)
        rows_out.append({"obj_id": oid, "n": len(recs), "top": top, "share": share,
                         "score_mean": s_mean, "score_max": s_max, "kept_after_floor": len(kept),
                         "dist": dict(dist)})
        if share >= MAJORITY_MIN and kept:
            votable_ids.append(oid)

    verdict = "VOTABLE" if votable_ids else "NO_SIGNAL"
    result = {
        "verdict": verdict,
        "score_floor": SCORE_FLOOR,
        "majority_min": MAJORITY_MIN,
        "votable_ids": votable_ids,
        "per_id": rows_out,
    }
    (OUT_DIR / "gate_verdict.json").write_text(json.dumps(result, ensure_ascii=False, indent=2))
    print("-" * 60, flush=True)
    print(f"VERDICT: {verdict}  (votable_ids={votable_ids})", flush=True)
    if verdict == "NO_SIGNAL":
        print("OCR 在本视频无可投票信号 → 时序投票救不回,停止 Phase 1。", flush=True)
    else:
        print("有信号 → 可进 Phase 1 写 jersey_vote.py。", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
