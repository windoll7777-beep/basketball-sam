"""Compute KPR appearance distance (d_appr) for temporal identity pairs.

Pools per-side KPR embeddings with the same quality/visibility weighting used
by the simultaneous benchmark evaluation, then emits one row per pair with
``d_appr = 1 - side_similarity`` for downstream LR fitting.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from evaluate_boundary_endpoint_kpr import aggregate_side, side_similarity
from fit_deterministic_identity_lr import OUTPUTS

TEMPORAL_DIR = OUTPUTS / "feature-fit" / "temporal-pairs-v1"


def _load_jsonl(path: Path) -> list[dict]:
    with open(path) as fh:
        return [json.loads(line) for line in fh if line.strip()]


def compute_game_appr(game: str) -> list[dict]:
    game_dir = TEMPORAL_DIR / game
    embeddings = {r["sample_id"]: r for r in _load_jsonl(game_dir / "kpr-embeddings.jsonl")}
    rows = []
    for pair in _load_jsonl(game_dir / "ledger-with-samples.jsonl"):
        left_ids = [s for s in pair["left"].get("sample_ids", []) if s in embeddings]
        right_ids = [s for s in pair["right"].get("sample_ids", []) if s in embeddings]
        d_appr = None
        if left_ids and right_ids:
            sim = side_similarity(aggregate_side(left_ids, embeddings),
                                  aggregate_side(right_ids, embeddings))
            d_appr = round(1.0 - sim, 6) if sim is not None else None
        rows.append({
            "pair_id": f"{game}::{pair['review_id']}",
            "game": game,
            "label": pair["label"],
            "d_appr": d_appr,
            "left_embeddings": len(left_ids),
            "right_embeddings": len(right_ids),
        })
    return rows


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--games", default="test3,test5,test6,test7,test8,test9", type=lambda s: s.split(","))
    ap.add_argument("--out", type=Path, default=TEMPORAL_DIR / "appr-temporal.jsonl")
    args = ap.parse_args()
    rows = []
    for game in args.games:
        game_rows = compute_game_appr(game)
        missing = sum(1 for r in game_rows if r["d_appr"] is None)
        print(f"{game}: pairs={len(game_rows)} d_appr_missing={missing}")
        rows += game_rows
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(json.dumps({"total": len(rows), "out": str(args.out)}))


if __name__ == "__main__":
    main()
