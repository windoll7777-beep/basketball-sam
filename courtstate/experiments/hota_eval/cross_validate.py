"""Cross-validate jersey numbers between two independent VLM readers.

A number is accepted for a tracklet only if:
  - total valid votes for it (both models pooled) >= 2, AND
  - each model produced at least one valid vote for it.
Targets single-model systematic misreads (e.g. gemini reading referee #12 as 72).

Usage: cross_validate.py <votes_a.jsonl> <votes_b.jsonl> <out_assignments.json>
"""
from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path


def load_votes(path: Path) -> dict[str, list[int]]:
    by_track: dict[str, list[int]] = defaultdict(list)
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                row = json.loads(line)
                by_track[row["tracklet_key"]].append(row["number"])
    return by_track


def choose_number(votes_a: list[int], votes_b: list[int]) -> int | None:
    """Return the unique cross-reader winner; ties remain undecided."""
    a = [n for n in votes_a if n >= 0]
    b = [n for n in votes_b if n >= 0]
    counts = Counter(a + b)
    both = [n for n in counts if n in a and n in b and counts[n] >= 2]
    if not both:
        return None
    best_count = max(counts[n] for n in both)
    winners = [n for n in both if counts[n] == best_count]
    return winners[0] if len(winners) == 1 else None


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("votes_a", type=Path)
    parser.add_argument("votes_b", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()

    votes_a = load_votes(args.votes_a)
    votes_b = load_votes(args.votes_b)
    keys = sorted(set(votes_a) | set(votes_b))

    assignments = {}
    agree_stats = Counter()
    for key in keys:
        confident = choose_number(votes_a.get(key, []), votes_b.get(key, []))
        assignments[key] = {
            "number": confident,
            "votes_gemini": votes_a.get(key, []),
            "votes_glm": votes_b.get(key, []),
        }
        agree_stats["covered" if confident is not None else "undecided"] += 1

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as handle:
        json.dump(assignments, handle, ensure_ascii=False, indent=1)
    print(json.dumps({"tracklets": len(keys), **agree_stats}, ensure_ascii=False))

    # per-crop agreement between the two readers (same manifest order)
    rows_a = [json.loads(l) for l in args.votes_a.read_text(encoding="utf-8").splitlines() if l.strip()]
    rows_b = {row["crop"]: row["number"] for row in
              (json.loads(l) for l in args.votes_b.read_text(encoding="utf-8").splitlines() if l.strip())}
    both_valid = agree = 0
    for row in rows_a:
        other = rows_b.get(row["crop"])
        if other is not None and row["number"] >= 0 and other >= 0:
            both_valid += 1
            agree += row["number"] == other
    print(json.dumps({"crops_both_valid": both_valid, "agree": agree,
                      "agree_rate": round(agree / both_valid, 3) if both_valid else None}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
