"""Evaluate the full decision function on temporal (non-simultaneous) identity pairs.

The simultaneous benchmark cannot test production merge risk (tracks visible in
the same frame can never merge).  The temporal ledger
(outputs/feature-fit/temporal-pairs-v1/) holds reviewed cross-segment pairs —
the real "player leaves, another enters" scenario.  All of them are
non-simultaneous, so the simultaneity gate passes every pair to the appearance
model.

Protocol (clean game split):
- train LR on test3+test6 (simultaneous-benchmark pairs *and* temporal pairs)
- tune threshold on test5+test8 temporal pairs
- evaluate on test7+test9 temporal pairs (unseen games)

No KPR appearance distance here (GPU-heavy); geometric deterministic features
only — d_appr is reported as NaN and excluded from the default feature set.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from fit_deterministic_identity_lr import (
    OUTPUTS,
    build_pair_rows,
    load_game_pairs,
    to_matrix,
)

TEMPORAL_DIR = OUTPUTS / "feature-fit" / "temporal-pairs-v1"
DEFAULT_FEATURES = ["d_shoe", "d_face", "d_knee_r"]
TRAIN_GAMES = ["test3", "test6"]
TUNE_GAMES = ["test5", "test8"]
EVAL_GAMES = ["test7", "test9"]


def _load_jsonl(path: Path) -> list[dict]:
    with open(path) as fh:
        return [json.loads(line) for line in fh if line.strip()]


def load_appr_lookup() -> dict[str, float]:
    path = TEMPORAL_DIR / "appr-temporal.jsonl"
    if not path.exists():
        return {}
    return {r["pair_id"]: r["d_appr"] for r in _load_jsonl(path) if r.get("d_appr") is not None}


def load_temporal_pairs(game: str, appr: dict[str, float] | None = None) -> list[dict]:
    ledger = _load_jsonl(TEMPORAL_DIR / game / "ledger-with-samples.jsonl")
    feats = {r["sample_id"]: r for r in _load_jsonl(TEMPORAL_DIR / game / "det-feats.jsonl")}
    appr = appr or {}
    pairs = []
    for row in ledger:
        left = [feats[s] for s in row["left"].get("sample_ids", []) if s in feats]
        right = [feats[s] for s in row["right"].get("sample_ids", []) if s in feats]
        if not left or not right:
            continue
        pair_id = f"{game}::{row['review_id']}"
        pairs.append({
            "pair_id": pair_id,
            "game": game,
            "label": row["label"],
            "left_rows": left,
            "right_rows": right,
            "d_appr": appr.get(pair_id, float("nan")),
            "simultaneous_frames": 0,
        })
    return pairs


def _majority_number(votes: list[int]) -> int | None:
    valid = [n for n in votes if n >= 0]
    if not valid:
        return None
    top = max(set(valid), key=valid.count)
    return top if valid.count(top) >= 2 else None


def _locked_number(votes: list[int], min_votes: int) -> int | None:
    """Unique-argmax lock: top number needs >= min_votes and no tie."""
    valid = [n for n in votes if n >= 0]
    if not valid:
        return None
    from collections import Counter

    top = Counter(valid).most_common(2)
    if top[0][1] < min_votes or (len(top) > 1 and top[1][1] == top[0][1]):
        return None
    return top[0][0]


def load_roster_side_numbers(game: str, min_votes: int = 3) -> dict[str, dict[str, int | None]]:
    """pair_id -> {"left": N|None, "right": N|None} from roster closed-set votes.

    Source: <game>/jersey-roster-exp/votes-roster-flash.jsonl (flash with the
    per-game roster in the prompt).  A roster vote counts only when at least
    one open-set model (votes-flash / votes-46v) also read a number on the
    same crop — the abstention gate that keeps forced reads on numberless
    frames out.  A side locks via _locked_number(min_votes).
    """
    roster_path = TEMPORAL_DIR / game / "jersey-roster-exp" / "votes-roster-flash.jsonl"
    if not roster_path.exists():
        return {}
    open_read_stems: set[str] = set()
    for version in ("jersey", "jersey-v2"):
        for name in ("votes-flash.jsonl", "votes-46v.jsonl"):
            path = TEMPORAL_DIR / game / version / name
            if not path.exists():
                continue
            for row in _load_jsonl(path):
                if int(row["number"]) >= 0:
                    open_read_stems.add(row["crop"].rsplit("/", 1)[-1])
    votes: dict[str, list[int]] = {}
    for row in _load_jsonl(roster_path):
        stem = row["crop"].rsplit("/", 1)[-1]
        if stem not in open_read_stems:
            continue
        number = int(row["number"])
        if number >= 0:
            votes.setdefault(row["tracklet_key"], []).append(number)
    out: dict[str, dict[str, int | None]] = {}
    for side_key, side_votes in votes.items():
        pair_id, side = side_key.rsplit("::", 1)
        out.setdefault(pair_id, {"left": None, "right": None})[side] = _locked_number(side_votes, min_votes)
    return out


def load_side_numbers(game: str) -> dict[str, dict[str, int | None]]:
    """pair_id -> {"left": N|None, "right": N|None} from dual-model vote files.

    A side number is confident only when *both* models independently reach a
    majority (>=2 agreeing votes) on the same number; model disagreement or
    single-model confidence yields None (no opinion).
    """
    per_model: list[dict[str, int | None]] = []
    jersey_dir = TEMPORAL_DIR / game / "jersey-v2"
    if not jersey_dir.exists():
        jersey_dir = TEMPORAL_DIR / game / "jersey"
    for name in ("votes-flash.jsonl", "votes-46v.jsonl"):
        path = jersey_dir / name
        votes: dict[str, list[int]] = {}
        if path.exists():
            for row in _load_jsonl(path):
                votes.setdefault(row["tracklet_key"], []).append(int(row["number"]))
        per_model.append({key: _majority_number(v) for key, v in votes.items()})
    out: dict[str, dict[str, int | None]] = {}
    for side_key in set(per_model[0]) | set(per_model[1]):
        reads = {m.get(side_key) for m in per_model}
        reads.discard(None)
        number = reads.pop() if len(reads) == 1 and all(m.get(side_key) is not None for m in per_model) else None
        pair_id, side = side_key.rsplit("::", 1)
        out.setdefault(pair_id, {"left": None, "right": None})[side] = number
    return out


def run(args) -> dict:
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score

    features = args.features.split(",")
    trim = args.trim

    # train pool: simultaneous-benchmark pairs + temporal pairs of train games
    appr = load_appr_lookup()
    train_rows = []
    for game in args.train:
        train_rows += build_pair_rows(load_game_pairs(game), trim=trim)
        train_rows += build_pair_rows(load_temporal_pairs(game, appr), trim=trim)
    tune_rows = [r for g in args.tune for r in build_pair_rows(load_temporal_pairs(g, appr), trim=trim)]
    eval_rows = [r for g in args.eval for r in build_pair_rows(load_temporal_pairs(g, appr), trim=trim)]

    veto_by_pair: dict[str, bool] = {}
    same_by_pair: dict[str, bool] = {}
    number_detail: dict[str, dict] = {}
    if args.number_veto or args.number_boost:
        loader = load_roster_side_numbers if args.number_source == "roster" else load_side_numbers
        for game in sorted(set(args.train + args.tune + args.eval)):
            for pair_id, sides in loader(game).items():
                locked = sides["left"] is not None and sides["right"] is not None
                veto_by_pair[pair_id] = locked and sides["left"] != sides["right"]
                same_by_pair[pair_id] = locked and sides["left"] == sides["right"]
                if locked:
                    number_detail[pair_id] = sides

    def veto(rows):
        return np.asarray([veto_by_pair.get(r["pair_id"], False) for r in rows])

    def same_lock(rows):
        return np.asarray([same_by_pair.get(r["pair_id"], False) for r in rows])

    def predict(rows, scores, thr):
        pred = veto(rows) | (scores > thr)
        if args.number_boost:
            pred = pred & ~same_lock(rows)
        return pred

    def errors(rows, scores, y, thr):
        pred = predict(rows, scores, thr)
        return (int(np.sum((y == 1) & ~pred)), int(np.sum((y == 0) & pred)))

    def tune(rows, scores, y):
        order = np.argsort(scores)
        candidates = [scores[order[0]] - 1e-6]
        candidates += list((scores[order[:-1]] + scores[order[1:]]) / 2)
        candidates.append(scores[order[-1]] + 1e-6)
        best = None
        for cand in candidates:
            wm, ws = errors(rows, scores, y, cand)
            key = (0, ws, -cand) if wm == 0 else (1, wm, ws)
            if best is None or key < best[0]:
                best = (key, float(cand), wm, ws)
        return {"threshold": best[1], "wrong_merge": best[2], "wrong_split": best[3]}

    Xtr, ytr, medians = to_matrix(train_rows, features)
    mu, sd = Xtr.mean(axis=0), Xtr.std(axis=0) + 1e-9
    clf = LogisticRegression(C=1.0, max_iter=1000).fit((Xtr - mu) / sd, ytr)

    def score(rows):
        X, y, _ = to_matrix(rows, features, medians)
        return clf.decision_function((X - mu) / sd), y

    tune_scores, tune_y = score(tune_rows)
    tuned = tune(tune_rows, tune_scores, tune_y)
    thr = tuned["threshold"]
    eval_scores, eval_y = score(eval_rows)
    wm, ws = errors(eval_rows, eval_scores, eval_y, thr)

    per_game = {}
    for game in args.eval:
        rows = build_pair_rows(load_temporal_pairs(game, appr), trim=trim)
        s, y = score(rows)
        gwm, gws = errors(rows, s, y, thr)
        per_game[game] = {"n": len(y), "n_same": int(np.sum(y == 0)), "n_diff": int(np.sum(y == 1)),
                          "wrong_merge": gwm, "wrong_split": gws,
                          "auc": float(roc_auc_score(y, s)) if len(set(y)) > 1 else None}

    eval_pair_labels = {r["pair_id"]: r["label"] for r in eval_rows}
    return {
        "config": {"train": args.train, "tune": args.tune, "eval": args.eval,
                   "features": features, "trim": trim, "rule": args.rule,
                   "number_veto": args.number_veto, "number_boost": args.number_boost,
                   "number_source": args.number_source},
        "model": {"coef": clf.coef_[0].tolist(), "intercept": float(clf.intercept_[0]),
                  "mu": mu.tolist(), "sd": sd.tolist()},
        "train": {"n": len(ytr), "n_same": int(np.sum(ytr == 0)), "n_diff": int(np.sum(ytr == 1))},
        "tune": {**tuned, "n": len(tune_y)},
        "eval": {"n": len(eval_y), "n_same": int(np.sum(eval_y == 0)), "n_diff": int(np.sum(eval_y == 1)),
                 "auc": float(roc_auc_score(eval_y, eval_scores)) if len(set(eval_y)) > 1 else None,
                 "wrong_merge": wm, "wrong_split": ws},
        "per_game": per_game,
        "number_conflicts": [{"pair_id": pid, "label": eval_pair_labels.get(pid), **sides}
                             for pid, sides in sorted(number_detail.items())
                             if veto_by_pair.get(pid)],
        "number_agreements": [{"pair_id": pid, "label": eval_pair_labels.get(pid), **sides}
                              for pid, sides in sorted(number_detail.items())
                              if same_by_pair.get(pid)],
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--train", default=TRAIN_GAMES, type=lambda s: s.split(","))
    ap.add_argument("--tune", default=TUNE_GAMES, type=lambda s: s.split(","))
    ap.add_argument("--eval", default=EVAL_GAMES, type=lambda s: s.split(","))
    ap.add_argument("--features", default=",".join(DEFAULT_FEATURES))
    ap.add_argument("--trim", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--rule", default="zero_merge_min_split")
    ap.add_argument("--number-veto", action="store_true",
                    help="confident different jersey numbers on the two sides force 'different'")
    ap.add_argument("--number-boost", action="store_true",
                    help="confident identical jersey numbers on the two sides force 'same'")
    ap.add_argument("--number-source", choices=["open", "roster"], default="open",
                    help="open: dual-model open-set strict majority; roster: gated closed-set flash votes")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    report = run(args)
    text = json.dumps(report, indent=1, ensure_ascii=False)
    if args.out:
        Path(args.out).write_text(text)
        print(f"wrote {args.out}")
    print(text)


if __name__ == "__main__":
    main()
