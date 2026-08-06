"""Fit an LR pair-matcher on deterministic identity features, with dirty-frame trimming.

Sequences are pooled per side (median over frames) before pair distances are
computed.  A sequence can contain "dirty" frames (another player walking into
the crop), which poisons the pooled colour.  ``trim_outlier_frames`` drops the
worst outlier frames per side before pooling.

Data sources (all under ``outputs/``):

- pairs/sequences: ``gold-cba-*/simultaneous-component-benchmark-gold-v1/``
- per-frame deterministic features: ``feature-fit/det-feats-*.jsonl``
  (test7: ``attr-pilot/det-feats-v2-test7.jsonl``)
- appearance distance (d_appr): ``feature-fit/appr-dist-*.jsonl``
  (test7: ``gold-eval-v1/kpr-evaluation.json`` temporal_pool_distance)
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[4]
OUTPUTS = REPO / "outputs"

COLOR_FIELDS = ["shoe_lab", "face_lab", "knee_lab_l", "knee_lab_r", "skin_lab", "upperarm_lab"]
PROP_FIELDS = ["prop_arm_torso", "prop_shoulder_torso", "prop_hip_shoulder", "prop_leg_torso"]
DEFAULT_FEATURES = ["d_shoe", "d_face", "d_knee_r", "d_appr"]

GAME_SOURCES = {
    "test3": {"gold": "gold-cba-test3-500", "feats": "feature-fit/det-feats-test3-gold.jsonl"},
    "test4": {"gold": "gold-cba-test4-shot4", "feats": "feature-fit/det-feats-test4-gold.jsonl"},
    "test5": {"gold": "gold-cba-test5", "feats": "feature-fit/det-feats-test5.jsonl"},
    "test6": {"gold": "gold-cba-test6", "feats": "feature-fit/det-feats-test6.jsonl"},
    "test7": {"gold": "gold-cba-test7", "feats": "attr-pilot/det-feats-v2-test7.jsonl", "appr_kpr_eval": True},
    "test8": {"gold": "gold-cba-test8", "feats": "feature-fit/det-feats-test8-gold.jsonl"},
    "test9": {"gold": "gold-cba-test9", "feats": "feature-fit/det-feats-test9-gold.jsonl"},
}
APPR_FILES = ["appr-dist-all.jsonl", "appr-dist-test4.jsonl", "appr-dist-tune-test9.jsonl"]


def _load_jsonl(path: Path) -> list[dict]:
    with open(path) as fh:
        return [json.loads(line) for line in fh if line.strip()]


def load_appr_lookup(game: str) -> dict[str, float]:
    lookup: dict[str, float] = {}
    if GAME_SOURCES[game].get("appr_kpr_eval"):
        path = OUTPUTS / GAME_SOURCES[game]["gold"] / "simultaneous-component-benchmark-gold-eval-v1" / "kpr-evaluation.json"
        for pair in json.load(open(path))["pairs"]:
            lookup[pair["pair_id"]] = pair["temporal_pool_distance"]
        return lookup
    for name in APPR_FILES:
        for row in _load_jsonl(OUTPUTS / "feature-fit" / name):
            if row["game"] == game:
                lookup[row["pair_id"]] = row["appearance_dist"]
    return lookup


def load_game_pairs(game: str) -> list[dict]:
    src = GAME_SOURCES[game]
    pkg = OUTPUTS / src["gold"] / "simultaneous-component-benchmark-gold-v1"
    seqs = {r["sequence_id"]: r["sample_ids"] for r in _load_jsonl(pkg / "sequences.jsonl")}
    feats: dict[str, dict] = {}
    for row in _load_jsonl(OUTPUTS / src["feats"]):
        feats[row["sample_id"]] = row
    appr = load_appr_lookup(game)
    pairs = []
    for pair in _load_jsonl(pkg / "private_pairs.jsonl"):
        left = [feats[s] for s in seqs[pair["left_sequence_id"]] if s in feats]
        right = [feats[s] for s in seqs[pair["right_sequence_id"]] if s in feats]
        pairs.append({
            "pair_id": pair["pair_id"],
            "game": game,
            "label": pair["label"],
            "left_rows": left,
            "right_rows": right,
            "d_appr": appr[pair["pair_id"]],
            "simultaneous_frames": pair.get("simultaneous_frames") or 0,
        })
    return pairs


def frame_abnormality(rows: list[dict]) -> list[float | None]:
    """Per-frame distance from the side median across available colour fields."""
    medians = {}
    for field in COLOR_FIELDS:
        vals = [r[field] for r in rows if r.get(field) is not None]
        if vals:
            medians[field] = np.median(np.asarray(vals, dtype=float), axis=0)
    scores: list[float | None] = []
    for row in rows:
        total, n = 0.0, 0
        for field, med in medians.items():
            if row.get(field) is not None:
                total += float(np.linalg.norm(np.asarray(row[field], dtype=float) - med))
                n += 1
        scores.append(total if n >= 4 else None)
    return scores


def trim_outlier_frames(
    rows: list[dict],
    max_drop: int = 2,
    z: float = 2.5,
    min_keep: int = 8,
) -> tuple[list[dict], list[int]]:
    """Drop up to ``max_drop`` frames whose colour signature is a MAD-outlier."""
    scores = frame_abnormality(rows)
    scored = [(i, s) for i, s in enumerate(scores) if s is not None]
    if len(scored) <= min_keep:
        return rows, []
    vals = np.asarray([s for _, s in scored])
    med = float(np.median(vals))
    mad = float(np.median(np.abs(vals - med)))
    cutoff = med + z * 1.4826 * mad if mad > 0 else med * 1.5
    outliers = sorted(((s, i) for i, s in scored if s > cutoff), reverse=True)
    drop = {i for _, i in outliers[:max_drop]}
    while len(rows) - len(drop) < min_keep and drop:
        drop.remove(min(drop, key=lambda i: scores[i]))
    kept = [r for i, r in enumerate(rows) if i not in drop]
    return kept, sorted(drop)


def pool_side(rows: list[dict]) -> dict:
    pool: dict[str, object] = {}
    for field in COLOR_FIELDS:
        vals = [r[field] for r in rows if r.get(field) is not None]
        pool[field] = np.median(np.asarray(vals, dtype=float), axis=0) if vals else None
    for field in PROP_FIELDS:
        vals = [r[field] for r in rows if r.get(field) is not None]
        pool[field] = float(np.median(vals)) if vals else None
    return pool


def _lab_dist(a, b) -> float:
    return float(np.linalg.norm(np.asarray(a, dtype=float) - np.asarray(b, dtype=float)))


def pair_distances(left: dict, right: dict, d_appr: float) -> dict[str, float]:
    out: dict[str, float] = {"d_appr": float(d_appr)}
    for name, field in (
        ("d_shoe", "shoe_lab"), ("d_face", "face_lab"), ("d_skin", "skin_lab"),
        ("d_knee_l", "knee_lab_l"), ("d_knee_r", "knee_lab_r"), ("d_upperarm", "upperarm_lab"),
    ):
        out[name] = _lab_dist(left[field], right[field]) if left[field] is not None and right[field] is not None else float("nan")
    if all(left[f] is not None and right[f] is not None for f in PROP_FIELDS):
        out["d_prop"] = _lab_dist([left[f] for f in PROP_FIELDS], [right[f] for f in PROP_FIELDS])
    else:
        out["d_prop"] = float("nan")
    return out


def build_pair_rows(pairs: list[dict], trim: bool) -> list[dict]:
    rows = []
    for pair in pairs:
        dropped = []
        left_rows, right_rows = pair["left_rows"], pair["right_rows"]
        if trim:
            left_rows, dl = trim_outlier_frames(left_rows)
            right_rows, dr = trim_outlier_frames(right_rows)
            dropped = [len(dl) + len(dr)]
        dist = pair_distances(pool_side(left_rows), pool_side(right_rows), pair["d_appr"])
        rows.append({**{k: pair[k] for k in ("pair_id", "game", "label", "simultaneous_frames")}, **dist,
                     "n_dropped": sum(dropped) if dropped else 0})
    return rows


def to_matrix(rows: list[dict], features: list[str], medians: np.ndarray | None = None):
    X = np.asarray([[r[f] for f in features] for r in rows], dtype=float)
    if medians is None:
        medians = np.nanmedian(X, axis=0)
    inds = np.where(np.isnan(X))
    X[inds] = np.take(medians, inds[1])
    y = np.asarray([1 if r["label"] == "different_identity" else 0 for r in rows])
    return X, y, medians


def errors_at(scores: np.ndarray, y: np.ndarray, thr: float) -> tuple[int, int]:
    pred_diff = scores > thr
    wrong_merge = int(np.sum((y == 1) & ~pred_diff))   # 错并: different merged
    wrong_split = int(np.sum((y == 0) & pred_diff))    # 错拆: same split
    return wrong_merge, wrong_split


def tune_threshold(scores: np.ndarray, y: np.ndarray, rule: str = "zero_merge_min_split") -> dict:
    order = np.argsort(scores)
    candidates = [scores[order[0]] - 1e-6]
    candidates += list((scores[order[:-1]] + scores[order[1:]]) / 2)
    candidates.append(scores[order[-1]] + 1e-6)
    best = None
    for thr in candidates:
        wm, ws = errors_at(scores, y, thr)
        key = (ws, -thr) if (rule == "zero_merge_min_split" and wm == 0) else None
        if rule == "zero_merge_min_split":
            key = (0, ws, -thr) if wm == 0 else (1, wm, ws)
        else:
            key = (wm + ws, -thr)
        if best is None or key < best[0]:
            best = (key, float(thr), wm, ws)
    return {"threshold": best[1], "wrong_merge": best[2], "wrong_split": best[3]}


def evaluate(scores: np.ndarray, y: np.ndarray, thr: float) -> dict:
    from sklearn.metrics import roc_auc_score
    wm, ws = errors_at(scores, y, thr)
    return {"n": int(len(y)), "n_same": int(np.sum(y == 0)), "n_diff": int(np.sum(y == 1)),
            "auc": float(roc_auc_score(y, scores)) if len(set(y)) > 1 else None,
            "wrong_merge": wm, "wrong_split": ws}


def full_decision_pred(scores: np.ndarray, sim: np.ndarray, thr: float) -> np.ndarray:
    """Full production decision: simultaneous tracks can never merge; else LR score."""
    return (sim > 0) | (scores > thr)


def errors_full(scores: np.ndarray, y: np.ndarray, sim: np.ndarray, thr: float) -> tuple[int, int]:
    pred_diff = full_decision_pred(scores, sim, thr)
    wrong_merge = int(np.sum((y == 1) & ~pred_diff))
    wrong_split = int(np.sum((y == 0) & pred_diff))
    return wrong_merge, wrong_split


def tune_threshold_full(scores: np.ndarray, y: np.ndarray, sim: np.ndarray) -> dict:
    order = np.argsort(scores)
    candidates = [scores[order[0]] - 1e-6]
    candidates += list((scores[order[:-1]] + scores[order[1:]]) / 2)
    candidates.append(scores[order[-1]] + 1e-6)
    best = None
    for thr in candidates:
        wm, ws = errors_full(scores, y, sim, thr)
        key = (0, ws, thr) if wm == 0 else (1, wm, ws)
        if best is None or key < best[0]:
            best = (key, float(thr), wm, ws)
    return {"threshold": best[1], "wrong_merge": best[2], "wrong_split": best[3]}


def evaluate_full(scores: np.ndarray, y: np.ndarray, sim: np.ndarray, thr: float) -> dict:
    wm, ws = errors_full(scores, y, sim, thr)
    return {"n": int(len(y)), "n_same": int(np.sum(y == 0)), "n_diff": int(np.sum(y == 1)),
            "wrong_merge": wm, "wrong_split": ws}


def run(args) -> dict:
    from sklearn.linear_model import LogisticRegression

    features = args.features.split(",")
    games = {g: load_game_pairs(g) for g in sorted(set(args.train + args.tune + args.eval))}
    built = {g: build_pair_rows(ps, trim=args.trim) for g, ps in games.items()}

    train_rows = [r for g in args.train for r in built[g]]
    tune_rows = [r for g in args.tune for r in built[g]]
    eval_rows = [r for g in args.eval for r in built[g]]

    Xtr, ytr, medians = to_matrix(train_rows, features)
    mu, sd = Xtr.mean(axis=0), Xtr.std(axis=0) + 1e-9
    clf = LogisticRegression(C=1.0, max_iter=1000).fit((Xtr - mu) / sd, ytr)

    def score(rows):
        X, y, _ = to_matrix(rows, features, medians)
        return clf.decision_function((X - mu) / sd), y

    tune_scores, tune_y = score(tune_rows)
    eval_scores, eval_y = score(eval_rows)

    if args.full_decision:
        tune_sim = np.asarray([r["simultaneous_frames"] for r in tune_rows])
        eval_sim = np.asarray([r["simultaneous_frames"] for r in eval_rows])
        tuned = tune_threshold_full(tune_scores, tune_y, tune_sim)
        thr = tuned["threshold"]
        report = {
            "config": {"train": args.train, "tune": args.tune, "eval": args.eval,
                       "features": features, "trim": args.trim, "full_decision": True},
            "model": {"coef": clf.coef_[0].tolist(), "intercept": float(clf.intercept_[0]),
                      "mu": mu.tolist(), "sd": sd.tolist(), "impute_median": medians.tolist()},
            "tune": {**tuned, **evaluate_full(tune_scores, tune_y, tune_sim, thr)},
            "eval": evaluate_full(eval_scores, eval_y, eval_sim, thr),
            "per_game": {g: evaluate_full(*score(built[g]),
                                          np.asarray([r["simultaneous_frames"] for r in built[g]]), thr)
                         for g in args.eval},
        }
    else:
        tuned = tune_threshold(tune_scores, tune_y, rule=args.rule)
        thr = tuned["threshold"]
        report = {
            "config": {"train": args.train, "tune": args.tune, "eval": args.eval,
                       "features": features, "trim": args.trim, "rule": args.rule},
            "model": {"coef": clf.coef_[0].tolist(), "intercept": float(clf.intercept_[0]),
                      "mu": mu.tolist(), "sd": sd.tolist(), "impute_median": medians.tolist()},
            "tune": {**tuned, **evaluate(tune_scores, tune_y, thr)},
            "eval": evaluate(eval_scores, eval_y, thr),
            "eval_oracle": tune_threshold(eval_scores, eval_y, rule=args.rule),
            "per_game": {g: evaluate(*score(built[g]), thr) for g in args.eval},
            "n_dropped_frames": int(sum(r["n_dropped"] for r in eval_rows)),
        }
    if args.inspect:
        for rows, name in ((eval_rows, "eval"),):
            X, y, _ = to_matrix(rows, features, medians)
            sc = clf.decision_function((X - mu) / sd)
            for r, s in zip(rows, sc):
                if args.inspect in r["pair_id"]:
                    report.setdefault("inspected", []).append(
                        {"pair_id": r["pair_id"], "game": r["game"], "label": r["label"],
                         "score": float(s), "n_dropped": r["n_dropped"],
                         **{f: r[f] for f in features}})
    return report


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--train", default="test3,test6", type=lambda s: s.split(","))
    ap.add_argument("--tune", default="test5,test8", type=lambda s: s.split(","))
    ap.add_argument("--eval", default="test4,test5,test7,test8,test9", type=lambda s: s.split(","))
    ap.add_argument("--features", default=",".join(DEFAULT_FEATURES))
    ap.add_argument("--trim", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--full-decision", action="store_true",
                    help="production decision: simultaneous pairs never merge, LR decides the rest")
    ap.add_argument("--rule", default="zero_merge_min_split")
    ap.add_argument("--inspect", default=None, help="pair_id substring to print scores for")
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
