"""Demo: fully-automatic identity merge on test9 (300 frames, 24 production tracklets).

Pipeline (no human input):
1. Per-tracklet deterministic identity features: yolov8m-pose on uniformly
   sampled frames (tall boxes preferred) -> extract_deterministic_identity_features
   -> median pooling (fit_deterministic_identity_lr pool/trim protocol).
2. LR pair scorer trained per evaluate_temporal_identity_pairs protocol:
   train = test3+test6 (simultaneous-benchmark + temporal pairs),
   threshold tuned on test5+test8 temporal pairs, rule zero_merge_min_split.
3. Jersey-number lock overrides: votes-digits-flash (2-char protocol, parsed by
   read_jersey_numbers.parse_digits); a side locks when its number gets >=2
   votes with a unique argmax.  Same locked number -> merge, different -> veto.
4. Merge edges -> connected components -> identity per component -> overlay mp4.

Read-only w.r.t. gold/eval artefacts; writes only under outputs/render-demo/.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np

REPO = Path(__file__).resolve().parents[3]
TRACK_ATOMS = REPO / "courtstate" / "experiments" / "hota_eval" / "track_atoms"
HOTA_DIR = REPO / "courtstate" / "experiments" / "hota_eval"
for p in (str(TRACK_ATOMS), str(HOTA_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from extract_deterministic_identity_features import extract_observation_features  # noqa: E402
from fit_deterministic_identity_lr import (  # noqa: E402
    build_pair_rows,
    load_game_pairs,
    pair_distances,
    pool_side,
    to_matrix,
    trim_outlier_frames,
    tune_threshold,
)
from evaluate_temporal_identity_pairs import (  # noqa: E402
    DEFAULT_FEATURES,
    TRAIN_GAMES,
    TUNE_GAMES,
    load_appr_lookup,
    load_temporal_pairs,
)
from read_jersey_numbers import parse_digits  # noqa: E402

VIDEO = Path("/Users/zhangwendong/Downloads/test9.mp4")
TRACKLETS = REPO / "outputs" / "gold-cba-test9" / "production-tracklets.jsonl"
LEDGER = REPO / "outputs" / "feature-fit" / "temporal-pairs-v1" / "test9" / "ledger-with-samples.jsonl"
VOTES = REPO / "outputs" / "feature-fit" / "temporal-pairs-v1" / "test9" / "jersey-v4" / "votes-digits-flash.jsonl"
GOLD_COMPONENTS = REPO / "outputs" / "gold-cba-test9" / "components-gold-v1" / "component_tracklets.jsonl"
POSE_WEIGHTS = REPO / "yolov8m-pose.pt"
OUT_DIR = REPO / "outputs" / "render-demo"
FEATS_CACHE = OUT_DIR / "test9-pose-feats.jsonl"
RULE = os.environ.get("DEMO_RULE", "zero_merge_min_split")
_suffix = "" if RULE == "zero_merge_min_split" else f"-{RULE}"
DECISIONS_JSON = OUT_DIR / f"test9-model-decisions{_suffix}.json"
RENDER_TRACKS = OUT_DIR / f"test9-model-identity{_suffix}.tracks.jsonl"
RENDER_VIDEO = OUT_DIR / f"test9-model-identity{_suffix}.mp4"

# (ending tracklet, starting tracklet) boundary candidates, 23 pairs.
BOUNDARIES = [
    (1, 12), (5, 13), (5, 14), (12, 13), (12, 14), (13, 14), (13, 15), (13, 16),
    (13, 17), (2, 17), (2, 18), (2, 19), (18, 19), (18, 20), (7, 21), (14, 21),
    (21, 22), (17, 22), (3, 22), (15, 23), (11, 24), (19, 24), (22, 24),
]
GARBAGE = {12, 13, 21, 24}  # 1-2 frame junk detections: drawn but never feature-judged
SAMPLES_PER_TRACKLET = 12


def load_jsonl(path: Path) -> list[dict]:
    with open(path) as fh:
        return [json.loads(line) for line in fh if line.strip()]


def load_production() -> tuple[dict[int, dict[int, dict]], dict[int, list[int]]]:
    """tracklet -> {frame_idx: row}; tracklet -> [first_frame, last_frame]."""
    obs: dict[int, dict[int, dict]] = defaultdict(dict)
    for row in load_jsonl(TRACKLETS):
        obs[row["tracklet_id"]][row["frame_idx"]] = row
    spans = {t: [min(frames), max(frames)] for t, frames in obs.items()}
    return obs, spans


def sample_frames(frames: list[tuple[int, int]], n: int = SAMPLES_PER_TRACKLET) -> list[int]:
    """Uniform frame sampling, preferring tall boxes.

    frames: [(frame_idx, box_height)] sorted by frame.  Keep the taller half
    (min 14) as candidates, then pick n evenly spaced.
    """
    if len(frames) <= n:
        return [f for f, _ in frames]
    ranked = sorted(frames, key=lambda fh: fh[1], reverse=True)[: max(14, len(frames) // 2)]
    ranked.sort(key=lambda fh: fh[0])
    idxs = np.linspace(0, len(ranked) - 1, min(n, len(ranked))).round().astype(int)
    return sorted({ranked[i][0] for i in idxs})


def extract_tracklet_features(obs: dict[int, dict[int, dict]], spans: dict[int, list[int]]) -> dict[int, list[dict]]:
    """Pose + deterministic features per tracklet (cached to FEATS_CACHE)."""
    needed = sorted({t for pair in BOUNDARIES for t in pair} - GARBAGE)
    if FEATS_CACHE.exists():
        cached: dict[int, list[dict]] = defaultdict(list)
        for row in load_jsonl(FEATS_CACHE):
            cached[row["tracklet_id"]].append(row)
        if all(t in cached for t in needed):
            print(f"features cache hit: {FEATS_CACHE}", flush=True)
            return dict(cached)

    from ultralytics import YOLO

    model = YOLO(str(POSE_WEIGHTS))
    # frame -> [(tracklet, box)] for the sampled frames
    plan: dict[int, list[tuple[int, dict]]] = defaultdict(list)
    for t in needed:
        frames = sorted(
            (f, r["y2"] - r["y1"]) for f, r in obs[t].items()
        )
        for f in sample_frames(frames):
            plan[f].append((t, obs[t][f]))

    feats: dict[int, list[dict]] = defaultdict(list)
    cap = cv2.VideoCapture(str(VIDEO))
    fi = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if fi in plan:
            fh, fw = frame.shape[:2]
            for t, row in plan[fi]:
                pad = 6
                x1 = max(0, row["x1"] - pad)
                y1 = max(0, row["y1"] - pad)
                x2 = min(fw, row["x2"] + pad)
                y2 = min(fh, row["y2"] + pad)
                crop = frame[y1:y2, x1:x2]
                if crop.size == 0:
                    continue
                result = model(crop, verbose=False)[0]
                if result.keypoints is None or len(result.keypoints.xy) == 0:
                    continue
                areas = (result.boxes.xyxy[:, 2] - result.boxes.xyxy[:, 0]) * (
                    result.boxes.xyxy[:, 3] - result.boxes.xyxy[:, 1]
                )
                best = int(areas.argmax())
                kps = result.keypoints.xy[best].tolist()
                feat = extract_observation_features(crop, kps)
                feat["tracklet_id"] = t
                feat["frame_idx"] = fi
                feats[t].append(feat)
        fi += 1
    cap.release()

    with FEATS_CACHE.open("w", encoding="utf-8") as handle:
        for t in sorted(feats):
            for row in feats[t]:
                handle.write(json.dumps(row) + "\n")
    print(f"pose+features: {sum(len(v) for v in feats.values())} observations -> {FEATS_CACHE}", flush=True)
    return dict(feats)


def train_lr():
    """evaluate_temporal_identity_pairs protocol, imported not rewritten."""
    from sklearn.linear_model import LogisticRegression

    appr = load_appr_lookup()
    train_rows = []
    for game in TRAIN_GAMES:  # test3 + test6: simultaneous-benchmark AND temporal pairs
        train_rows += build_pair_rows(load_game_pairs(game), trim=True)
        train_rows += build_pair_rows(load_temporal_pairs(game, appr), trim=True)
    tune_rows = [r for g in TUNE_GAMES for r in build_pair_rows(load_temporal_pairs(g, appr), trim=True)]

    features = list(DEFAULT_FEATURES)  # d_shoe, d_face, d_knee_r
    Xtr, ytr, medians = to_matrix(train_rows, features)
    mu, sd = Xtr.mean(axis=0), Xtr.std(axis=0) + 1e-9
    clf = LogisticRegression(C=1.0, max_iter=1000).fit((Xtr - mu) / sd, ytr)
    Xt, yt, _ = to_matrix(tune_rows, features, medians)
    tune_scores = clf.decision_function((Xt - mu) / sd)
    tuned = tune_threshold(tune_scores, yt, rule=RULE)
    from sklearn.metrics import roc_auc_score

    auc = float(roc_auc_score(yt, tune_scores))
    print(
        f"LR trained: n_train={len(ytr)} n_tune={len(yt)} features={features} "
        f"thr={tuned['threshold']:.4f} tune_wm={tuned['wrong_merge']} tune_ws={tuned['wrong_split']} tune_auc={auc:.3f}",
        flush=True,
    )
    assert auc > 0.5, "score direction check failed: same-identity pairs must score LOW"
    return clf, features, medians, mu, sd, tuned, {"n_train": len(ytr), "n_tune": len(yt), "tune_auc": auc}


def iou(a: dict, b: dict) -> float:
    x1, y1 = max(a["x1"], b["x1"]), max(a["y1"], b["y1"])
    x2, y2 = min(a["x2"], b["x2"]), min(a["y2"], b["y2"])
    inter = max(0, x2 - x1) * max(0, y2 - y1)
    if inter == 0:
        return 0.0
    area_a = (a["x2"] - a["x1"]) * (a["y2"] - a["y1"])
    area_b = (b["x2"] - b["x1"]) * (b["y2"] - b["y1"])
    return inter / (area_a + area_b - inter)


def map_sides_to_tracklets(obs: dict[int, dict[int, dict]]) -> dict[str, int | None]:
    """'atom-id::left/right' -> production tracklet via box IoU voting."""
    mapping: dict[str, int | None] = {}
    for row in load_jsonl(LEDGER):
        atom = row["review_id"]
        for side in ("left", "right"):
            observations = row[side].get("observations", [])
            tally: Counter[int] = Counter()
            step = max(1, len(observations) // 25)
            for ob in observations[::step]:
                for t, frames in obs.items():
                    prod_row = frames.get(ob["frame_idx"])
                    if prod_row is not None and iou(prod_row, ob) >= 0.5:
                        tally[t] += 1
            key = f"{atom}::{side}"
            mapping[key] = tally.most_common(1)[0][0] if tally and tally.most_common(1)[0][1] >= 3 else None
    return mapping


def locked_number(votes: list[int], min_votes: int = 2) -> int | None:
    """Unique-argmax lock: top number needs >= min_votes and no tie."""
    valid = [n for n in votes if n >= 0]
    if not valid:
        return None
    top = Counter(valid).most_common(2)
    if top[0][1] < min_votes or (len(top) > 1 and top[1][1] == top[0][1]):
        return None
    return top[0][0]


def jersey_locks(side_map: dict[str, int | None]) -> tuple[dict[int, int | None], dict[str, dict]]:
    """Aggregate digit votes per production tracklet; lock on >=2 unique votes."""
    votes_by_tracklet: dict[int, list[int]] = defaultdict(list)
    side_detail: dict[str, dict] = {}
    for row in load_jsonl(VOTES):
        key = row["tracklet_key"]  # test9::atom-xxx::left
        atom_side = key.split("::", 1)[1]
        parsed = parse_digits(row.get("raw") or "")
        tens, ones = parsed if parsed else (None, None)
        number = 10 * tens + ones if tens is not None and ones is not None else (
            ones if ones is not None else -1
        )
        tracklet = side_map.get(atom_side)
        if tracklet is None:
            continue
        votes_by_tracklet[tracklet].append(number)
    locks: dict[int, int | None] = {}
    for t, votes in votes_by_tracklet.items():
        valid = [n for n in votes if n >= 0]
        locks[t] = locked_number(votes, min_votes=2)
        side_detail[str(t)] = {"votes": valid, "locked": locks[t]}
    return locks, side_detail


def gold_pair_label(gold: dict[int, dict[int, str | None]], a: int, b: int) -> str:
    """same/different/unknown from gold components nearest the boundary."""
    comp_a = gold.get(a, {})
    comp_b = gold.get(b, {})
    end = [c for f, c in sorted(comp_a.items(), reverse=True) if c]
    start = [c for f, c in sorted(comp_b.items()) if c]
    if not end or not start:
        return "unknown"
    return "same_identity" if end[0] == start[0] else "different_identity"


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    obs, spans = load_production()
    print(f"tracklets: {len(spans)}", flush=True)

    feats = extract_tracklet_features(obs, spans)
    clf, features, medians, mu, sd, tuned, train_info = train_lr()
    thr = tuned["threshold"]
    side_map = map_sides_to_tracklets(obs)
    locks, lock_detail = jersey_locks(side_map)
    print(f"jersey locks: { {t: n for t, n in locks.items() if n is not None} }", flush=True)

    gold: dict[int, dict[int, str | None]] = defaultdict(dict)
    for row in load_jsonl(GOLD_COMPONENTS):
        gold[row["tracklet_id"]][row["frame_idx"]] = row["identity_component_id"]

    pooled: dict[int, dict] = {}
    for t, rows in feats.items():
        kept, _ = trim_outlier_frames(rows)
        pooled[t] = pool_side(kept)

    merge_edges: list[tuple[int, int]] = []
    decisions = []
    for a, b in BOUNDARIES:
        end_f, start_f = spans[a][1], spans[b][0]
        entry: dict = {
            "pair": [a, b],
            "end_frame": end_f,
            "start_frame": start_f,
            "jersey": {"left": locks.get(a), "right": locks.get(b)},
            "gold_label": gold_pair_label(gold, a, b),
        }
        la, lb = locks.get(a), locks.get(b)
        if la is not None and lb is not None:
            entry["decision"] = "merge" if la == lb else "no_merge"
            entry["reason"] = f"jersey_lock {'same' if la == lb else 'different'} ({la} vs {lb})"
        elif a in GARBAGE or b in GARBAGE:
            entry["decision"] = "skip"
            entry["reason"] = "garbage tracklet (1-2 frames): feature judgment skipped, not merged"
        else:
            dist = pair_distances(pooled[a], pooled[b], float("nan"))
            X, _, _ = to_matrix([{**dist, "label": "same_identity"}], features, medians)
            score = float(clf.decision_function((X - mu) / sd)[0])
            entry["distances"] = {k: (None if np.isnan(v) else round(v, 2)) for k, v in dist.items()}
            entry["score"] = round(score, 4)
            entry["threshold"] = round(thr, 4)
            entry["decision"] = "merge" if score < thr else "no_merge"
            entry["reason"] = f"lr score {score:.3f} {'<' if score < thr else '>'} thr {thr:.3f}"
        if entry["decision"] == "merge":
            merge_edges.append((a, b))
        decisions.append(entry)

    # connected components over merge edges
    parent = {t: t for t in spans}

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for a, b in merge_edges:
        parent[find(a)] = find(b)
    comps: dict[int, list[int]] = defaultdict(list)
    for t in spans:
        comps[find(t)].append(t)
    ordered = sorted(comps.values(), key=lambda members: min(members))
    identity_of = {t: i + 1 for i, members in enumerate(ordered) for t in members}

    # render tracks: obj_id = model identity; garbage tracklets gray + U-prefix
    with RENDER_TRACKS.open("w", encoding="utf-8") as handle:
        for t, frames in obs.items():
            for row in frames.values():
                out = dict(row)
                if t in GARBAGE:
                    out["team"] = "U"  # gray, label shows U<tracklet_id> = unjudged junk
                else:
                    out["obj_id"] = identity_of[t]
                handle.write(json.dumps(out) + "\n")

    summary = {
        "video": str(VIDEO),
        "model": {"features": features, "threshold": thr, **train_info, "tune": tuned},
        "identities": {str(i + 1): sorted(m) for i, m in enumerate(ordered)},
        "n_identities": len(ordered),
        "jersey_locks": {str(t): n for t, n in locks.items()},
        "jersey_side_mapping": {k: v for k, v in sorted(side_map.items())},
        "jersey_tracklet_votes": lock_detail,
        "decisions": decisions,
    }
    DECISIONS_JSON.write_text(json.dumps(summary, indent=1, ensure_ascii=False) + "\n")
    print(f"decisions -> {DECISIONS_JSON}", flush=True)
    print(f"identities ({len(ordered)}): { [sorted(m) for m in ordered] }", flush=True)

    env = dict(os.environ, OVERLAY_VIDEO=str(VIDEO), OVERLAY_TRACKS=str(RENDER_TRACKS), OVERLAY_OUT=str(RENDER_VIDEO))
    subprocess.run([sys.executable, str(REPO / "courtstate" / "consumers" / "overlay_tracks.py")], env=env, check=True)

    # self-check frames for visual inspection
    cap = cv2.VideoCapture(str(RENDER_VIDEO))
    for target in (30, 150, 280):
        cap.set(cv2.CAP_PROP_POS_FRAMES, target)
        ok, frame = cap.read()
        if ok:
            cv2.imwrite(str(OUT_DIR / f"check-f{target:03d}.jpg"), frame)
    cap.release()
    print("wrote check frames f030/f150/f280", flush=True)


if __name__ == "__main__":
    main()
