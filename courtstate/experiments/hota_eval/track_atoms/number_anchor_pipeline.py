"""Number-anchored identity pipeline: jersey-number locks + appearance attach.

Generalizes the flow validated on test9 (2026-08-05/06, prototypes in
outputs/jnr-compare/scripts/test9_number_identity.py and
courtstate/experiments/hota_eval/demo_test9_identity_merge.py).  All paths are
CLI parameters; no game-specific constants.

Stages (each a function, wired to a CLI subcommand):

1. ``score-orientation``: yolov8-pose back_score for every tracklet observation
   (reuses ``score_orientation_pose.back_score``; accepts a production
   tracklets.jsonl instead of a temporal-pairs ledger).
2. ``build-crops``: per tracklet, the K frames with the highest back_score
   (K=30, score>0 only), torso band (5%..60% of box height) upscaled 3x,
   plus a read_jersey_numbers-compatible manifest.jsonl.
3. ``read-numbers``: thin wrapper around ``read_jersey_numbers.py --digits``
   (two-char digit protocol).  API keys come from an env var (default
   ``GLM_API_KEY``), never from a file.
4. lock: a tracklet's number locks when full two-digit reads (both tens and
   ones resolved) give one number >=2 votes with a unique argmax.
5. mutual exclusion: identity = (team, number).  Same team + same number +
   non-overlapping spans -> same identity (player re-entry); overlapping spans
   -> double-boxed single player, also merged.  Same number on different
   teams -> independent identities.  Without a team file every tracklet falls
   into a single group (team=None).
6. ``attach``: number-less tracklets (with >= min-obs observations) are scored
   against every anchor tracklet with the deterministic-feature LR
   (fit_deterministic_identity_lr pooling/distances +
   evaluate_temporal_identity_pairs train/tune protocol, frozen zero-merge
   threshold) and attach to the nearest anchor identity when score < thr;
   otherwise they stay pending.
7. render: tracks jsonl for ``consumers/overlay_tracks.py`` —
   assigned tracklets get obj_id=<number>/team="", pending ones keep
   obj_id=<tracklet_id>/team="U" (grey).

Known limitations:

- Mutual exclusion trusts the observed-team labels (tracks_team.jsonl); a
  wrong team flip can split one player into two identities or merge two.
- Rendering keys colour by obj_id=number, so same-number different-team
  identities share a colour (test9: #14 and #77 exist on both teams).
- The appearance LR has a domain shift between its training features and
  freshly extracted yolov8m-pose crop features; tune AUC is only ~0.73 and
  the frozen zero-merge threshold is deliberately conservative, so attach
  fires rarely (test9: only t23 -> #14).  Retrospective vote inspection
  shows that attach is actually a wrong merge: t23's partial reads are
  ones=2 dominant with one full read "12" (likely #12), while t22's lock
  (#14: full reads x3 plus dominant ones=4) is well supported.
- Single-digit numbers can never lock: the digit protocol answers "-6" for a
  one-digit jersey and the lock rule requires both digit positions resolved.
  This also bites two-digit numbers whose tens digit never resolves —
  test9 t23 cast 16+ ones=2 votes yet stayed unlocked.
- Locks are per-tracklet majority evidence; a misread with >=2 agreeing votes
  survives (test9 t8's votes contained 15/16/13 confusion before locking 15).
"""

from __future__ import annotations

import argparse
import collections
import json
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np

TRACK_ATOMS = Path(__file__).resolve().parent
HOTA_DIR = TRACK_ATOMS.parent
for _p in (str(TRACK_ATOMS), str(HOTA_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from read_jersey_numbers import parse_digits  # noqa: E402
from score_orientation_pose import back_score  # noqa: E402

DEFAULT_K = 30
DEFAULT_MIN_VOTES = 2
DEFAULT_MIN_OBS = 3
BAND_TOP = 0.05
BAND_BOTTOM = 0.60
UPSCALE = 3
SAMPLES_PER_TRACKLET = 12


def load_jsonl(path: Path) -> list[dict]:
    with open(path) as fh:
        return [json.loads(line) for line in fh if line.strip()]


def tracklet_key(game: str, tracklet_id: int) -> str:
    return f"{game}::t{tracklet_id}"


def tracklet_id_of(key: str) -> int:
    return int(key.rsplit("::t", 1)[1])


# ---------------------------------------------------------------- stage 1: orientation


def stage_score_orientation(tracklets: Path, video: Path, output: Path, weights: Path, game: str) -> int:
    """back_score every observation of a production tracklets.jsonl."""
    from ultralytics import YOLO  # deferred: heavy import

    model = YOLO(str(weights))
    rows = load_jsonl(tracklets)
    wanted = {r["frame_idx"] for r in rows}
    frames: dict[int, object] = {}
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise RuntimeError(f"cannot open video: {video}")
    fi = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if fi in wanted:
            frames[fi] = frame
        fi += 1
    cap.release()

    output.parent.mkdir(parents=True, exist_ok=True)
    written = 0
    with output.open("w", encoding="utf-8") as out:
        for row in rows:
            frame = frames.get(row["frame_idx"])
            if frame is None:
                continue
            x1, y1, x2, y2 = (int(row["x1"]), int(row["y1"]), int(row["x2"]), int(row["y2"]))
            crop = frame[max(0, y1):y2, max(0, x1):x2]
            if crop.size == 0:
                continue
            results = model.predict(crop, verbose=False, imgsz=320)
            conf = None
            if results and results[0].keypoints is not None and len(results[0].keypoints.conf):
                kps = results[0].keypoints
                areas = [float((b[2] - b[0]) * (b[3] - b[1])) for b in results[0].boxes.xyxy]
                best = max(range(len(areas)), key=lambda i: areas[i])
                conf = kps.conf[best].tolist()
            score = back_score(conf, float(y2 - y1))
            out.write(json.dumps({"tracklet_key": tracklet_key(game, row["tracklet_id"]),
                                  "frame_idx": row["frame_idx"], "back_score": score,
                                  "height": y2 - y1}, ensure_ascii=False) + "\n")
            written += 1
    return written


# ---------------------------------------------------------------- stage 2: crop selection


def select_top_k_frames(score_rows: list[dict], k: int = DEFAULT_K) -> dict[str, list[int]]:
    """Per tracklet_key, the frames with the highest positive back_score."""
    by_tracklet: dict[str, list[tuple[float, int]]] = collections.defaultdict(list)
    for row in score_rows:
        by_tracklet[row["tracklet_key"]].append((row["back_score"], row["frame_idx"]))
    selected: dict[str, list[int]] = {}
    for key, arr in by_tracklet.items():
        arr.sort(reverse=True)
        frames = [f for score, f in arr[:k] if score > 0]
        if frames:
            selected[key] = sorted(frames)
    return selected


def stage_build_crops(scores: Path, tracklets: Path, video: Path, out_dir: Path,
                      game: str, k: int = DEFAULT_K) -> dict:
    selected = select_top_k_frames(load_jsonl(scores), k=k)
    boxes = {(r["tracklet_id"], r["frame_idx"]): r for r in load_jsonl(tracklets)}
    wanted = {f for frames in selected.values() for f in frames}
    frames: dict[int, object] = {}
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise RuntimeError(f"cannot open video: {video}")
    fi = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if fi in wanted:
            frames[fi] = frame
        fi += 1
    cap.release()

    crops_dir = out_dir / "crops"
    crops_dir.mkdir(parents=True, exist_ok=True)
    manifest = []
    count: collections.Counter[int] = collections.Counter()
    for key in sorted(selected, key=tracklet_id_of):
        tid = tracklet_id_of(key)
        for f in selected[key]:
            row = boxes.get((tid, f))
            frame = frames.get(f)
            if row is None or frame is None:
                continue
            x1, y1, x2, y2 = int(row["x1"]), int(row["y1"]), int(row["x2"]), int(row["y2"])
            h = y2 - y1
            band = frame[y1 + int(h * BAND_TOP): y1 + int(h * BAND_BOTTOM), max(0, x1):x2]
            if band.size == 0:
                continue
            band = cv2.resize(band, None, fx=UPSCALE, fy=UPSCALE, interpolation=cv2.INTER_CUBIC)
            count[tid] += 1
            name = f"t{tid:02d}-{count[tid]:02d}-f{f:06d}.jpg"
            cv2.imwrite(str(crops_dir / name), band)
            manifest.append({"crop": f"crops/{name}", "tracklet_key": key, "frame_idx": f})
    manifest_path = out_dir / "manifest.jsonl"
    with manifest_path.open("w", encoding="utf-8") as fh:
        for m in manifest:
            fh.write(json.dumps(m, ensure_ascii=False) + "\n")
    return {"crops": len(manifest), "tracklets": len(count), "manifest": str(manifest_path)}


# ---------------------------------------------------------------- stage 3: read numbers


def stage_read_numbers(manifest: Path, output: Path, model: str, endpoint: str,
                       api_key_env: str | None, roster: str | None, workers: int) -> int:
    script = HOTA_DIR / "read_jersey_numbers.py"
    cmd = [sys.executable, str(script), "--manifest", str(manifest), "--output", str(output),
           "--digits", "--model", model, "--endpoint", endpoint, "--workers", str(workers)]
    if api_key_env:
        cmd += ["--api-key-env", api_key_env]
    if roster:
        cmd += ["--roster", roster]
    subprocess.run(cmd, check=True)
    return 0


# ---------------------------------------------------------------- stage 4: lock


def full_read_vote_counts(vote_rows: list[dict]) -> dict[str, collections.Counter]:
    """Count only full two-digit reads (both tens and ones resolved)."""
    counts: dict[str, collections.Counter] = collections.defaultdict(collections.Counter)
    for row in vote_rows:
        parsed = parse_digits(str(row.get("raw", "")))
        if parsed is None:
            continue
        tens, ones = parsed
        if tens is None or ones is None:
            continue
        counts[row["tracklet_key"]][10 * tens + ones] += 1
    return dict(counts)


def lock_numbers(vote_counts: dict[str, collections.Counter],
                 min_votes: int = DEFAULT_MIN_VOTES) -> tuple[dict[str, int], dict[str, dict]]:
    """Lock when the top number has >= min_votes and no tie."""
    locks: dict[str, int] = {}
    detail: dict[str, dict] = {}
    for key, counter in vote_counts.items():
        top = counter.most_common(2)
        detail[key] = dict(counter.most_common())
        if top[0][1] >= min_votes and (len(top) < 2 or top[1][1] < top[0][1]):
            locks[key] = top[0][0]
    return locks, detail


# ---------------------------------------------------------------- stage 5: identities


def load_spans(tracklet_rows: list[dict]) -> dict[int, list[int]]:
    spans: dict[int, list[int]] = {}
    for row in tracklet_rows:
        tid = row["tracklet_id"]
        span = spans.setdefault(tid, [row["frame_idx"], row["frame_idx"]])
        span[0] = min(span[0], row["frame_idx"])
        span[1] = max(span[1], row["frame_idx"])
    return spans


def load_teams(team_rows: list[dict] | None) -> dict[int, str]:
    """Majority observed team per tracklet; empty when no team file exists."""
    votes: dict[int, collections.Counter] = collections.defaultdict(collections.Counter)
    for row in team_rows or []:
        if row.get("team"):
            votes[row["tracklet_id"]][row["team"]] += 1
    return {tid: counter.most_common(1)[0][0] for tid, counter in votes.items()}


def spans_overlap(a: list[int], b: list[int]) -> bool:
    return a[0] <= b[1] and b[0] <= a[1]


def assign_identities(locks: dict[str, int], teams: dict[int, str],
                      spans: dict[int, list[int]]) -> dict[str, dict]:
    """Group locked tracklets into (team, number) identities.

    Same team + same number is one identity whether the spans overlap
    (double-boxed single player) or not (player re-entry).  Same number on
    different teams yields independent identities.  Tracklets without a team
    label (or without a team file at all) share the team=None group.
    """
    groups: dict[tuple[str | None, int], list[int]] = collections.defaultdict(list)
    for key, number in locks.items():
        tid = tracklet_id_of(key)
        groups[(teams.get(tid), number)].append(tid)
    identities: dict[str, dict] = {}
    for (team, number), tids in sorted(groups.items(), key=lambda kv: (kv[0][1], str(kv[0][0]))):
        tids = sorted(tids)
        overlap = any(spans_overlap(spans[a], spans[b])
                      for i, a in enumerate(tids) for b in tids[i + 1:]
                      if a in spans and b in spans)
        name = f"{team or 'U'}#{number}"
        identities[name] = {
            "team": team,
            "number": number,
            "tracklets": tids,
            "span_overlap": overlap,
            "overlap_interpretation": "double_box_same_player" if overlap else None,
        }
    return identities


# ---------------------------------------------------------------- stage 6: appearance attach


def train_identity_lr(train_games: list[str], tune_games: list[str],
                      features: list[str] | None = None) -> dict:
    """evaluate_temporal_identity_pairs protocol, imported not rewritten."""
    from sklearn.linear_model import LogisticRegression  # deferred

    from evaluate_temporal_identity_pairs import load_appr_lookup, load_temporal_pairs
    from fit_deterministic_identity_lr import (
        build_pair_rows,
        load_game_pairs,
        to_matrix,
        tune_threshold,
    )

    features = features or ["d_shoe", "d_face", "d_knee_r"]
    appr = load_appr_lookup()
    train_rows = []
    for game in train_games:
        train_rows += build_pair_rows(load_game_pairs(game), trim=True)
        train_rows += build_pair_rows(load_temporal_pairs(game, appr), trim=True)
    tune_rows = [r for g in tune_games for r in build_pair_rows(load_temporal_pairs(g, appr), trim=True)]
    Xtr, ytr, medians = to_matrix(train_rows, features)
    mu, sd = Xtr.mean(axis=0), Xtr.std(axis=0) + 1e-9
    clf = LogisticRegression(C=1.0, max_iter=1000).fit((Xtr - mu) / sd, ytr)
    Xt, yt, _ = to_matrix(tune_rows, features, medians)
    tune_scores = clf.decision_function((Xt - mu) / sd)
    tuned = tune_threshold(tune_scores, yt, rule="zero_merge_min_split")
    return {"clf": clf, "features": features, "medians": medians, "mu": mu, "sd": sd,
            "threshold": tuned["threshold"],
            "info": {"n_train": len(ytr), "n_tune": len(yt), "tune": tuned}}


def sample_feature_frames(frames: list[tuple[int, int]], n: int = SAMPLES_PER_TRACKLET) -> list[int]:
    """Uniform frame sampling, preferring tall boxes (same rule as the test9 demo)."""
    if len(frames) <= n:
        return [f for f, _ in frames]
    ranked = sorted(frames, key=lambda fh: fh[1], reverse=True)[: max(14, len(frames) // 2)]
    ranked.sort(key=lambda fh: fh[0])
    idxs = np.linspace(0, len(ranked) - 1, min(n, len(ranked))).round().astype(int)
    return sorted({ranked[i][0] for i in idxs})


def extract_identity_features(tracklet_rows: list[dict], video: Path, weights: Path,
                              tids: set[int]) -> list[dict]:
    """yolov8m-pose on sampled crops -> deterministic identity features per obs."""
    from ultralytics import YOLO  # deferred: heavy import

    from extract_deterministic_identity_features import extract_observation_features

    model = YOLO(str(weights))
    obs: dict[int, dict[int, dict]] = collections.defaultdict(dict)
    for row in tracklet_rows:
        if row["tracklet_id"] in tids:
            obs[row["tracklet_id"]][row["frame_idx"]] = row
    plan: dict[int, list[tuple[int, dict]]] = collections.defaultdict(list)
    for tid, by_frame in obs.items():
        frames = sorted((f, r["y2"] - r["y1"]) for f, r in by_frame.items())
        for f in sample_feature_frames(frames):
            plan[f].append((tid, by_frame[f]))

    out_rows: list[dict] = []
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise RuntimeError(f"cannot open video: {video}")
    fi = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if fi in plan:
            fh, fw = frame.shape[:2]
            for tid, row in plan[fi]:
                pad = 6
                x1, y1 = max(0, row["x1"] - pad), max(0, row["y1"] - pad)
                x2, y2 = min(fw, row["x2"] + pad), min(fh, row["y2"] + pad)
                crop = frame[y1:y2, x1:x2]
                if crop.size == 0:
                    continue
                result = model(crop, verbose=False)[0]
                if result.keypoints is None or len(result.keypoints.xy) == 0:
                    continue
                areas = (result.boxes.xyxy[:, 2] - result.boxes.xyxy[:, 0]) * (
                    result.boxes.xyxy[:, 3] - result.boxes.xyxy[:, 1]
                )
                kps = result.keypoints.xy[int(areas.argmax())].tolist()
                feat = extract_observation_features(crop, kps)
                feat["tracklet_id"] = tid
                feat["frame_idx"] = fi
                out_rows.append(feat)
        fi += 1
    cap.release()
    return out_rows


def pooled_by_tracklet(feat_rows: list[dict]) -> dict[int, dict]:
    from fit_deterministic_identity_lr import pool_side, trim_outlier_frames

    by_tid: dict[int, list[dict]] = collections.defaultdict(list)
    for row in feat_rows:
        by_tid[row["tracklet_id"]].append(row)
    pooled: dict[int, dict] = {}
    for tid, rows in by_tid.items():
        kept, _ = trim_outlier_frames(rows)
        pooled[tid] = pool_side(kept)
    return pooled


def make_pair_scorer(model: dict, pooled: dict[int, dict]):
    from fit_deterministic_identity_lr import pair_distances, to_matrix

    def score(tid_a: int, tid_b: int) -> float | None:
        if tid_a not in pooled or tid_b not in pooled:
            return None
        dist = pair_distances(pooled[tid_a], pooled[tid_b], float("nan"))
        X, _, _ = to_matrix([{**dist, "label": "same_identity"}], model["features"], model["medians"])
        return float(model["clf"].decision_function((X - model["mu"]) / model["sd"])[0])

    return score


def attach_to_anchors(candidate_tids: list[int], anchor_tracklets: dict[int, str],
                      score_fn, threshold: float) -> tuple[dict[int, dict], list[int]]:
    """Attach each candidate to its nearest anchor identity when score < threshold.

    ``anchor_tracklets`` maps anchor tracklet id -> identity name.  The
    winning anchor is the single tracklet with the lowest score; group-pooling
    anchor identities proved weaker in the test9 validation.  Candidates with
    no usable score stay pending.
    """
    attachments: dict[int, dict] = {}
    pending: list[int] = []
    for tid in sorted(candidate_tids):
        best: tuple[float, int] | None = None
        for anchor_tid, identity in anchor_tracklets.items():
            s = score_fn(tid, anchor_tid)
            if s is not None and (best is None or s < best[0]):
                best = (s, anchor_tid)
        if best is not None and best[0] < threshold:
            attachments[tid] = {"identity": anchor_tracklets[best[1]],
                                "anchor_tracklet": best[1], "score": round(best[0], 4)}
        else:
            pending.append(tid)
    return attachments, pending


# ---------------------------------------------------------------- stage 7: render rows


def build_render_rows(tracklet_rows: list[dict], number_of: dict[int, int]) -> list[dict]:
    """obj_id=locked/attached number for assigned tracklets; team=U grey otherwise."""
    out = []
    for row in tracklet_rows:
        row = dict(row)
        tid = row["tracklet_id"]
        if tid in number_of:
            row["obj_id"] = number_of[tid]
            row["team"] = ""
        else:
            row["obj_id"] = tid
            row["team"] = "U"
        out.append(row)
    return out


# ---------------------------------------------------------------- CLI


def _cmd_assign(args) -> dict:
    tracklet_rows = load_jsonl(args.tracklets)
    spans = load_spans(tracklet_rows)
    obs_count = collections.Counter(r["tracklet_id"] for r in tracklet_rows)

    vote_counts = full_read_vote_counts(load_jsonl(args.votes))
    locks, lock_detail = lock_numbers(vote_counts, min_votes=args.min_votes)
    teams = load_teams(load_jsonl(args.team_file) if args.team_file else None)
    identities = assign_identities(locks, teams, spans)

    number_of: dict[int, int] = {}
    anchor_tracklets: dict[int, str] = {}
    for name, ident in identities.items():
        for tid in ident["tracklets"]:
            number_of[tid] = ident["number"]
            anchor_tracklets[tid] = name

    locked_tids = set(number_of)
    candidates = [t for t in spans if t not in locked_tids and obs_count[t] >= args.min_obs]
    attachments: dict[int, dict] = {}
    pending = [t for t in spans if t not in locked_tids]
    model_info = None
    if args.attach and candidates and anchor_tracklets:
        if args.attach_feats:
            feat_rows = load_jsonl(args.attach_feats)
        else:
            tids = set(candidates) | set(anchor_tracklets)
            feat_rows = extract_identity_features(tracklet_rows, args.video, args.pose_weights, tids)
            if args.feats_out:
                args.feats_out.parent.mkdir(parents=True, exist_ok=True)
                with args.feats_out.open("w", encoding="utf-8") as fh:
                    for r in feat_rows:
                        fh.write(json.dumps(r) + "\n")
        model = train_identity_lr(args.train_games, args.tune_games)
        score_fn = make_pair_scorer(model, pooled_by_tracklet(feat_rows))
        attachments, pending_after = attach_to_anchors(candidates, anchor_tracklets,
                                                       score_fn, model["threshold"])
        pending = sorted(set(pending) - set(attachments))
        model_info = {"features": model["features"], "threshold": model["threshold"],
                      **model["info"]}
        for tid, att in attachments.items():
            number_of[tid] = identities[att["identity"]]["number"]

    render_rows = build_render_rows(tracklet_rows, number_of)
    args.out_tracks.parent.mkdir(parents=True, exist_ok=True)
    with args.out_tracks.open("w", encoding="utf-8") as fh:
        for row in render_rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")

    report = {
        "game": args.game,
        "locks": {key: {"number": n, "votes": lock_detail[key]} for key, n in sorted(locks.items())},
        "identities": identities,
        "attachments": {str(t): a for t, a in sorted(attachments.items())},
        "pending": pending,
        "appearance_model": model_info,
        "n_tracklets": len(spans),
        "n_assigned": len(number_of),
    }
    if args.out_decisions:
        args.out_decisions.parent.mkdir(parents=True, exist_ok=True)
        args.out_decisions.write_text(json.dumps(report, indent=1, ensure_ascii=False) + "\n")
    return report


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("score-orientation", help="stage 1: pose back_score per observation")
    p.add_argument("--game", required=True)
    p.add_argument("--tracklets", required=True, type=Path)
    p.add_argument("--video", required=True, type=Path)
    p.add_argument("--output", required=True, type=Path)
    p.add_argument("--weights", default=Path("yolov8m-pose.pt"), type=Path)

    p = sub.add_parser("build-crops", help="stage 2: top-K back_score torso-band crops + manifest")
    p.add_argument("--game", required=True)
    p.add_argument("--scores", required=True, type=Path)
    p.add_argument("--tracklets", required=True, type=Path)
    p.add_argument("--video", required=True, type=Path)
    p.add_argument("--out-dir", required=True, type=Path)
    p.add_argument("--k", default=DEFAULT_K, type=int)

    p = sub.add_parser("read-numbers", help="stage 3: read_jersey_numbers.py --digits wrapper")
    p.add_argument("--manifest", required=True, type=Path)
    p.add_argument("--output", required=True, type=Path)
    p.add_argument("--model", default="gemini-3-flash")
    p.add_argument("--endpoint", default="http://127.0.0.1:8045")
    p.add_argument("--api-key-env", default="GLM_API_KEY",
                   help="env var holding the Bearer key; the key is never written to disk")
    p.add_argument("--roster", default=None, help="comma-separated roster for closed-set reading")
    p.add_argument("--workers", default=3, type=int)

    p = sub.add_parser("assign", help="stages 4-7: lock -> exclude -> attach -> render rows")
    p.add_argument("--game", required=True)
    p.add_argument("--tracklets", required=True, type=Path)
    p.add_argument("--votes", required=True, type=Path)
    p.add_argument("--team-file", default=None, type=Path,
                   help="tracks_team.jsonl; omitted -> all tracklets share one team group")
    p.add_argument("--out-tracks", required=True, type=Path)
    p.add_argument("--out-decisions", default=None, type=Path)
    p.add_argument("--min-votes", default=DEFAULT_MIN_VOTES, type=int)
    p.add_argument("--min-obs", default=DEFAULT_MIN_OBS, type=int,
                   help="tracklets with fewer observations never attach (junk detections)")
    p.add_argument("--attach", action="store_true", help="enable stage 6 appearance attach")
    p.add_argument("--attach-feats", default=None, type=Path,
                   help="precomputed per-obs identity features jsonl (skips pose extraction)")
    p.add_argument("--video", default=None, type=Path)
    p.add_argument("--pose-weights", default=Path("yolov8m-pose.pt"), type=Path)
    p.add_argument("--feats-out", default=None, type=Path)
    p.add_argument("--train-games", default=["test3", "test6"], type=lambda s: s.split(","))
    p.add_argument("--tune-games", default=["test5", "test8"], type=lambda s: s.split(","))

    args = ap.parse_args()
    if args.cmd == "score-orientation":
        written = stage_score_orientation(args.tracklets, args.video, args.output, args.weights, args.game)
        print(json.dumps({"scored": written}, ensure_ascii=False))
    elif args.cmd == "build-crops":
        print(json.dumps(stage_build_crops(args.scores, args.tracklets, args.video,
                                           args.out_dir, args.game, k=args.k), ensure_ascii=False))
    elif args.cmd == "read-numbers":
        stage_read_numbers(args.manifest, args.output, args.model, args.endpoint,
                           args.api_key_env, args.roster, args.workers)
    elif args.cmd == "assign":
        if args.attach and not args.attach_feats and args.video is None:
            ap.error("assign --attach needs --attach-feats or --video")
        print(json.dumps(_cmd_assign(args), indent=1, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
