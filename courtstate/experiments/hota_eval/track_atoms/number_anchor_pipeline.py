"""Number-anchored identity pipeline: safe jersey locks + appearance ranking.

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
4. lock: frame reads are collapsed into viewing bouts.  A number locks only
   when >=2 independent bouts support one uncontested interpretation; partial
   and single-digit reads require a unique roster candidate.
5. mutual exclusion: identity = (team, number).  Only reliable player-role,
   team-labelled, non-overlapping locks may be grouped automatically.
   Overlap, missing team/role, or a manual veto stays pending unless an
   explicit reviewed overlap waiver exists.
6. ``rank-appearance``: number-less tracklets (with >= min-obs observations)
   are scored against every anchor tracklet with the deterministic-feature LR
   (fit_deterministic_identity_lr pooling/distances +
   evaluate_temporal_identity_pairs train/tune protocol).  Scores are proposals
   for the manual queue only; they never change identity automatically.
7. render: tracks jsonl for ``consumers/overlay_tracks.py`` —
   every distinct identity/pending tracklet gets a unique integer ``obj_id``;
   jersey number, team, decision tier and source tracklet remain metadata.

Known limitations:

- Team labels are still an input quality dependency.  Missing team is now a
  hard pending gate rather than a shared unknown-team identity.
- The appearance LR has a domain shift between its training features and
  freshly extracted yolov8m-pose crop features; tune AUC is only ~0.73 and
  the frozen zero-merge threshold is deliberately conservative, so attach
  fires rarely (test9: only t23 -> #14).  Retrospective vote inspection
  shows that attach is actually a wrong merge: t23's partial reads are
  ones=2 dominant with one full read "12" (likely #12), while t22's lock
  (#14: full reads x3 plus dominant ones=4) is well supported.
- Single-digit/partial reads lock only when the supplied team roster leaves one
  possible interpretation.  Consecutive frames are aggregated into viewing
  bouts, so one continuous view is not counted as many independent votes.
"""

from __future__ import annotations

import argparse
import collections
import json
import math
import subprocess
import sys
from pathlib import Path
from typing import Callable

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
DEFAULT_BOUT_GAP = 15
BAND_TOP = 0.05
BAND_BOTTOM = 0.60
UPSCALE = 3
SAMPLES_PER_TRACKLET = 12
DEFAULT_MAX_NEIGHBOR_OVERLAP = 0.10
DEFAULT_STRONG_NUMBER_POLICY = {
    "min_full_reads": 3,
    "min_agreement_fraction": 0.80,
    "min_consensus_lower_bound": 0.70,
    "consensus_z": 1.96,
    "min_frame_span": 16,
    "temporal_bucket_frames": 8,
    "min_temporal_buckets": 2,
    "min_box_height": 120.0,
    "min_back_score_fraction": 0.10,
    "require_no_full_conflict": True,
    "require_roster_membership": True,
}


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


def max_neighbor_overlap(row: dict, frame_rows: list[dict]) -> float:
    """Maximum intersection over smaller-box area with another player box."""
    ax1, ay1, ax2, ay2 = (float(row[k]) for k in ("x1", "y1", "x2", "y2"))
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    maximum = 0.0
    for other in frame_rows:
        if other.get("tracklet_id") == row.get("tracklet_id"):
            continue
        if other.get("cls", "player") != "player":
            continue
        bx1, by1, bx2, by2 = (float(other[k]) for k in ("x1", "y1", "x2", "y2"))
        area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
        intersection = max(0.0, min(ax2, bx2) - max(ax1, bx1)) * max(
            0.0, min(ay2, by2) - max(ay1, by1)
        )
        denominator = min(area_a, area_b)
        if denominator > 0:
            maximum = max(maximum, intersection / denominator)
    return maximum


def stage_build_crops(
    scores: Path,
    tracklets: Path,
    video: Path,
    out_dir: Path,
    game: str,
    k: int = DEFAULT_K,
    max_neighbor_overlap_allowed: float = DEFAULT_MAX_NEIGHBOR_OVERLAP,
) -> dict:
    score_rows = load_jsonl(scores)
    selected = select_top_k_frames(score_rows, k=k)
    score_lookup: dict[tuple[str, int], dict] = {}
    for score_row in score_rows:
        score_key = (str(score_row["tracklet_key"]), int(score_row["frame_idx"]))
        if score_key in score_lookup:
            raise ValueError(f"duplicate orientation score: {score_key}")
        score_lookup[score_key] = score_row
    tracklet_rows = load_jsonl(tracklets)
    boxes = {(r["tracklet_id"], r["frame_idx"]): r for r in tracklet_rows}
    boxes_by_frame: dict[int, list[dict]] = collections.defaultdict(list)
    for row in tracklet_rows:
        boxes_by_frame[int(row["frame_idx"])].append(row)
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
    rejected_subject_unsafe = 0
    for key in sorted(selected, key=tracklet_id_of):
        tid = tracklet_id_of(key)
        for f in selected[key]:
            row = boxes.get((tid, f))
            frame = frames.get(f)
            if row is None or frame is None:
                continue
            neighbor_overlap = max_neighbor_overlap(row, boxes_by_frame[f])
            if neighbor_overlap > max_neighbor_overlap_allowed:
                rejected_subject_unsafe += 1
                continue
            score_row = score_lookup.get((key, f))
            if score_row is None:
                raise ValueError(f"missing orientation score for {key} frame {f}")
            x1, y1, x2, y2 = int(row["x1"]), int(row["y1"]), int(row["x2"]), int(row["y2"])
            h = y2 - y1
            band = frame[y1 + int(h * BAND_TOP): y1 + int(h * BAND_BOTTOM), max(0, x1):x2]
            if band.size == 0:
                continue
            band = cv2.resize(band, None, fx=UPSCALE, fy=UPSCALE, interpolation=cv2.INTER_CUBIC)
            count[tid] += 1
            name = f"t{tid:02d}-{count[tid]:02d}-f{f:06d}.jpg"
            cv2.imwrite(str(crops_dir / name), band)
            manifest.append({
                "crop": f"crops/{name}",
                "tracklet_key": key,
                "frame_idx": f,
                "subject_safe": True,
                "max_neighbor_overlap": round(neighbor_overlap, 4),
                "back_score": float(score_row["back_score"]),
                "height": float(score_row["height"]),
                "quality_provenance": "pose_back_score_v1+subject_overlap_v1",
            })
    manifest_path = out_dir / "manifest.jsonl"
    with manifest_path.open("w", encoding="utf-8") as fh:
        for m in manifest:
            fh.write(json.dumps(m, ensure_ascii=False) + "\n")
    return {
        "crops": len(manifest),
        "tracklets": len(count),
        "rejected_subject_unsafe": rejected_subject_unsafe,
        "manifest": str(manifest_path),
    }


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


def candidate_number_for_digits(
    parsed: tuple[int | None, int | None] | None,
    roster: list[int] | None,
) -> int | None:
    """Resolve one digit read only when it has exactly one safe interpretation.

    Without a roster only complete two-digit reads are accepted.  With a
    roster, partial reads (including ``-5`` for a single-digit five) vote only
    when exactly one roster number matches the visible digit positions.
    """
    if parsed is None:
        return None
    tens, ones = parsed
    if tens is None and ones is None:
        return None
    if roster is None:
        return 10 * tens + ones if tens is not None and ones is not None else None
    candidates = []
    for number in sorted(set(roster)):
        if not 0 <= number <= 99:
            continue
        number_tens = number // 10 if number >= 10 else None
        number_ones = number % 10
        if tens is not None and number_tens != tens:
            continue
        if ones is not None and number_ones != ones:
            continue
        candidates.append(number)
    return candidates[0] if len(candidates) == 1 else None


def aggregate_digit_bouts(
    vote_rows: list[dict],
    rosters_by_tracklet: dict[str, list[int]] | None = None,
    bout_gap: int = DEFAULT_BOUT_GAP,
    require_subject_safe: bool = False,
) -> tuple[dict[str, collections.Counter], dict[str, dict]]:
    """Collapse correlated consecutive-frame reads into independent bouts.

    A bout contributes at most one vote.  If different candidate numbers are
    observed inside the same bout, that bout is marked conflicting and casts
    no vote.  Rows without ``frame_idx`` are treated as independent legacy
    observations so old diagnostic inputs remain readable.
    """
    if bout_gap < 0:
        raise ValueError("bout_gap must be >= 0")
    by_key: dict[str, list[dict]] = collections.defaultdict(list)
    for index, row in enumerate(vote_rows):
        enriched = dict(row)
        enriched["_input_index"] = index
        by_key[row["tracklet_key"]].append(enriched)

    counts: dict[str, collections.Counter] = {}
    detail: dict[str, dict] = {}
    for key, rows in sorted(by_key.items()):
        roster = rosters_by_tracklet.get(key) if rosters_by_tracklet else None
        framed = [row for row in rows if isinstance(row.get("frame_idx"), int)]
        unframed = [row for row in rows if not isinstance(row.get("frame_idx"), int)]
        framed.sort(key=lambda row: (row["frame_idx"], row["_input_index"]))
        bouts: list[list[dict]] = []
        for row in framed:
            if not bouts or row["frame_idx"] - bouts[-1][-1]["frame_idx"] > bout_gap:
                bouts.append([row])
            else:
                bouts[-1].append(row)
        bouts.extend([[row] for row in unframed])

        counter: collections.Counter = collections.Counter()
        bout_rows = []
        for bout_index, bout in enumerate(bouts, 1):
            rejected_subject_rows = sum(
                require_subject_safe and row.get("subject_safe") is not True
                for row in bout
            )
            resolved = [
                candidate_number_for_digits(parse_digits(str(row.get("raw", ""))), roster)
                if not require_subject_safe or row.get("subject_safe") is True else None
                for row in bout
            ]
            candidates = sorted({number for number in resolved if number is not None})
            status = "unreadable"
            vote = None
            if len(candidates) == 1:
                status = "accepted"
                vote = candidates[0]
                counter[vote] += 1
            elif len(candidates) > 1:
                status = "conflict"
            elif rejected_subject_rows:
                status = "subject_unsafe"
            frames = [row.get("frame_idx") for row in bout if isinstance(row.get("frame_idx"), int)]
            bout_rows.append({
                "bout": bout_index,
                "start_frame": min(frames) if frames else None,
                "end_frame": max(frames) if frames else None,
                "rows": len(bout),
                "rejected_subject_rows": rejected_subject_rows,
                "candidates": candidates,
                "vote": vote,
                "status": status,
            })
        if counter:
            counts[key] = counter
        detail[key] = {
            "bout_gap": bout_gap,
            "bouts": bout_rows,
            "accepted_bouts": sum(row["status"] == "accepted" for row in bout_rows),
            "conflicting_bouts": sum(row["status"] == "conflict" for row in bout_rows),
            "subject_unsafe_bouts": sum(row["status"] == "subject_unsafe" for row in bout_rows),
        }
    return counts, detail


def lock_numbers(vote_counts: dict[str, collections.Counter],
                 min_votes: int = DEFAULT_MIN_VOTES) -> tuple[dict[str, int], dict[str, dict]]:
    """Lock only one uncontested number with enough independent votes.

    Any second interpreted number is treated as suspected impurity rather than
    being hidden by majority voting.
    """
    locks: dict[str, int] = {}
    detail: dict[str, dict] = {}
    for key, counter in vote_counts.items():
        top = counter.most_common(2)
        detail[key] = dict(counter.most_common())
        if len(top) == 1 and top[0][1] >= min_votes:
            locks[key] = top[0][0]
    return locks, detail


def _wilson_lower_bound(successes: int, total: int, z: float) -> float:
    """Wilson lower confidence bound for a repeated-read agreement rate."""
    if total <= 0:
        return 0.0
    p = successes / total
    z2 = z * z
    denominator = 1.0 + z2 / total
    centre = p + z2 / (2.0 * total)
    radius = z * math.sqrt((p * (1.0 - p) + z2 / (4.0 * total)) / total)
    return max(0.0, (centre - radius) / denominator)


def enrich_subject_safe_votes(
    vote_rows: list[dict],
    subject_safe_rows: list[dict],
    orientation_rows: list[dict],
) -> list[dict]:
    """Join a historical read ledger to independently rebuilt safe crops.

    The join is only by ``(tracklet_key, frame_idx)``.  Duplicate keys or a
    safe crop without its original vote/orientation evidence fail closed.
    This helper exists for checksum-bound regression replays; new reads carry
    these manifest fields directly because ``read_jersey_numbers.py`` copies
    every input manifest field to its output row.
    """

    def unique_by_key(rows: list[dict], description: str) -> dict[tuple[str, int], dict]:
        indexed: dict[tuple[str, int], dict] = {}
        for row in rows:
            key = (str(row["tracklet_key"]), int(row["frame_idx"]))
            if key in indexed:
                raise ValueError(f"duplicate {description} row: {key}")
            indexed[key] = row
        return indexed

    votes = unique_by_key(vote_rows, "number vote")
    safe = unique_by_key(subject_safe_rows, "subject-safe manifest")
    orientation = unique_by_key(orientation_rows, "orientation")
    enriched = []
    for key in sorted(safe):
        if key not in votes:
            raise ValueError(f"subject-safe row has no number vote: {key}")
        if key not in orientation:
            raise ValueError(f"subject-safe row has no orientation score: {key}")
        safe_row = safe[key]
        score_row = orientation[key]
        enriched.append({
            **votes[key],
            "crop": safe_row.get("crop", votes[key].get("crop")),
            "subject_safe": safe_row.get("subject_safe") is True,
            "max_neighbor_overlap": safe_row.get("max_neighbor_overlap"),
            "back_score": float(score_row["back_score"]),
            "height": float(score_row["height"]),
            "quality_provenance": "pose_back_score_v1+subject_overlap_v1",
        })
    return enriched


def lock_strong_numbers(
    vote_rows: list[dict],
    rosters_by_tracklet: dict[str, list[int]] | None,
    policy: dict | None = None,
) -> tuple[dict[str, int], dict[str, dict]]:
    """Lock a jersey number from stratified, subject-safe full reads.

    Unlike ``aggregate_digit_bouts``, this does not require the player to
    disappear and re-enter the video.  Correlation is controlled by temporal
    buckets, a minimum frame span, image-quality gates and a Wilson lower
    bound.  Any second quality-eligible full number remains a hard conflict.

    The Wilson value measures *agreement uncertainty*, not calibration against
    named-player Gold.  Reports must retain that distinction until a
    game-disjoint jersey-number Gold set exists.
    """
    settings = {**DEFAULT_STRONG_NUMBER_POLICY, **(policy or {})}
    numeric_positive = (
        "min_full_reads", "min_frame_span", "temporal_bucket_frames",
        "min_temporal_buckets", "min_box_height", "min_back_score_fraction",
        "consensus_z",
    )
    if any(float(settings[name]) <= 0 for name in numeric_positive):
        raise ValueError("strong number policy positive thresholds must be > 0")
    for name in ("min_agreement_fraction", "min_consensus_lower_bound"):
        if not 0.0 <= float(settings[name]) <= 1.0:
            raise ValueError(f"{name} must be in [0, 1]")

    by_key: dict[str, list[dict]] = collections.defaultdict(list)
    for row in vote_rows:
        by_key[str(row["tracklet_key"])].append(row)

    locks: dict[str, int] = {}
    detail: dict[str, dict] = {}
    for key, rows in sorted(by_key.items()):
        roster = set(rosters_by_tracklet.get(key, [])) if rosters_by_tracklet else set()
        accepted_full: list[tuple[int, int, float]] = []
        rejection_counts: collections.Counter = collections.Counter()
        partial_or_unreadable = 0
        for row in rows:
            if row.get("subject_safe") is not True:
                rejection_counts["subject_unsafe"] += 1
                continue
            height = row.get("height")
            back_score = row.get("back_score")
            if not isinstance(height, (int, float)) or not isinstance(back_score, (int, float)):
                rejection_counts["quality_unavailable"] += 1
                continue
            height = float(height)
            back_fraction = float(back_score) / height if height > 0 else 0.0
            if height < float(settings["min_box_height"]):
                rejection_counts["box_too_small"] += 1
                continue
            if back_fraction < float(settings["min_back_score_fraction"]):
                rejection_counts["orientation_too_weak"] += 1
                continue
            parsed = parse_digits(str(row.get("raw", "")))
            if parsed is None or parsed[0] is None or parsed[1] is None:
                partial_or_unreadable += 1
                continue
            if not isinstance(row.get("frame_idx"), int):
                rejection_counts["frame_unavailable"] += 1
                continue
            accepted_full.append(
                (int(row["frame_idx"]), 10 * int(parsed[0]) + int(parsed[1]), back_fraction)
            )

        counts = collections.Counter(number for _, number, _ in accepted_full)
        top_number = None
        top_count = 0
        if counts:
            top_number, top_count = counts.most_common(1)[0]
        total_full = sum(counts.values())
        agreement = top_count / total_full if total_full else 0.0
        support_frames = sorted(
            frame for frame, number, _ in accepted_full if number == top_number
        )
        frame_span = support_frames[-1] - support_frames[0] if support_frames else 0
        bucket_frames = int(settings["temporal_bucket_frames"])
        first_frame = support_frames[0] if support_frames else 0
        temporal_buckets = sorted({(frame - first_frame) // bucket_frames for frame in support_frames})
        consensus_lower = _wilson_lower_bound(
            top_count, total_full, float(settings["consensus_z"])
        )

        reasons = []
        if total_full < int(settings["min_full_reads"]):
            reasons.append("insufficient_full_reads")
        if agreement < float(settings["min_agreement_fraction"]):
            reasons.append("low_full_read_agreement")
        if settings["require_no_full_conflict"] and len(counts) > 1:
            reasons.append("conflicting_full_number")
        if frame_span < int(settings["min_frame_span"]):
            reasons.append("insufficient_frame_span")
        if len(temporal_buckets) < int(settings["min_temporal_buckets"]):
            reasons.append("insufficient_temporal_strata")
        if consensus_lower < float(settings["min_consensus_lower_bound"]):
            reasons.append("low_consensus_lower_bound")
        if settings["require_roster_membership"]:
            if not roster:
                reasons.append("roster_unavailable")
            elif top_number is not None and top_number not in roster:
                reasons.append("number_not_in_team_roster")

        status = "accepted" if top_number is not None and not reasons else "pending"
        if status == "accepted":
            locks[key] = int(top_number)
        detail[key] = {
            "status": status,
            "number": top_number,
            "quality_eligible_full_reads": total_full,
            "full_read_counts": dict(counts.most_common()),
            "agreement_fraction": round(agreement, 6),
            "consensus_lower_bound": round(consensus_lower, 6),
            "confidence_kind": "wilson_repeated_read_agreement_not_named_gold_calibration",
            "frame_span": frame_span,
            "temporal_buckets": temporal_buckets,
            "partial_or_unreadable_rows": partial_or_unreadable,
            "rejected_rows": dict(sorted(rejection_counts.items())),
            "roster_available": bool(roster),
            "roster_match": top_number in roster if top_number is not None and roster else False,
            "reasons": reasons,
            "policy": settings,
        }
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


def summarize_teams(
    team_rows: list[dict] | None,
    min_fraction: float = 0.80,
    min_votes: int = 3,
) -> tuple[dict[int, str], dict[int, dict]]:
    """Accept only stable majority team evidence; expose flips for review."""
    votes: dict[int, collections.Counter] = collections.defaultdict(collections.Counter)
    for row in team_rows or []:
        if row.get("team"):
            votes[row["tracklet_id"]][row["team"]] += 1
    teams: dict[int, str] = {}
    detail: dict[int, dict] = {}
    for tid, counter in sorted(votes.items()):
        top_team, top_count = counter.most_common(1)[0]
        total = sum(counter.values())
        fraction = top_count / total
        accepted = total >= min_votes and fraction >= min_fraction
        if accepted:
            teams[tid] = top_team
        detail[tid] = {
            "votes": dict(counter.most_common()),
            "top_team": top_team,
            "top_fraction": round(fraction, 4),
            "status": "accepted" if accepted else "team_unknown",
        }
    return teams, detail


def load_teams(team_rows: list[dict] | None) -> dict[int, str]:
    """Backward-compatible team map using the conservative stability gate."""
    return summarize_teams(team_rows)[0]


def load_roles(tracklet_rows: list[dict]) -> dict[int, str]:
    """Return a role only when every labelled row agrees; otherwise unknown."""
    roles: dict[int, set[str]] = collections.defaultdict(set)
    for row in tracklet_rows:
        role = row.get("role") or row.get("cls")
        if role:
            roles[int(row["tracklet_id"])].add(str(role))
    return {
        tid: next(iter(values)) if len(values) == 1 else "role_unknown"
        for tid, values in roles.items()
    }


def load_review_overrides(path: Path | None, game: str) -> dict:
    """Load a checksumable human-review override document, fail closed."""
    if path is None:
        return {"tracklets": {}, "allow_overlap_merges": []}
    payload = json.loads(path.read_text(encoding="utf-8"))
    if payload.get("schema_version") != 1:
        raise ValueError("review overrides schema_version must be 1")
    if payload.get("game") != game:
        raise ValueError("review overrides game does not match --game")
    if not isinstance(payload.get("tracklets", {}), dict):
        raise ValueError("review overrides tracklets must be an object")
    return payload


def _read_team_rosters(path: Path) -> dict[str, list[int]]:
    """Read and validate per-team jersey candidates."""
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError("team rosters must be a JSON object")
    rosters: dict[str, list[int]] = {}
    for team, raw_numbers in payload.items():
        if not isinstance(raw_numbers, list):
            raise ValueError(f"team roster {team} must be a list")
        numbers = sorted({int(number) for number in raw_numbers})
        if not numbers or any(not 0 <= number <= 99 for number in numbers):
            raise ValueError(f"team roster {team} has invalid jersey numbers")
        rosters[str(team)] = numbers
    return rosters


def apply_review_overrides(
    locks: dict[str, int],
    roles: dict[int, str],
    teams: dict[int, str],
    overrides: dict,
    game: str,
) -> tuple[dict[str, int], dict[int, str], dict[int, str], set[int]]:
    """Apply reviewed veto/manual locks without manufacturing unreviewed labels."""
    locks = dict(locks)
    roles = dict(roles)
    teams = dict(teams)
    manual_locked: set[int] = set()
    for raw_tid, decision in overrides.get("tracklets", {}).items():
        tid = int(raw_tid)
        key = tracklet_key(game, tid)
        action = decision.get("action")
        if action not in {"veto", "manual_lock", "keep_pending"}:
            raise ValueError(f"invalid review action for t{tid}: {action}")
        if decision.get("role"):
            roles[tid] = str(decision["role"])
        if decision.get("team"):
            teams[tid] = str(decision["team"])
        if action in {"veto", "keep_pending"}:
            locks.pop(key, None)
        elif action == "manual_lock":
            number = decision.get("jersey_number")
            if not isinstance(number, int) or not 0 <= number <= 99:
                raise ValueError(f"manual_lock for t{tid} needs jersey_number 0..99")
            if roles.get(tid) != "player" or not teams.get(tid):
                raise ValueError(f"manual_lock for t{tid} needs reviewed player role and team")
            locks[key] = number
            manual_locked.add(tid)
    return locks, roles, teams, manual_locked


def load_overlap_waivers(overrides: dict) -> set[frozenset[int]]:
    """Decode explicit reviewed overlap-pair waivers."""
    waivers: set[frozenset[int]] = set()
    for row in overrides.get("allow_overlap_merges", []):
        tids = row.get("tracklets", [])
        if len(tids) != 2 or len(set(tids)) != 2:
            raise ValueError("each overlap waiver must contain exactly two tracklets")
        waivers.add(frozenset(int(tid) for tid in tids))
    return waivers


def spans_overlap(a: list[int], b: list[int]) -> bool:
    return a[0] <= b[1] and b[0] <= a[1]


def assign_identities(
    locks: dict[str, int],
    teams: dict[int, str],
    spans: dict[int, list[int]],
    roles: dict[int, str] | None = None,
    overlap_waivers: set[frozenset[int]] | None = None,
) -> tuple[dict[str, dict], dict[int, dict]]:
    """Group locked tracklets into (team, number) identities.

    Same team + same number + non-overlapping spans can be one re-entry
    identity.  Overlap is a hard conflict unless its exact pair is present in
    ``overlap_waivers``.  Missing team and non-player/unknown roles remain
    pending rather than being forced into an identity.
    """
    roles = roles or {}
    overlap_waivers = overlap_waivers or set()
    groups: dict[tuple[str, int], list[int]] = collections.defaultdict(list)
    pending: dict[int, dict] = {}
    for key, number in locks.items():
        tid = tracklet_id_of(key)
        role = roles.get(tid, "role_unknown")
        if role != "player":
            pending[tid] = {"reason": "role_not_player", "role": role, "number": number}
            continue
        team = teams.get(tid)
        if not team:
            pending[tid] = {"reason": "team_unknown", "role": role, "number": number}
            continue
        groups[(team, number)].append(tid)
    identities: dict[str, dict] = {}
    for (team, number), tids in sorted(groups.items(), key=lambda kv: (kv[0][1], str(kv[0][0]))):
        tids = sorted(tids)
        conflicts = []
        waived = []
        for index, first in enumerate(tids):
            for second in tids[index + 1:]:
                if first not in spans or second not in spans or not spans_overlap(spans[first], spans[second]):
                    continue
                pair = frozenset((first, second))
                (waived if pair in overlap_waivers else conflicts).append([first, second])
        if conflicts:
            for tid in tids:
                pending[tid] = {
                    "reason": "number_overlap_conflict",
                    "team": team,
                    "number": number,
                    "conflicts": conflicts,
                }
            continue
        name = f"{team}#{number}"
        identities[name] = {
            "team": team,
            "number": number,
            "tracklets": tids,
            "span_overlap": bool(waived),
            "overlap_waivers": waived,
            "decision_tier": "manual_waiver" if waived else "auto_number",
        }
    return identities, pending


# ---------------------------------------------------------------- stage 6: appearance ranking (manual queue only)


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


def make_pair_scorer(
    model: dict, pooled: dict[int, dict]
) -> Callable[[int, int], float | None]:
    from fit_deterministic_identity_lr import pair_distances, to_matrix

    def score(tid_a: int, tid_b: int) -> float | None:
        if tid_a not in pooled or tid_b not in pooled:
            return None
        dist = pair_distances(pooled[tid_a], pooled[tid_b], float("nan"))
        X, _, _ = to_matrix([{**dist, "label": "same_identity"}], model["features"], model["medians"])
        return float(model["clf"].decision_function((X - model["mu"]) / model["sd"])[0])

    return score


def rank_anchor_proposals(candidate_tids: list[int], anchor_tracklets: dict[int, str],
                          score_fn: Callable[[int, int], float | None], threshold: float,
                          top_k: int = 3) -> tuple[dict[int, dict], list[int]]:
    """Rank nearest anchor candidates without changing any identity.

    ``anchor_tracklets`` maps anchor tracklet id -> identity name.  The
    ``below_threshold`` is diagnostic metadata, not an auto-attach decision.
    Every candidate remains pending until a reviewed override accepts it.
    """
    proposals: dict[int, dict] = {}
    pending: list[int] = []
    for tid in sorted(candidate_tids):
        scored: list[tuple[float, int]] = []
        for anchor_tid in anchor_tracklets:
            s = score_fn(tid, anchor_tid)
            if s is not None:
                scored.append((s, anchor_tid))
        scored.sort()
        if scored:
            best = scored[0]
            runner_up = scored[1][0] if len(scored) > 1 else None
            proposals[tid] = {
                "identity": anchor_tracklets[best[1]],
                "anchor_tracklet": best[1],
                "score": round(best[0], 4),
                "below_threshold": best[0] < threshold,
                "margin_to_second": round(runner_up - best[0], 4) if runner_up is not None else None,
                "top_candidates": [
                    {
                        "identity": anchor_tracklets[anchor_tid],
                        "anchor_tracklet": anchor_tid,
                        "score": round(score, 4),
                    }
                    for score, anchor_tid in scored[:top_k]
                ],
                "decision": "manual_review_required",
            }
        pending.append(tid)
    return proposals, pending


def attach_to_anchors(candidate_tids: list[int], anchor_tracklets: dict[int, str],
                      score_fn: Callable[[int, int], float | None],
                      threshold: float) -> tuple[dict[int, dict], list[int]]:
    """Backward-compatible alias; returns rank-only proposals, never attachments."""
    return rank_anchor_proposals(candidate_tids, anchor_tracklets, score_fn, threshold)


# ---------------------------------------------------------------- stage 7: render rows


def build_render_rows(tracklet_rows: list[dict], assignments: dict[int, dict]) -> list[dict]:
    """Build collision-free rows with jersey/team stored as metadata.

    ``obj_id`` identifies the final internal entity, never the jersey number.
    Pending tracklets are separate entities and remain grey through
    ``decision_tier=pending`` while retaining any observed team metadata.
    """
    tids = sorted({int(row["tracklet_id"]) for row in tracklet_rows})
    entity_of = {
        tid: str(assignments.get(tid, {}).get("identity_id") or f"pending:t{tid}")
        for tid in tids
    }
    obj_id_of = {entity: index for index, entity in enumerate(sorted(set(entity_of.values())), 1)}
    out = []
    for row in tracklet_rows:
        row = dict(row)
        tid = int(row["tracklet_id"])
        assignment = assignments.get(tid, {})
        identity_id = entity_of[tid]
        row["obj_id"] = obj_id_of[identity_id]
        row["identity_id"] = identity_id
        row["jersey_number"] = assignment.get("jersey_number")
        row["team"] = assignment.get("team") or row.get("team") or "U"
        row["decision_tier"] = assignment.get("decision_tier", "pending")
        row["source_tracklet_id"] = tid
        out.append(row)
    frame_entities: collections.Counter = collections.Counter(
        (int(row["frame_idx"]), int(row["obj_id"])) for row in out
    )
    collisions = [key for key, count in frame_entities.items() if count > 1]
    if collisions:
        first = collisions[0]
        raise ValueError(
            f"same identity has multiple observations in frame: frame={first[0]} obj_id={first[1]}"
        )
    return out


# ---------------------------------------------------------------- CLI


def build_safe_assignments(
    tracklet_rows: list[dict],
    vote_rows: list[dict],
    team_rows: list[dict] | None,
    game: str,
    roster: list[int] | None,
    team_rosters: dict[str, list[int]] | None = None,
    overrides: dict | None = None,
    min_votes: int = DEFAULT_MIN_VOTES,
    bout_gap: int = DEFAULT_BOUT_GAP,
    min_obs: int = DEFAULT_MIN_OBS,
    require_subject_safe: bool = True,
    strong_number_policy: dict | None = None,
) -> dict:
    """Run the pure fail-closed lock/grouping path without model or file I/O."""
    spans = load_spans(tracklet_rows)
    obs_count = collections.Counter(r["tracklet_id"] for r in tracklet_rows)
    teams, team_evidence = summarize_teams(team_rows)
    roles = load_roles(tracklet_rows)
    candidate_teams = dict(teams)
    for raw_tid, decision in (overrides or {}).get("tracklets", {}).items():
        if decision.get("team"):
            candidate_teams[int(raw_tid)] = str(decision["team"])
    roster_by_tracklet = None
    if roster is not None or team_rosters:
        roster_by_tracklet = {}
        for tid in spans:
            team = candidate_teams.get(tid)
            roster_by_tracklet[tracklet_key(game, tid)] = (
                team_rosters.get(team, []) if team_rosters else roster or []
            )
    if strong_number_policy is not None:
        locks, lock_detail = lock_strong_numbers(
            vote_rows, roster_by_tracklet, policy=strong_number_policy,
        )
        vote_counts = {
            key: collections.Counter(row["full_read_counts"])
            for key, row in lock_detail.items()
            if row["full_read_counts"]
        }
        bout_detail = {}
        lock_mode = "strong_stratified_full_read"
    else:
        vote_counts, bout_detail = aggregate_digit_bouts(
            vote_rows, roster_by_tracklet, bout_gap=bout_gap,
            require_subject_safe=require_subject_safe,
        )
        locks, lock_detail = lock_numbers(vote_counts, min_votes=min_votes)
        lock_mode = "legacy_bout"
    overrides = overrides or {"tracklets": {}, "allow_overlap_merges": []}
    locks, roles, teams, manual_locked = apply_review_overrides(
        locks, roles, teams, overrides, game,
    )
    if overrides.get("unreviewed_policy") == "pending":
        locks = {
            key: number for key, number in locks.items()
            if tracklet_id_of(key) in manual_locked
        }
    elif overrides.get("unreviewed_policy") not in {None, "allow_auto"}:
        raise ValueError("unreviewed_policy must be pending or allow_auto")
    identities, grouping_pending = assign_identities(
        locks, teams, spans, roles=roles, overlap_waivers=load_overlap_waivers(overrides),
    )
    for identity in identities.values():
        if any(tid in manual_locked for tid in identity["tracklets"]):
            identity["decision_tier"] = "manual_lock"
        elif strong_number_policy is not None:
            identity["decision_tier"] = "auto_number_strong"

    assignments: dict[int, dict] = {}
    anchor_tracklets: dict[int, str] = {}
    for name, ident in identities.items():
        for tid in ident["tracklets"]:
            assignments[tid] = {
                "identity_id": name,
                "jersey_number": ident["number"],
                "team": ident["team"],
                "decision_tier": ident["decision_tier"],
            }
            anchor_tracklets[tid] = name

    locked_tids = set(assignments)
    candidates = [t for t in spans if t not in locked_tids and obs_count[t] >= min_obs]
    pending = sorted(t for t in spans if t not in locked_tids)
    return {
        "game": game,
        "spans": spans,
        "locks": locks,
        "lock_mode": lock_mode,
        "lock_detail": lock_detail,
        "bout_evidence": bout_detail,
        "team_evidence": team_evidence,
        "identities": identities,
        "grouping_pending": grouping_pending,
        "manual_locked": manual_locked,
        "assignments": assignments,
        "anchor_tracklets": anchor_tracklets,
        "candidates": candidates,
        "pending": pending,
    }


def _cmd_assign(args: argparse.Namespace) -> dict:
    tracklet_rows = load_jsonl(args.tracklets)
    roster = None
    if args.roster:
        roster = [int(token) for token in args.roster.split(",") if token.strip()]
        if not roster:
            raise ValueError("--roster given but no valid numbers parsed")
    overrides = load_review_overrides(args.review_overrides, args.game)
    team_rosters = None
    if args.team_rosters:
        payload = _read_team_rosters(args.team_rosters)
        team_rosters = payload
        if roster is None:
            roster = sorted({number for numbers in payload.values() for number in numbers})
    strong_number_policy = None
    if args.strong_number_policy:
        strong_number_policy = json.loads(args.strong_number_policy.read_text(encoding="utf-8"))
        if not isinstance(strong_number_policy, dict):
            raise ValueError("strong number policy must be a JSON object")
    core = build_safe_assignments(
        tracklet_rows=tracklet_rows,
        vote_rows=load_jsonl(args.votes),
        team_rows=load_jsonl(args.team_file) if args.team_file else None,
        game=args.game,
        roster=roster,
        team_rosters=team_rosters,
        overrides=overrides,
        min_votes=args.min_votes,
        bout_gap=args.bout_gap,
        min_obs=args.min_obs,
        strong_number_policy=strong_number_policy,
    )
    spans = core["spans"]
    locks = core["locks"]
    lock_detail = core["lock_detail"]
    bout_detail = core["bout_evidence"]
    team_evidence = core["team_evidence"]
    identities = core["identities"]
    grouping_pending = core["grouping_pending"]
    manual_locked = core["manual_locked"]
    assignments = core["assignments"]
    anchor_tracklets = core["anchor_tracklets"]
    candidates = core["candidates"]
    proposals: dict[int, dict] = {}
    pending = core["pending"]
    model_info = None
    if args.rank_appearance and candidates and anchor_tracklets:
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
        proposals, _ = rank_anchor_proposals(
            candidates, anchor_tracklets, score_fn, model["threshold"],
        )
        model_info = {"features": model["features"], "threshold": model["threshold"],
                      **model["info"]}

    render_rows = build_render_rows(tracklet_rows, assignments)
    args.out_tracks.parent.mkdir(parents=True, exist_ok=True)
    with args.out_tracks.open("w", encoding="utf-8") as fh:
        for row in render_rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")

    report = {
        "game": args.game,
        "locks": {
            key: {
                "number": n,
                "votes": lock_detail.get(key, {}),
                "source": "manual_review" if tracklet_id_of(key) in manual_locked else core["lock_mode"],
            }
            for key, n in sorted(locks.items())
        },
        "bout_evidence": bout_detail,
        "team_evidence": {str(t): row for t, row in sorted(team_evidence.items())},
        "identities": identities,
        "appearance_proposals": {str(t): a for t, a in sorted(proposals.items())},
        "attachments": {},
        "pending": sorted(pending),
        "grouping_pending": {str(t): row for t, row in sorted(grouping_pending.items())},
        "review_overrides": str(args.review_overrides) if args.review_overrides else None,
        "appearance_model": model_info,
        "n_tracklets": len(spans),
        "n_assigned": len(assignments),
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
    p.add_argument("--max-neighbor-overlap", default=DEFAULT_MAX_NEIGHBOR_OVERLAP, type=float,
                   help="reject crops overlapping another player above this fraction")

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
                   help="tracks_team.jsonl; omitted -> every number lock stays pending")
    p.add_argument("--roster", default=None,
                   help="comma-separated candidates used to resolve safe partial/single-digit reads")
    p.add_argument("--team-rosters", default=None, type=Path,
                   help="JSON object mapping team label to candidate jersey-number list")
    p.add_argument("--review-overrides", default=None, type=Path,
                   help="reviewed role/team/veto/manual-lock JSON; schema_version=1")
    p.add_argument("--out-tracks", required=True, type=Path)
    p.add_argument("--out-decisions", default=None, type=Path)
    p.add_argument("--min-votes", default=DEFAULT_MIN_VOTES, type=int)
    p.add_argument("--bout-gap", default=DEFAULT_BOUT_GAP, type=int,
                   help="maximum frame gap inside one correlated viewing bout")
    p.add_argument("--strong-number-policy", default=None, type=Path,
                   help="JSON thresholds for stratified subject-safe full-read locking; "
                        "when omitted, retain the legacy bout lock")
    p.add_argument("--min-obs", default=DEFAULT_MIN_OBS, type=int,
                   help="tracklets with fewer observations never attach (junk detections)")
    p.add_argument("--rank-appearance", action="store_true",
                   help="rank LR proposals for manual review; never auto-attaches")
    p.add_argument("--attach", action="store_true", dest="rank_appearance",
                   help=argparse.SUPPRESS)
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
                                           args.out_dir, args.game, k=args.k,
                                           max_neighbor_overlap_allowed=args.max_neighbor_overlap),
                         ensure_ascii=False))
    elif args.cmd == "read-numbers":
        stage_read_numbers(args.manifest, args.output, args.model, args.endpoint,
                           args.api_key_env, args.roster, args.workers)
    elif args.cmd == "assign":
        if args.rank_appearance and not args.attach_feats and args.video is None:
            ap.error("assign --rank-appearance needs --attach-feats or --video")
        print(json.dumps(_cmd_assign(args), indent=1, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
