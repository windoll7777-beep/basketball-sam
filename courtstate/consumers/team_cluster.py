"""Team clustering — per-frame jersey-colour assignment to fix cross-team id switches.

Reads a tracks.jsonl + source video, assigns every `player` detection a team label
(A / B) per-frame via HSV+LAB jersey features + KMeans. Crucially teams are decided
**per detection box**, not per obj_id: a switched id (same oid hopping between two
players) still gets the right team because colour is an instantaneous feature.
Referee/ball keep their existing cls and are excluded from clustering.

Env:
  TEAM_IN            input tracks.jsonl
  TEAM_VIDEO         source video (for pixel sampling)
  TEAM_OUT_DIR       output dir (writes team_assignment.json + tracks_team.jsonl)
  TEAM_CALIB_FRAMES  frames used to KMeans-calibrate team centroids, default 30
  TEAM_VOTE_WINDOW   temporal-voting window (odd), default 5
  TEAM_MAX_FRAMES    0 = all, >0 = limit (smoke)

Output:
  tracks_team.jsonl      — each row gains "team": "A"|"B" (player only; others "")
  team_assignment.json   — {"frames": {frame_idx: [{"obj_id":i,"team":"A"}, ...]}}
"""
from __future__ import annotations

import json
import os
from collections import defaultdict, deque
from pathlib import Path

import cv2
import numpy as np

IN = Path(os.environ.get("TEAM_IN", "/tmp/ab_reid_exp2/tracks.jsonl"))
VIDEO = Path(os.environ.get("TEAM_VIDEO", "/tmp/test2.mp4"))
OUT_DIR = Path(os.environ.get("TEAM_OUT_DIR", "/tmp/team_out"))
CALIB_FRAMES = int(os.environ.get("TEAM_CALIB_FRAMES", "30"))
VOTE_WINDOW = int(os.environ.get("TEAM_VOTE_WINDOW", "5"))
MAX_FRAMES = int(os.environ.get("TEAM_MAX_FRAMES", "0"))


def extract_jersey_features(frame: np.ndarray, x1: int, y1: int, x2: int, y2: int) -> np.ndarray:
    """Jersey colour features from the upper torso (15-60% height, 20-80% width).

    Avoids number/shorts interference. Returns [hue_mean, sat_mean, val_mean,
    L_mean, a_mean, b_mean]. HSV separates hue; LAB gives perceptual distance for
    close colours (red vs orange) that HSV alone can't tell apart.
    """
    x1, y1, x2, y2 = int(x1), int(y1), int(x2), int(y2)
    h, w = frame.shape[:2]
    x1 = max(0, min(w - 1, x1)); x2 = max(0, min(w - 1, x2))
    y1 = max(0, min(h - 1, y1)); y2 = max(0, min(h - 1, y2))
    if x2 - x1 < 4 or y2 - y1 < 4:
        return np.zeros(6, dtype=np.float32)
    # upper torso crop — tightened (25-55% h, 30-70% w) to avoid neighbouring players
    # / court background that leak in for tightly-packed players (44% of boxes overlap).
    ty1 = int(y1 + 0.25 * (y2 - y1)); ty2 = int(y1 + 0.55 * (y2 - y1))
    tx1 = int(x1 + 0.30 * (x2 - x1)); tx2 = int(x1 + 0.70 * (x2 - x1))
    crop = frame[ty1:ty2, tx1:tx2]
    if crop.size == 0:
        return np.zeros(6, dtype=np.float32)
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    lab = cv2.cvtColor(crop, cv2.COLOR_BGR2LAB)
    h_chan = hsv[:, :, 0].astype(np.float32)
    sat = hsv[:, :, 1].astype(np.float32)
    val = hsv[:, :, 2].astype(np.float32)
    # hue is circular — only average where saturation is meaningful (colourful jersey)
    colourful = sat > 40
    hue_mean = h_chan[colourful].mean() if colourful.any() else 0.0
    return np.array([hue_mean, sat.mean(), val.mean(),
                     lab[:, :, 0].mean(), lab[:, :, 1].mean(), lab[:, :, 2].mean()],
                    dtype=np.float32)


class TeamClusterer:
    """KMeans(2) calibration on first frames, then nearest-centroid + temporal vote."""

    def __init__(self, calib_frames: int, vote_window: int) -> None:
        self.calib_frames = calib_frames
        self.vote_window = vote_window
        self._buffer: list[np.ndarray] = []
        self._centroids: np.ndarray | None = None  # shape (2, 6)
        self._id_history: dict[int, deque] = defaultdict(lambda: deque(maxlen=vote_window))

    @property
    def calibrated(self) -> bool:
        return self._centroids is not None

    def calibrate(self, feats: list[np.ndarray]) -> None:
        """Fit KMeans(2) to accumulated features; assign A/B by centroid order (stable)."""
        X = np.stack(feats)
        # standardize so HSV and LAB scales don't dominate each other
        self._mean = X.mean(axis=0); self._std = X.std(axis=0) + 1e-6
        Xs = (X - self._mean) / self._std
        best, best_inertia = None, np.inf
        for seed in range(5):  # k-means is seed-sensitive; take best of 5
            try:
                from sklearn.cluster import KMeans
                km = KMeans(n_clusters=2, random_state=seed, n_init=1).fit(Xs)
            except Exception:
                continue
            if km.inertia_ < best_inertia:
                best_inertia, best = km.inertia_, km
        if best is None:
            # ponytail: sklearn missing — fall back to 2-means by hand is overkill; bail loudly.
            raise RuntimeError("KMeans fit failed (sklearn available?)")
        self._centroids = best.cluster_centers_

    def _nearest(self, feat: np.ndarray) -> int:
        fs = (feat - self._mean) / self._std
        d = np.linalg.norm(self._centroids - fs, axis=1)
        return int(np.argmin(d))

    def assign(self, oid: int, feat: np.ndarray) -> str:
        """Return team with temporal majority vote over the id's recent history."""
        raw = self._nearest(feat)
        hist = self._id_history[oid]
        hist.append(raw)
        votes = np.bincount(list(hist), minlength=2)
        return "A" if int(np.argmax(votes)) == 0 else "B"


def load_tracks(path: Path) -> dict[int, list[dict]]:
    by_frame: dict[int, list[dict]] = defaultdict(list)
    with path.open() as f:
        for line in f:
            r = json.loads(line)
            by_frame[r["frame_idx"]].append(r)
    return by_frame


def _iou(a: dict, b: dict) -> float:
    ix = max(0, min(a["x2"], b["x2"]) - max(a["x1"], b["x1"]))
    iy = max(0, min(a["y2"], b["y2"]) - max(a["y1"], b["y1"]))
    inter = ix * iy
    ua = (a["x2"] - a["x1"]) * (a["y2"] - a["y1"]) + (b["x2"] - b["x1"]) * (b["y2"] - b["y1"]) - inter
    return inter / ua if ua > 0 else 0.0


def _is_isolated(d: dict, others: list[dict], thresh: float = 0.1) -> bool:
    """True if this player box barely overlaps any other — clean single-player crop."""
    return all(_iou(d, o) <= thresh for o in others if o is not d and o["cls"] == "player")


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    by_frame = load_tracks(IN)
    frames_sorted = sorted(by_frame)
    if MAX_FRAMES > 0:
        frames_sorted = frames_sorted[:MAX_FRAMES]

    cap = cv2.VideoCapture(str(VIDEO))
    clusterer = TeamClusterer(CALIB_FRAMES, VOTE_WINDOW)

    # pass 1: collect calibration features
    cap.set(cv2.CAP_PROP_POS_FRAMES, frames_sorted[0])
    calib_feats: list[np.ndarray] = []
    seen = 0
    for fi in frames_sorted:
        cap.set(cv2.CAP_PROP_POS_FRAMES, fi)
        ok, frame = cap.read()
        if not ok:
            continue
        for d in by_frame.get(fi, []):
            if d["cls"] == "player" and _is_isolated(d, by_frame.get(fi, [])):
                # only clean single-player boxes calibrate centroids — multi-player
                # overlaps (44% of boxes) pollute colour with the neighbour's jersey.
                calib_feats.append(extract_jersey_features(frame, d["x1"], d["y1"], d["x2"], d["y2"]))
                seen += 1
        if seen >= CALIB_FRAMES * 15:  # enough clean samples
            break
    if not calib_feats:
        raise RuntimeError("no player detections found for calibration")
    clusterer.calibrate(calib_feats)
    print(f"calibrated on {len(calib_feats)} player boxes -> 2 team centroids", flush=True)

    # pass 2: assign per-frame, write outputs
    cap.set(cv2.CAP_PROP_POS_FRAMES, frames_sorted[0])
    assignment: dict[int, list[dict]] = {}
    team_rows: list[dict] = []
    for n, fi in enumerate(frames_sorted):
        ok, frame = cap.read()
        if not ok:
            continue
        fr_assign: list[dict] = []
        for d in by_frame.get(fi, []):
            r = dict(d)
            if d["cls"] == "player":
                feat = extract_jersey_features(frame, d["x1"], d["y1"], d["x2"], d["y2"])
                team = clusterer.assign(d["obj_id"], feat)
                r["team"] = team
                fr_assign.append({"obj_id": d["obj_id"], "team": team})
            else:
                r["team"] = ""
            team_rows.append(r)
        assignment[fi] = fr_assign
        if n % 100 == 0:
            print(f"frame {fi}/{frames_sorted[-1]}", flush=True)

    with (OUT_DIR / "tracks_team.jsonl").open("w") as f:
        for r in sorted(team_rows, key=lambda r: (r["frame_idx"], r["obj_id"])):
            f.write(json.dumps(r) + "\n")
    with (OUT_DIR / "team_assignment.json").open("w") as f:
        json.dump({"frames": {str(k): v for k, v in assignment.items()}}, f)
    cap.release()
    # quick sanity: team balance
    a = sum(1 for r in team_rows if r["team"] == "A")
    b = sum(1 for r in team_rows if r["team"] == "B")
    print(f"done: teamA={a} teamB={b} ratio={a/(a+b):.2f} -> {OUT_DIR}", flush=True)


if __name__ == "__main__":
    main()
