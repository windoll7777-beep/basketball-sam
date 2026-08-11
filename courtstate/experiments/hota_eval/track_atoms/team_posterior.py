"""Per-observation team mixture with explicit unknown/outlier rejection.

This module replaces the legacy "KMeans then overwrite every track with its
majority team" behaviour for development experiments.  It keeps observation
posteriors and never changes a raw track's labels to its majority.  Cluster
semantics remain unknown unless a strong number/roster anchor or equivalent
reviewed team anchor orients at least one mixture component.
"""

from __future__ import annotations

import collections
import hashlib
from pathlib import Path

import cv2
import numpy as np

from team_cluster_v2 import _is_isolated, extract_jersey_features


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def resolve_frame(frames_dir: Path, frame_idx: int) -> Path | None:
    for name in (f"f{frame_idx:06d}.jpg", f"{frame_idx:06d}.jpg", f"{frame_idx}.jpg"):
        path = frames_dir / name
        if path.is_file():
            return path
    return None


def extract_observation_features(
    tracklet_rows: list[dict], frames_dir: Path
) -> tuple[list[dict], dict[str, str]]:
    """Extract deterministic fixed-torso colour features and frame checksums."""
    by_frame: dict[int, list[dict]] = collections.defaultdict(list)
    for row in tracklet_rows:
        by_frame[int(row["frame_idx"])].append(row)
    output = []
    frame_hashes = {}
    for frame_idx, rows in sorted(by_frame.items()):
        frame_path = resolve_frame(frames_dir, frame_idx)
        if frame_path is None:
            raise ValueError(f"missing source frame {frame_idx}")
        frame_hashes[str(frame_idx)] = sha256_file(frame_path)
        frame = cv2.imread(str(frame_path))
        if frame is None:
            raise ValueError(f"cannot decode source frame {frame_path}")
        for row in sorted(rows, key=lambda value: int(value["tracklet_id"])):
            feature = extract_jersey_features(
                frame,
                int(row["x1"]), int(row["y1"]), int(row["x2"]), int(row["y2"]),
            )
            output.append({
                "tracklet_id": int(row["tracklet_id"]),
                "frame_idx": frame_idx,
                "feature": [round(float(value), 6) for value in feature],
                "isolated": bool(_is_isolated(row, rows)),
            })
    return output, frame_hashes


def fit_team_posterior(
    feature_rows: list[dict],
    anchors: dict[int, str],
    *,
    outlier_quantile: float = 0.05,
    min_component_posterior: float = 0.90,
    random_state: int = 0,
) -> tuple[list[dict], dict]:
    """Fit a two-component diagonal GMM and retain reject options.

    The returned probability is the fitted mixture posterior, not a calibrated
    probability of real team correctness.  Component-to-team semantics are
    oriented only from ``anchors``.  With one anchored team, the complementary
    component is inferred as the opponent under the explicit two-team game
    assumption and is recorded as such in the model report.
    """
    from sklearn.mixture import GaussianMixture
    from sklearn.preprocessing import RobustScaler

    if not 0.0 < outlier_quantile < 0.5:
        raise ValueError("outlier_quantile must be in (0, 0.5)")
    if not 0.5 <= min_component_posterior <= 1.0:
        raise ValueError("min_component_posterior must be in [0.5, 1]")
    if len(feature_rows) < 4:
        raise ValueError("at least four feature rows are required")
    features = np.asarray([row["feature"] for row in feature_rows], dtype=np.float64)
    calibration_mask = np.asarray([bool(row["isolated"]) for row in feature_rows])
    calibration = features[calibration_mask]
    if len(calibration) < 4:
        raise ValueError("at least four isolated observations are required")

    scaler = RobustScaler().fit(calibration)
    standardized = scaler.transform(features)
    calibration_standardized = standardized[calibration_mask]
    mixture = GaussianMixture(
        n_components=2,
        covariance_type="diag",
        random_state=random_state,
        n_init=5,
        reg_covar=1e-4,
    ).fit(calibration_standardized)
    posterior = mixture.predict_proba(standardized)
    component = posterior.argmax(axis=1)
    confidence = posterior.max(axis=1)
    log_likelihood = mixture.score_samples(standardized)
    calibration_likelihood = mixture.score_samples(calibration_standardized)
    outlier_threshold = float(np.quantile(calibration_likelihood, outlier_quantile))

    component_anchor_votes: dict[int, collections.Counter] = collections.defaultdict(collections.Counter)
    for index, row in enumerate(feature_rows):
        team = anchors.get(int(row["tracklet_id"]))
        if team not in {"A", "B"}:
            continue
        if log_likelihood[index] < outlier_threshold:
            continue
        if confidence[index] < min_component_posterior:
            continue
        component_anchor_votes[int(component[index])][team] += 1

    component_to_team: dict[int, str] = {}
    for cluster, votes in sorted(component_anchor_votes.items()):
        if len(votes) != 1:
            raise ValueError(f"anchor teams conflict inside component {cluster}: {dict(votes)}")
        component_to_team[cluster] = next(iter(votes))
    complement_inferred = False
    if len(component_to_team) == 1:
        cluster, team = next(iter(component_to_team.items()))
        component_to_team[1 - cluster] = "B" if team == "A" else "A"
        complement_inferred = True
    elif len(component_to_team) == 2 and len(set(component_to_team.values())) != 2:
        raise ValueError("both mixture components mapped to the same team")

    predictions = []
    for index, row in enumerate(feature_rows):
        status = "cluster_only"
        team = "unknown"
        if log_likelihood[index] < outlier_threshold:
            status = "outlier"
        elif confidence[index] < min_component_posterior:
            status = "unknown"
        elif int(component[index]) in component_to_team:
            team = component_to_team[int(component[index])]
            status = "accepted"
        predictions.append({
            "tracklet_id": int(row["tracklet_id"]),
            "frame_idx": int(row["frame_idx"]),
            "team": team,
            "status": status,
            "component": int(component[index]),
            "component_posterior": {
                "0": round(float(posterior[index, 0]), 8),
                "1": round(float(posterior[index, 1]), 8),
            },
            "max_component_posterior": round(float(confidence[index]), 8),
            "log_likelihood": round(float(log_likelihood[index]), 8),
            "isolated": bool(row["isolated"]),
        })

    model = {
        "feature": "fixed_torso_hsv_lab_mean_v1",
        "scaler": "robust_scaler_on_isolated_observations",
        "mixture": "two_component_diagonal_gmm",
        "random_state": random_state,
        "calibration_observations": int(calibration_mask.sum()),
        "outlier_quantile": outlier_quantile,
        "outlier_log_likelihood_threshold": round(outlier_threshold, 8),
        "min_component_posterior": min_component_posterior,
        "component_to_team": {str(key): value for key, value in sorted(component_to_team.items())},
        "component_anchor_votes": {
            str(key): dict(value) for key, value in sorted(component_anchor_votes.items())
        },
        "single_anchor_complement_inference": complement_inferred,
        "team_probability_calibrated": False,
    }
    return predictions, model


def summarize_track_team(
    predictions: list[dict],
    *,
    min_known_observations: int = 3,
    min_known_fraction: float = 0.80,
    min_stable_fraction: float = 0.90,
    transition_min_fraction: float = 0.20,
    outlier_track_fraction: float = 0.50,
) -> dict[int, dict]:
    """Summarize without overwriting the per-observation sequence."""
    by_track: dict[int, list[dict]] = collections.defaultdict(list)
    for row in predictions:
        by_track[int(row["tracklet_id"])].append(row)
    output = {}
    for tid, rows in sorted(by_track.items()):
        rows.sort(key=lambda row: int(row["frame_idx"]))
        status_counts = collections.Counter(row["status"] for row in rows)
        team_counts = collections.Counter(
            row["team"] for row in rows if row["status"] == "accepted"
        )
        total = len(rows)
        known = sum(team_counts.values())
        known_fraction = known / total if total else 0.0
        outlier_fraction = status_counts["outlier"] / total if total else 0.0
        top_team, top_count = team_counts.most_common(1)[0] if team_counts else (None, 0)
        stable_fraction = top_count / known if known else 0.0
        team_fractions = {
            team: count / known for team, count in team_counts.items()
        } if known else {}

        status = "team_unknown"
        accepted_team = None
        if outlier_fraction >= outlier_track_fraction:
            status = "outlier"
        elif (
            team_fractions.get("A", 0.0) >= transition_min_fraction
            and team_fractions.get("B", 0.0) >= transition_min_fraction
        ):
            status = "suspected_team_transition"
        elif (
            known >= min_known_observations
            and known_fraction >= min_known_fraction
            and stable_fraction >= min_stable_fraction
        ):
            status = "accepted"
            accepted_team = top_team

        output[tid] = {
            "status": status,
            "team": accepted_team or "unknown",
            "observations": total,
            "status_counts": dict(status_counts),
            "team_counts": dict(team_counts),
            "known_fraction": round(known_fraction, 6),
            "stable_fraction": round(stable_fraction, 6),
            "outlier_fraction": round(outlier_fraction, 6),
            "role_evidence": (
                "non_player_or_colour_model_outlier" if status == "outlier" else "none"
            ),
        }
    return output
