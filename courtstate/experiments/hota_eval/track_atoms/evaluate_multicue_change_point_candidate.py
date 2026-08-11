"""Evaluate a conservative multi-cue change-point candidate on CBA Gold.

The candidate scans every adjacent observation in each raw track.  A cut needs
an appearance change *and* a second cue family (motion, box scale, detector
confidence/occlusion, frame gap, or a stable legacy-team flip).  The old forced
A/B team label is never sufficient by itself.  Historical number reads are
checksum-bound and audited, but remain pair-only diagnostics because they were
sampled from review packages rather than from the full raw-track timeline.

Thresholds are selected leave-one-game-out.  A training point is eligible only
when it creates no cut between adjacent observations assigned to the same Gold
component and no candidate inside a clean ``same_identity`` review interval.
Questionable held pairs are excluded from both fitting and main scores.
"""

from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import math
import shutil
from collections import Counter, defaultdict
from pathlib import Path

from audit_automatic_identity_benchmark_readiness import (
    ReadinessError,
    _read_json,
    _read_jsonl,
    _reject_test10,
    _verify_file,
    _write_json,
    sha256_file,
)
from build_gta_official_splitter_feature_cache import (
    GTASplitterCacheError,
    _load_samples,
    _write_jsonl,
)
from evaluate_gta_official_splitter_candidate import (
    GTASplitterEvaluationError,
    _bind_pairs,
    _load_cache,
    _load_temporal,
)
from detect_track_atom_boundaries import appearance_distance, jersey_histogram


DEFAULT_CONFIG = Path(__file__).with_name(
    "multicue_change_point_benchmark_config.json"
)
FEATURE_FIELDS = (
    "appearance_anchor_distance",
    "appearance_window_distance",
    "bbox_scale_change",
    "frame_gap",
    "jersey_anchor_distance",
    "jersey_window_distance",
    "motion_jump_per_frame",
    "motion_prediction_residual",
    "occlusion_score_drop",
    "pose_torso_anchor_distance",
    "pose_torso_window_distance",
)
SECONDARY_FIELDS = (
    "bbox_scale_change",
    "frame_gap",
    "jersey_window_distance",
    "motion_jump_per_frame",
    "motion_prediction_residual",
    "occlusion_score_drop",
    "pose_torso_window_distance",
)


class MultiCueEvaluationError(GTASplitterEvaluationError):
    """The multi-cue input, feature, or evaluation contract is invalid."""


def _finite(value: object) -> bool:
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(float(value))
    )


def _validate_policy(config: dict) -> dict:
    if config.get("schema_version") != 1 or config.get("test10_opened") is not False:
        raise MultiCueEvaluationError("multi-cue config safety mismatch")
    policy = config.get("feature_policy")
    if not isinstance(policy, dict):
        raise MultiCueEvaluationError("feature policy is missing")
    for key in (
        "context_observations",
        "minimum_context_observations",
        "suppression_frames",
    ):
        if not isinstance(policy.get(key), int) or policy[key] < 0:
            raise MultiCueEvaluationError(f"invalid feature policy: {key}")
    if policy["context_observations"] < 1 or policy["minimum_context_observations"] < 1:
        raise MultiCueEvaluationError("context sizes must be positive")
    if policy["minimum_context_observations"] > policy["context_observations"]:
        raise MultiCueEvaluationError("minimum context exceeds context window")
    fraction = policy.get("team_stable_fraction")
    if not _finite(fraction) or not 0.5 < float(fraction) <= 1.0:
        raise MultiCueEvaluationError("team stable fraction is invalid")
    number = policy.get("number_full_consensus")
    if not isinstance(number, dict):
        raise MultiCueEvaluationError("number consensus policy is missing")
    for key in ("bucket_frames", "minimum_temporal_buckets", "minimum_votes"):
        if not isinstance(number.get(key), int) or number[key] < 1:
            raise MultiCueEvaluationError(f"invalid number policy: {key}")
    if not _finite(number.get("minimum_fraction")) or not 0 < float(
        number["minimum_fraction"]
    ) <= 1:
        raise MultiCueEvaluationError("number minimum fraction is invalid")
    return policy


def _resolve_auxiliary(
    repo_root: Path, bindings: object, description: str
) -> tuple[dict[str, list[dict]], dict[str, dict]]:
    if not isinstance(bindings, dict):
        raise MultiCueEvaluationError(f"{description} bindings are missing")
    rows = {}
    provenance = {}
    for game, binding in sorted(bindings.items()):
        _reject_test10(game, description)
        path, digest = _verify_file(repo_root, binding, f"{game} {description}")
        rows[game] = _read_jsonl(path, f"{game} {description}")
        provenance[game] = {"path": str(path), "sha256": digest}
    return rows, provenance


def _raw_key(row: dict) -> str:
    tracklet = row.get("tracklet_id", row.get("obj_id"))
    if tracklet is None:
        raise MultiCueEvaluationError("team row has no tracklet id")
    return f"{int(row.get('shot_id', 0))}:{int(tracklet)}"


def _bbox(row: dict) -> tuple[float, float, float, float]:
    try:
        values = tuple(float(row[key]) for key in ("x1", "y1", "x2", "y2"))
    except (KeyError, TypeError, ValueError) as exc:
        raise MultiCueEvaluationError("observation bbox is invalid") from exc
    if not all(math.isfinite(value) for value in values):
        raise MultiCueEvaluationError("observation bbox is non-finite")
    return values


def _team_by_feature(
    samples: list[dict], team_rows: dict[str, list[dict]]
) -> tuple[dict[int, str], dict]:
    sample_games = {row["game"] for row in samples}
    if not set(team_rows).issubset(sample_games):
        raise MultiCueEvaluationError("team input contains an unexpected game")
    sample_lookup = {
        (
            row["game"],
            row["raw_tracklet_key"],
            int(row["frame_idx"]),
            tuple(float(value) for value in row["bbox_xyxy"]),
        ): int(row["feature_index"])
        for row in samples
    }
    if len(sample_lookup) != len(samples):
        raise MultiCueEvaluationError("feature samples are not uniquely keyed")
    result = {}
    counts = Counter()
    seen = set()
    for game, rows in sorted(team_rows.items()):
        for row in rows:
            key = (game, _raw_key(row), int(row["frame_idx"]), _bbox(row))
            value = row.get("team")
            if value not in {"A", "B"}:
                raise MultiCueEvaluationError("legacy team value is not A/B")
            # Team files cover the whole source clip whereas the frozen feature
            # cache covers the Gold window only.  Ignore legitimate out-of-scope
            # rows, then require exact coverage of every in-scope sample below.
            if key not in sample_lookup:
                continue
            if key in seen:
                raise MultiCueEvaluationError("duplicate in-scope team observation")
            seen.add(key)
            feature_index = sample_lookup[key]
            result[feature_index] = value
            counts[game] += 1
    expected = Counter(row["game"] for row in samples if row["game"] in team_rows)
    if counts != expected:
        raise MultiCueEvaluationError(
            f"team/sample coverage mismatch: {dict(counts)} != {dict(expected)}"
        )
    return result, {
        "forced_binary_legacy_evidence": True,
        "games_available": len(team_rows),
        "observations_available": len(result),
    }


def _track_index(samples: list[dict]) -> tuple[dict, dict[int, tuple[tuple[str, str], int]]]:
    tracks = defaultdict(list)
    for sample in samples:
        tracks[(sample["game"], sample["raw_tracklet_key"])].append(sample)
    positions = {}
    for key, rows in tracks.items():
        rows.sort(key=lambda row: (int(row["frame_idx"]), int(row["feature_index"])))
        frames = [int(row["frame_idx"]) for row in rows]
        if frames != sorted(set(frames)):
            raise MultiCueEvaluationError(f"raw track has duplicate frames: {key}")
        for position, row in enumerate(rows):
            positions[int(row["feature_index"])] = (key, position)
    if len(positions) != len(samples):
        raise MultiCueEvaluationError("track index lost observations")
    return dict(tracks), positions


def _pose_keypoints_by_feature(
    repo_root: Path, binding: object, samples: list[dict]
) -> tuple[dict, dict, dict]:
    binding_path, binding_sha = _verify_file(
        repo_root, binding, "multi-cue pose bindings"
    )
    payload = _read_json(binding_path, "multi-cue pose bindings")
    if payload.get("schema_version") != 1 or payload.get("test10_opened") is not False:
        raise MultiCueEvaluationError("pose binding safety mismatch")
    extractor_path, extractor_sha = _verify_file(
        repo_root, payload.get("extractor_source"), "pose extractor source"
    )
    model = payload.get("model")
    games = payload.get("games")
    if (
        not isinstance(model, dict)
        or not isinstance(model.get("sha256"), str)
        or not isinstance(games, dict)
    ):
        raise MultiCueEvaluationError("pose binding model/games are missing")
    sample_by_index = {int(row["feature_index"]): row for row in samples}
    expected_games = {row["game"] for row in samples}
    if set(games) != expected_games:
        raise MultiCueEvaluationError("pose binding game scope mismatch")
    keypoints = {}
    provenance = {
        "binding": {"path": str(binding_path), "sha256": binding_sha},
        "extractor_source": {
            "path": str(extractor_path),
            "sha256": extractor_sha,
        },
        "games": {},
    }
    sources = Counter()
    for game, entry in sorted(games.items()):
        if not isinstance(entry, dict):
            raise MultiCueEvaluationError(f"pose entry is invalid: {game}")
        input_path, input_sha = _verify_file(
            repo_root, entry.get("input"), f"{game} pose input"
        )
        manifest_path, manifest_sha = _verify_file(
            repo_root, entry.get("manifest"), f"{game} pose manifest"
        )
        rows_path, rows_sha = _verify_file(
            repo_root, entry.get("rows"), f"{game} pose rows"
        )
        manifest = _read_json(manifest_path, f"{game} pose manifest")
        if (
            manifest.get("schema_version") != 1
            or manifest.get("extract_mode") != "component_observation_pose"
            or manifest.get("game_id") != game
            or manifest.get("inputs", {}).get("components", {}).get("sha256")
            != input_sha
            or manifest.get("inputs", {}).get("model", {}).get("sha256")
            != model["sha256"]
            or manifest.get("outputs", {}).get("pose.jsonl") != rows_sha
        ):
            raise MultiCueEvaluationError(f"pose manifest binding mismatch: {game}")
        rows = _read_jsonl(rows_path, f"{game} pose rows")
        expected_count = sum(row["game"] == game for row in samples)
        if len(rows) != expected_count or manifest.get("summary", {}).get(
            "observations"
        ) != expected_count:
            raise MultiCueEvaluationError(f"pose observation count mismatch: {game}")
        for row in rows:
            obj_id = row.get("obj_id")
            if not isinstance(obj_id, int) or isinstance(obj_id, bool):
                raise MultiCueEvaluationError("pose row obj_id is invalid")
            feature_index = obj_id - 1
            sample = sample_by_index.get(feature_index)
            if sample is None or sample["game"] != game:
                raise MultiCueEvaluationError("pose row does not map to feature sample")
            if (
                int(row.get("frame_idx", -1)) != int(sample["frame_idx"])
                or [int(value) for value in row.get("box", [])]
                != [int(round(float(value))) for value in sample["bbox_xyxy"]]
            ):
                raise MultiCueEvaluationError("pose row frame/bbox mismatch")
            if feature_index in keypoints:
                raise MultiCueEvaluationError("duplicate pose feature index")
            source = row.get("pose_source")
            if source not in {"full", "small", "missing"}:
                raise MultiCueEvaluationError("pose source is invalid")
            sources[source] += 1
            pose = row.get("pose")
            points = pose.get("keypoints") if isinstance(pose, dict) else None
            quality = pose.get("pose_quality") if isinstance(pose, dict) else None
            if not _finite(quality):
                raise MultiCueEvaluationError("pose quality is invalid")
            if source == "missing":
                if float(quality) != 0.0:
                    raise MultiCueEvaluationError("missing pose has nonzero quality")
                keypoints[feature_index] = None
            else:
                if not isinstance(points, list) or len(points) != 17:
                    raise MultiCueEvaluationError("pose keypoints are malformed")
                for point in points:
                    if (
                        not isinstance(point, list)
                        or len(point) != 2
                        or not all(_finite(value) for value in point)
                    ):
                        raise MultiCueEvaluationError("pose keypoint is invalid")
                keypoints[feature_index] = points
        provenance["games"][game] = {
            "input": {"path": str(input_path), "sha256": input_sha},
            "manifest": {"path": str(manifest_path), "sha256": manifest_sha},
            "rows": {"path": str(rows_path), "sha256": rows_sha},
        }
    if len(keypoints) != len(samples):
        raise MultiCueEvaluationError("pose extraction lost feature samples")
    return keypoints, {
        "model_sha256": model["sha256"],
        "observations_available": len(samples) - sources["missing"],
        "observations_missing": sources["missing"],
        "source_counts": dict(sorted(sources.items())),
    }, provenance


def _pose_embedding(values: list[float]):
    import numpy as np

    if len(values) != 6 or not all(_finite(value) for value in values):
        raise MultiCueEvaluationError("pose torso colour is malformed")
    hue, saturation, value, lab_l, lab_a, lab_b = (float(item) for item in values)
    angle = hue * 2 * math.pi / 180.0
    return np.asarray(
        [
            math.sin(angle),
            math.cos(angle),
            saturation / 255.0,
            value / 255.0,
            lab_l / 255.0,
            lab_a / 255.0,
            lab_b / 255.0,
        ],
        dtype=float,
    )


def _colour_by_feature(
    samples: list[dict], source_frames: Path, pose_keypoints: dict
) -> tuple[dict, dict, dict, dict]:
    try:
        import cv2
    except ImportError as exc:  # pragma: no cover - environment contract
        raise MultiCueEvaluationError("opencv is required for torso colour") from exc
    _reject_test10(source_frames, "multi-cue source frames")
    by_frame = defaultdict(list)
    for sample in samples:
        by_frame[(sample["game"], int(sample["frame_idx"]))].append(sample)
    import sys

    hota_eval_dir = Path(__file__).resolve().parent.parent
    if str(hota_eval_dir) not in sys.path:
        sys.path.insert(0, str(hota_eval_dir))
    from pose_feature_extract import torso_crop_feature

    descriptors = {}
    pose_colours = {}
    unavailable = 0
    for (game, frame_idx), frame_samples in sorted(by_frame.items()):
        expected_hashes = {row["frame_sha256"] for row in frame_samples}
        if len(expected_hashes) != 1:
            raise MultiCueEvaluationError("one source frame has multiple checksums")
        frame_path = source_frames / game / "frames" / f"f{frame_idx:06d}.jpg"
        if not frame_path.is_file() or sha256_file(frame_path) != next(iter(expected_hashes)):
            raise MultiCueEvaluationError(
                f"source frame checksum mismatch: {game} frame {frame_idx}"
            )
        image = cv2.imread(str(frame_path))
        if image is None:
            raise MultiCueEvaluationError(f"source frame cannot be decoded: {frame_path}")
        for sample in frame_samples:
            x1, y1, x2, y2 = sample["bbox_xyxy"]
            descriptor = jersey_histogram(
                image,
                {"x1": x1, "y1": y1, "x2": x2, "y2": y2},
            )
            index = int(sample["feature_index"])
            descriptors[index] = descriptor
            unavailable += int(descriptor is None)
            points = pose_keypoints.get(index)
            if points is None:
                pose_colours[index] = None
            else:
                pose_colours[index] = _pose_embedding(
                    torso_crop_feature(
                        image,
                        __import__("numpy").asarray(points, dtype=float),
                        tuple(int(round(float(value))) for value in sample["bbox_xyxy"]),
                    )
                )
    if len(descriptors) != len(samples):
        raise MultiCueEvaluationError("torso-colour extraction lost samples")
    if len(pose_colours) != len(samples):
        raise MultiCueEvaluationError("pose torso-colour extraction lost samples")
    return descriptors, pose_colours, {
        "descriptor": "fixed_bbox_torso_hsv_12x4x4_l1",
        "observations_available": len(samples) - unavailable,
        "observations_unavailable": unavailable,
        "pose_guided": False,
        "source_frames": str(source_frames),
        "unique_frames_checksum_validated": len(by_frame),
    }, {
        "descriptor": "pose_shoulder_hip_hsv_lab_circular_embedding",
        "observations_available": sum(value is not None for value in pose_colours.values()),
        "observations_unavailable": sum(value is None for value in pose_colours.values()),
        "pose_guided": True,
    }


def _normalized_mean(features, indices: list[int]):
    import numpy as np

    value = features[np.asarray(indices, dtype=np.int64)].mean(axis=0)
    norm = float(np.linalg.norm(value))
    if not math.isfinite(norm) or norm <= 0:
        raise MultiCueEvaluationError("appearance window has invalid norm")
    return value / norm


def _center_height(sample: dict):
    import numpy as np

    x1, y1, x2, y2 = (float(value) for value in sample["bbox_xyxy"])
    height = max(1.0, y2 - y1)
    return np.asarray([(x1 + x2) / 2, (y1 + y2) / 2], dtype=float), height


def _stable_team(values: list[str | None], minimum_fraction: float) -> tuple[str | None, float]:
    observed = [value for value in values if value in {"A", "B"}]
    if not observed:
        return None, 0.0
    value, count = Counter(observed).most_common(1)[0]
    fraction = count / len(observed)
    return (value if fraction >= minimum_fraction else None), fraction


def _endpoint_features(
    features,
    tracks: dict,
    positions: dict,
    team_by_feature: dict[int, str],
    colour_by_feature: dict,
    pose_colour_by_feature: dict,
    left_index: int,
    right_index: int,
    policy: dict,
) -> dict:
    import numpy as np

    left_binding = positions.get(left_index)
    right_binding = positions.get(right_index)
    if left_binding is None or right_binding is None or left_binding[0] != right_binding[0]:
        raise MultiCueEvaluationError("feature endpoints do not share one raw track")
    key = left_binding[0]
    left_position = left_binding[1]
    right_position = right_binding[1]
    if left_position >= right_position:
        raise MultiCueEvaluationError("feature endpoints are not chronological")
    rows = tracks[key]
    window = policy["context_observations"]
    left_rows = rows[max(0, left_position - window + 1) : left_position + 1]
    right_rows = rows[right_position : min(len(rows), right_position + window)]
    eligible = min(len(left_rows), len(right_rows)) >= policy[
        "minimum_context_observations"
    ]
    left_feature = features[left_index]
    right_feature = features[right_index]
    appearance_anchor = 1.0 - float(np.dot(left_feature, right_feature))
    appearance_window = None
    jersey_anchor = appearance_distance(
        colour_by_feature.get(left_index), colour_by_feature.get(right_index)
    )
    jersey_window = None
    pose_anchor = None
    left_pose = pose_colour_by_feature.get(left_index)
    right_pose = pose_colour_by_feature.get(right_index)
    if left_pose is not None and right_pose is not None:
        pose_anchor = float(np.linalg.norm(left_pose - right_pose) / math.sqrt(7.0))
    pose_window = None
    if eligible:
        left_mean = _normalized_mean(
            features, [int(row["feature_index"]) for row in left_rows]
        )
        right_mean = _normalized_mean(
            features, [int(row["feature_index"]) for row in right_rows]
        )
        appearance_window = 1.0 - float(np.dot(left_mean, right_mean))
        left_colours = [
            colour_by_feature.get(int(row["feature_index"])) for row in left_rows
        ]
        right_colours = [
            colour_by_feature.get(int(row["feature_index"])) for row in right_rows
        ]
        left_colours = [value for value in left_colours if value is not None]
        right_colours = [value for value in right_colours if value is not None]
        if (
            len(left_colours) >= policy["minimum_context_observations"]
            and len(right_colours) >= policy["minimum_context_observations"]
        ):
            left_colour = np.mean(np.stack(left_colours), axis=0)
            right_colour = np.mean(np.stack(right_colours), axis=0)
            left_colour /= max(float(left_colour.sum()), 1e-12)
            right_colour /= max(float(right_colour.sum()), 1e-12)
            jersey_window = appearance_distance(left_colour, right_colour)
        left_pose_values = [
            pose_colour_by_feature.get(int(row["feature_index"])) for row in left_rows
        ]
        right_pose_values = [
            pose_colour_by_feature.get(int(row["feature_index"])) for row in right_rows
        ]
        left_pose_values = [value for value in left_pose_values if value is not None]
        right_pose_values = [value for value in right_pose_values if value is not None]
        if (
            len(left_pose_values) >= policy["minimum_context_observations"]
            and len(right_pose_values) >= policy["minimum_context_observations"]
        ):
            left_pose_mean = np.mean(np.stack(left_pose_values), axis=0)
            right_pose_mean = np.mean(np.stack(right_pose_values), axis=0)
            pose_window = float(
                np.linalg.norm(left_pose_mean - right_pose_mean) / math.sqrt(7.0)
            )

    left_sample = rows[left_position]
    right_sample = rows[right_position]
    left_center, left_height = _center_height(left_sample)
    right_center, right_height = _center_height(right_sample)
    frame_gap = int(right_sample["frame_idx"]) - int(left_sample["frame_idx"])
    if frame_gap <= 0:
        raise MultiCueEvaluationError("feature endpoint frame gap is not positive")
    mean_height = (left_height + right_height) / 2
    motion_jump = float(np.linalg.norm(right_center - left_center) / mean_height / frame_gap)
    velocities = []
    for before, after in zip(left_rows[:-1], left_rows[1:]):
        before_center, _ = _center_height(before)
        after_center, _ = _center_height(after)
        delta = int(after["frame_idx"]) - int(before["frame_idx"])
        if delta > 0:
            velocities.append((after_center - before_center) / delta)
    velocity = np.median(np.stack(velocities), axis=0) if velocities else np.zeros(2)
    residual = float(
        np.linalg.norm(left_center + velocity * frame_gap - right_center) / mean_height
    )
    scale_change = abs(math.log(right_height / left_height))
    left_scores = [float(row.get("score", 1.0)) for row in left_rows]
    right_scores = [float(row.get("score", 1.0)) for row in right_rows]
    context_median = float(np.median(left_scores + right_scores))
    boundary_min = min(
        float(left_sample.get("score", 1.0)), float(right_sample.get("score", 1.0))
    )
    occlusion_drop = max(0.0, context_median - boundary_min)
    minimum_fraction = float(policy["team_stable_fraction"])
    left_team, left_team_fraction = _stable_team(
        [team_by_feature.get(int(row["feature_index"])) for row in left_rows],
        minimum_fraction,
    )
    right_team, right_team_fraction = _stable_team(
        [team_by_feature.get(int(row["feature_index"])) for row in right_rows],
        minimum_fraction,
    )
    result = {
        "appearance_anchor_distance": appearance_anchor,
        "appearance_window_distance": appearance_window,
        "bbox_scale_change": scale_change,
        "context_eligible": eligible,
        "frame_gap": float(frame_gap),
        "jersey_anchor_distance": jersey_anchor,
        "jersey_window_distance": jersey_window,
        "left_context_observations": len(left_rows),
        "left_team": left_team,
        "left_team_fraction": left_team_fraction,
        "motion_jump_per_frame": motion_jump,
        "motion_prediction_residual": residual,
        "occlusion_score_drop": occlusion_drop,
        "pose_torso_anchor_distance": pose_anchor,
        "pose_torso_window_distance": pose_window,
        "right_context_observations": len(right_rows),
        "right_team": right_team,
        "right_team_fraction": right_team_fraction,
        "team_flip": left_team is not None
        and right_team is not None
        and left_team != right_team,
    }
    for field in FEATURE_FIELDS:
        value = result[field]
        if value is not None and not _finite(value):
            raise MultiCueEvaluationError(f"non-finite feature: {field}")
    return result


def _component_by_feature(bindings: dict, samples: list[dict], expected: dict) -> dict[int, str]:
    sample_lookup = {
        (row["game"], row["raw_tracklet_key"], int(row["frame_idx"])): int(
            row["feature_index"]
        )
        for row in samples
    }
    result = {}
    components = set()
    for game, binding in sorted(bindings.items()):
        if not isinstance(binding, dict) or "component_tracklets" not in binding:
            continue
        path = Path(binding["component_tracklets"]["path"])
        for row in _read_jsonl(path, f"{game} Gold components"):
            component = row.get("identity_component_id")
            if component is None:
                continue
            raw = row.get("source_tracklet_key") or row.get("raw_tracklet_key")
            lookup = (game, str(raw), int(row["frame_idx"]))
            if lookup not in sample_lookup:
                raise MultiCueEvaluationError(
                    f"Gold component observation is absent from cache: {lookup}"
                )
            index = sample_lookup[lookup]
            qualified = f"{game}::{component}"
            if index in result and result[index] != qualified:
                raise MultiCueEvaluationError("one observation belongs to two components")
            result[index] = qualified
            components.add(qualified)
    if len(result) != expected.get("component_observations") or len(components) != expected.get(
        "components"
    ):
        raise MultiCueEvaluationError("Gold component scope mismatch")
    return result


def _full_read(row: dict) -> tuple[int, int] | None:
    number = row.get("number")
    tens = row.get("tens")
    ones = row.get("ones")
    if not all(isinstance(value, int) and not isinstance(value, bool) for value in (number, tens, ones)):
        return None
    if not 1 <= tens <= 9 or not 0 <= ones <= 9 or number != tens * 10 + ones:
        return None
    frame = row.get("frame_idx")
    if not isinstance(frame, int):
        raise MultiCueEvaluationError("full number read has invalid frame")
    return number, frame


def _number_consensus(rows: list[dict], policy: dict) -> dict:
    full = [value for row in rows if (value := _full_read(row)) is not None]
    counts = Counter(number for number, _ in full)
    if not counts:
        return {
            "available": False,
            "consensus_number": None,
            "full_read_count": 0,
            "safe": False,
            "temporal_buckets": 0,
            "top_fraction": None,
        }
    number, count = counts.most_common(1)[0]
    fraction = count / len(full)
    bucket_frames = policy["bucket_frames"]
    buckets = {frame // bucket_frames for value, frame in full if value == number}
    safe = (
        count >= policy["minimum_votes"]
        and fraction >= policy["minimum_fraction"]
        and len(buckets) >= policy["minimum_temporal_buckets"]
    )
    return {
        "available": True,
        "consensus_number": number if safe else None,
        "full_read_count": len(full),
        "safe": safe,
        "temporal_buckets": len(buckets),
        "top_fraction": fraction,
    }


def _number_by_pair(
    vote_rows: dict[str, list[dict]], pair_ids: set[str], policy: dict
) -> tuple[dict[tuple[str, str], dict], dict]:
    grouped = defaultdict(list)
    for game, rows in sorted(vote_rows.items()):
        for row in rows:
            key = row.get("tracklet_key")
            if not isinstance(key, str):
                raise MultiCueEvaluationError("number vote has no tracklet_key")
            prefix = f"{game}::"
            if not key.startswith(prefix) or not (key.endswith("::left") or key.endswith("::right")):
                raise MultiCueEvaluationError("number vote key is outside pair-side scope")
            side = "left" if key.endswith("::left") else "right"
            pair_id = key[: -len(f"::{side}")]
            if pair_id not in pair_ids:
                raise MultiCueEvaluationError(f"number vote references unknown pair: {pair_id}")
            grouped[(pair_id, side)].append(row)
    result = {}
    safe_sides = 0
    for pair_id in sorted(pair_ids):
        for side in ("left", "right"):
            consensus = _number_consensus(grouped.get((pair_id, side), []), policy)
            result[(pair_id, side)] = consensus
            safe_sides += int(consensus["safe"])
    return result, {
        "eligible_for_full_track_scanning": False,
        "evidence_scope": "temporal_review_pair_sides_only",
        "pairs": len(pair_ids),
        "safe_sides": safe_sides,
    }


def _scan_rows(
    samples: list[dict],
    features,
    tracks: dict,
    positions: dict,
    team_by_feature: dict[int, str],
    colour_by_feature: dict,
    pose_colour_by_feature: dict,
    component_by_feature: dict[int, str],
    policy: dict,
) -> list[dict]:
    result = []
    for (game, raw), rows in sorted(tracks.items()):
        for left, right in zip(rows, rows[1:]):
            left_index = int(left["feature_index"])
            right_index = int(right["feature_index"])
            evidence = _endpoint_features(
                features,
                tracks,
                positions,
                team_by_feature,
                colour_by_feature,
                pose_colour_by_feature,
                left_index,
                right_index,
                policy,
            )
            if not evidence["context_eligible"]:
                continue
            left_component = component_by_feature.get(left_index)
            right_component = component_by_feature.get(right_index)
            result.append(
                {
                    "boundary_id": hashlib.sha256(
                        f"{game}|{raw}|{left['frame_idx']}|{right['frame_idx']}".encode()
                    ).hexdigest()[:24],
                    "game": game,
                    "gold_adjacent_same_component": left_component is not None
                    and left_component == right_component,
                    "left_component": left_component,
                    "left_feature_index": left_index,
                    "left_frame": int(left["frame_idx"]),
                    "raw_tracklet_key": raw,
                    "right_component": right_component,
                    "right_feature_index": right_index,
                    "right_frame": int(right["frame_idx"]),
                    **evidence,
                }
            )
    return result


def _temporal_rows(
    bound_pairs: list[dict],
    features,
    tracks: dict,
    positions: dict,
    team_by_feature: dict[int, str],
    colour_by_feature: dict,
    pose_colour_by_feature: dict,
    held: set[str],
    number_by_side: dict[tuple[str, str], dict],
    policy: dict,
) -> list[dict]:
    result = []
    for pair in bound_pairs:
        evidence = _endpoint_features(
            features,
            tracks,
            positions,
            team_by_feature,
            colour_by_feature,
            pose_colour_by_feature,
            pair["left_feature_index"],
            pair["right_feature_index"],
            policy,
        )
        left_number = number_by_side[(pair["pair_id"], "left")]
        right_number = number_by_side[(pair["pair_id"], "right")]
        number_conflict = (
            left_number["safe"]
            and right_number["safe"]
            and left_number["consensus_number"] != right_number["consensus_number"]
        )
        left_sample = tracks[positions[pair["left_feature_index"]][0]][
            positions[pair["left_feature_index"]][1]
        ]
        right_sample = tracks[positions[pair["right_feature_index"]][0]][
            positions[pair["right_feature_index"]][1]
        ]
        result.append(
            {
                **pair,
                "held_diagnostic": pair["pair_id"] in held,
                "left_frame": int(left_sample["frame_idx"]),
                "left_number": left_number,
                "number_conflict": number_conflict,
                "number_used_by_scan_rule": False,
                "right_frame": int(right_sample["frame_idx"]),
                "right_number": right_number,
                **evidence,
            }
        )
    return result


def _grid(config: dict) -> list[dict]:
    grid = config.get("search_grid")
    if not isinstance(grid, dict):
        raise MultiCueEvaluationError("search grid is missing")
    anchors = grid.get("appearance_anchor_min")
    windows = grid.get("appearance_window_min")
    team_options = grid.get("allow_legacy_team_flip")
    secondary = grid.get("secondary_thresholds")
    if not all(isinstance(value, list) and value for value in (anchors, windows, team_options)):
        raise MultiCueEvaluationError("search grid axis is missing")
    if set(team_options) != {False, True} or not isinstance(secondary, dict):
        raise MultiCueEvaluationError("search grid team/secondary values are invalid")
    allowed_secondary = set(SECONDARY_FIELDS)
    if set(secondary) != allowed_secondary:
        raise MultiCueEvaluationError("secondary cue families do not match contract")
    result = []
    for anchor, window, allow_team in itertools.product(anchors, windows, team_options):
        if not _finite(anchor) or float(anchor) <= 0 or not _finite(window) or float(window) <= 0:
            raise MultiCueEvaluationError("appearance threshold is invalid")
        for field, thresholds in sorted(secondary.items()):
            if not isinstance(thresholds, list) or not thresholds:
                raise MultiCueEvaluationError(f"secondary grid is empty: {field}")
            for threshold in thresholds:
                if not _finite(threshold) or float(threshold) <= 0:
                    raise MultiCueEvaluationError(f"secondary threshold is invalid: {field}")
                result.append(
                    {
                        "allow_legacy_team_flip": allow_team,
                        "appearance_anchor_min": float(anchor),
                        "appearance_window_min": float(window),
                        "secondary_field": field,
                        "secondary_min": float(threshold),
                    }
                )
    return result


def _decision(row: dict, params: dict) -> tuple[bool, float]:
    window = row.get("appearance_window_distance")
    if not row.get("context_eligible") or not _finite(window):
        return False, 0.0
    appearance = (
        float(row["appearance_anchor_distance"]) >= params["appearance_anchor_min"]
        and float(window) >= params["appearance_window_min"]
    )
    raw_secondary = row.get(params["secondary_field"])
    secondary_value = float(raw_secondary) if _finite(raw_secondary) else 0.0
    secondary = _finite(raw_secondary) and secondary_value >= params["secondary_min"]
    team = params["allow_legacy_team_flip"] and row.get("team_flip") is True
    predicted = appearance and (secondary or team)
    if not predicted:
        return False, 0.0
    appearance_strength = min(
        float(row["appearance_anchor_distance"]) / params["appearance_anchor_min"],
        float(window) / params["appearance_window_min"],
    )
    secondary_strength = secondary_value / params["secondary_min"] if secondary else 0.0
    if team:
        secondary_strength = max(secondary_strength, 1.0)
    return True, min(appearance_strength, secondary_strength)


def _suppress(candidates: list[dict], separation_frames: int) -> list[dict]:
    kept = []
    for candidate in sorted(
        candidates,
        key=lambda row: (-row["candidate_strength"], row["boundary_id"]),
    ):
        if any(
            candidate["game"] == other["game"]
            and candidate["raw_tracklet_key"] == other["raw_tracklet_key"]
            and abs(candidate["left_frame"] - other["left_frame"])
            <= separation_frames
            for other in kept
        ):
            continue
        kept.append(candidate)
    return sorted(
        kept,
        key=lambda row: (
            row["game"],
            row["raw_tracklet_key"],
            row["left_frame"],
            row["right_frame"],
        ),
    )


def _apply_rule(scan_rows: list[dict], params: dict, separation_frames: int) -> list[dict]:
    raw = []
    for row in scan_rows:
        predicted, strength = _decision(row, params)
        if predicted:
            raw.append({**row, "candidate_strength": strength})
    return _suppress(raw, separation_frames)


def _structured_grid(config: dict) -> list[dict]:
    grid = config["search_grid"]
    anchors = grid["appearance_anchor_min"]
    pose = grid["secondary_thresholds"]["pose_torso_window_distance"]
    jersey = grid["secondary_thresholds"]["jersey_window_distance"]
    rows = []
    for pose_min, jersey_min in itertools.product(pose, jersey):
        rows.append(
            {
                "independent_semantic_families": 1,
                "jersey_window_min": float(jersey_min),
                "pose_torso_window_min": float(pose_min),
                "rule_kind": "dual_colour_localization_consensus",
            }
        )
    for anchor_min, pose_min, jersey_min in itertools.product(anchors, pose, jersey):
        rows.append(
            {
                "appearance_anchor_min": float(anchor_min),
                "independent_semantic_families": 2,
                "jersey_window_min": float(jersey_min),
                "pose_torso_window_min": float(pose_min),
                "rule_kind": "osnet_anchor_and_dual_colour_consensus",
            }
        )
    return rows


def _structured_decision(row: dict, params: dict) -> tuple[bool, float]:
    pose = row.get("pose_torso_window_distance")
    jersey = row.get("jersey_window_distance")
    if not _finite(pose) or not _finite(jersey):
        return False, 0.0
    values = [float(pose), float(jersey)]
    thresholds = [params["pose_torso_window_min"], params["jersey_window_min"]]
    if params["rule_kind"] == "osnet_anchor_and_dual_colour_consensus":
        anchor = row.get("appearance_anchor_distance")
        if not _finite(anchor):
            return False, 0.0
        values.append(float(anchor))
        thresholds.append(params["appearance_anchor_min"])
    elif params["rule_kind"] != "dual_colour_localization_consensus":
        raise MultiCueEvaluationError("unknown structured rule kind")
    predicted = all(value >= threshold for value, threshold in zip(values, thresholds))
    return predicted, min(
        (value / threshold for value, threshold in zip(values, thresholds)),
        default=0.0,
    ) if predicted else 0.0


def _apply_structured_rule(
    scan_rows: list[dict], params: dict, separation_frames: int
) -> list[dict]:
    raw = []
    for row in scan_rows:
        predicted, strength = _structured_decision(row, params)
        if predicted:
            raw.append({**row, "candidate_strength": strength})
    return _suppress(raw, separation_frames)


def _inside_pair(candidate: dict, pair: dict) -> bool:
    return (
        candidate["game"] == pair["game"]
        and candidate["raw_tracklet_key"] == pair["raw_tracklet_key"]
        and candidate["left_frame"] >= pair["left_frame"]
        and candidate["right_frame"] <= pair["right_frame"]
    )


def _metrics(
    candidates: list[dict], temporal_rows: list[dict], games: set[str]
) -> dict:
    selected_candidates = [row for row in candidates if row["game"] in games]
    pairs = [
        row
        for row in temporal_rows
        if row["game"] in games and not row["held_diagnostic"]
    ]
    pair_hits = {
        row["pair_id"]: [candidate for candidate in selected_candidates if _inside_pair(candidate, row)]
        for row in pairs
    }
    counts = Counter()
    unique = defaultdict(list)
    for pair in pairs:
        hit = bool(pair_hits[pair["pair_id"]])
        counts["pairs"] += 1
        counts["same_pairs" if pair["label"] == "same_identity" else "different_pairs"] += 1
        if pair["label"] == "same_identity":
            counts["pair_wrong_cut"] += int(hit)
            counts["correct_same"] += int(not hit)
        else:
            counts["true_cut"] += int(hit)
            counts["missed_cut"] += int(not hit)
        key = (
            pair["game"],
            pair["raw_tracklet_key"],
            pair["left_frame"],
            pair["right_frame"],
            pair["label"],
        )
        unique[key].append(hit)
    if any(len(set(values)) != 1 for values in unique.values()):
        raise MultiCueEvaluationError("duplicate temporal boundary predictions disagree")
    unique_true = sum(
        values[0] for key, values in unique.items() if key[-1] == "different_identity"
    )
    unique_diff = sum(key[-1] == "different_identity" for key in unique)
    internal = sum(row["gold_adjacent_same_component"] for row in selected_candidates)
    unknown = len(selected_candidates) - internal
    return {
        "candidate_boundaries": len(selected_candidates),
        "clean_pairs": counts["pairs"],
        "correct_same": counts["correct_same"],
        "different_pairs": counts["different_pairs"],
        "gold_internal_wrong_cut": internal,
        "missed_cut": counts["missed_cut"],
        "pair_wrong_cut": counts["pair_wrong_cut"],
        "same_pairs": counts["same_pairs"],
        "scored_wrong_cut": internal + counts["pair_wrong_cut"],
        "true_cut": counts["true_cut"],
        "unique_different_boundaries": unique_diff,
        "unique_true_cut": unique_true,
        "unknown_or_outside_gold_candidates": unknown,
    }


def _sum_metrics(per_game: dict[str, dict], games: set[str]) -> dict:
    fields = next(iter(per_game.values())).keys()
    return {field: sum(per_game[game][field] for game in games) for field in fields}


def _selection_key(row: dict) -> tuple:
    metrics = row["train_metrics"]
    params = row["params"]
    return (
        metrics["unique_true_cut"],
        metrics["true_cut"],
        -metrics["candidate_boundaries"],
        params["appearance_anchor_min"],
        params["appearance_window_min"],
        params["secondary_min"],
        not params["allow_legacy_team_flip"],
        params["secondary_field"],
    )


def _choose_rule(curves: list[dict], train_games: set[str]) -> dict:
    candidates = []
    for row in curves:
        train = _sum_metrics(row["per_game"], train_games)
        if train["scored_wrong_cut"] == 0:
            candidates.append({**row, "train_metrics": train})
    if not candidates:
        raise MultiCueEvaluationError("no zero-wrong-cut training rule")
    return max(candidates, key=_selection_key)


def _structured_selection_key(row: dict) -> tuple:
    metrics = row["train_metrics"]
    params = row["params"]
    return (
        metrics["unique_true_cut"],
        metrics["true_cut"],
        -metrics["candidate_boundaries"],
        sum(
            float(value)
            for key, value in params.items()
            if key.endswith("_min")
        ),
        json.dumps(params, sort_keys=True),
    )


def _structured_summary(curves: list[dict], games: list[str]) -> dict:
    result = {}
    for rule_kind in sorted({row["params"]["rule_kind"] for row in curves}):
        rule_curves = [row for row in curves if row["params"]["rule_kind"] == rule_kind]
        folds = []
        aggregate = None
        for held_game in games:
            train_games = set(games) - {held_game}
            candidates = []
            for row in rule_curves:
                train = _sum_metrics(row["per_game"], train_games)
                if train["scored_wrong_cut"] == 0:
                    candidates.append({**row, "train_metrics": train})
            if not candidates:
                raise MultiCueEvaluationError(
                    f"no zero-wrong-cut structured rule: {rule_kind} {held_game}"
                )
            chosen = max(candidates, key=_structured_selection_key)
            held_metrics = chosen["per_game"][held_game]
            folds.append(
                {
                    "held_game": held_game,
                    "held_metrics": held_metrics,
                    "selected_params": chosen["params"],
                    "train_metrics": chosen["train_metrics"],
                }
            )
            if aggregate is None:
                aggregate = {key: 0 for key in held_metrics}
            for key, value in held_metrics.items():
                aggregate[key] += value
        oracle_candidates = []
        for row in rule_curves:
            metrics = _sum_metrics(row["per_game"], set(games))
            if metrics["scored_wrong_cut"] == 0:
                oracle_candidates.append({**row, "train_metrics": metrics})
        oracle = (
            max(oracle_candidates, key=_structured_selection_key)
            if oracle_candidates
            else None
        )
        independent = rule_curves[0]["params"]["independent_semantic_families"] >= 2
        result[rule_kind] = {
            "automatic_split_allowed": independent
            and aggregate["scored_wrong_cut"] == 0
            and aggregate["true_cut"] > 0,
            "evidence_independence_gate_passed": independent,
            "folds": folds,
            "leave_one_game_out_metrics": aggregate,
            "zero_wrong_cut_development_oracle": (
                None
                if oracle is None
                else {
                    "metrics": oracle["train_metrics"],
                    "params": oracle["params"],
                }
            ),
        }
    return result


def _pair_prediction_rows(
    candidates: list[dict], temporal_rows: list[dict], held_game: str, params: dict
) -> list[dict]:
    result = []
    for pair in temporal_rows:
        if pair["game"] != held_game:
            continue
        matching = [row["boundary_id"] for row in candidates if _inside_pair(row, pair)]
        result.append(
            {
                "event_kind": "temporal_pair_prediction",
                "game": held_game,
                "held_diagnostic": pair["held_diagnostic"],
                "label": pair["label"],
                "matching_candidate_boundary_ids": matching,
                "pair_id": pair["pair_id"],
                "predicted_relation": "different_identity" if matching else "same_identity",
                "selected_params": params,
            }
        )
    return result


def evaluate(
    config_path: Path, repo_root: Path, cache_dir: Path, source_frames: Path
) -> dict:
    config = _read_json(config_path, "multi-cue config")
    policy = _validate_policy(config)
    gta_path, gta_sha = _verify_file(
        repo_root, config.get("gta_splitter_config"), "GTA splitter config"
    )
    gta_config, expected_samples, source_bindings = _load_samples(gta_path, repo_root)
    samples, features, cache_bindings = _load_cache(
        cache_dir,
        expected_samples,
        gta_config["official"]["expected_feature_dimension"],
        gta_sha,
    )
    expected = config.get("expected", {})
    if len(samples) != expected.get("observations"):
        raise MultiCueEvaluationError("feature-cache observation count mismatch")
    tracks, positions = _track_index(samples)
    if len(tracks) != expected.get("raw_tracks"):
        raise MultiCueEvaluationError("feature-cache raw-track count mismatch")
    clean, held, temporal_bindings = _load_temporal(
        repo_root, gta_config.get("gold_config")
    )
    all_temporal = _read_jsonl(
        Path(temporal_bindings["ledger"]["path"]), "temporal pair ledger"
    )
    bound_pairs = _bind_pairs(all_temporal, samples)
    if (
        len(clean) != expected.get("clean_pairs")
        or len(held) != expected.get("held_pairs")
        or len(bound_pairs) != len(clean) + len(held)
    ):
        raise MultiCueEvaluationError("temporal pair scope mismatch")
    team_rows, team_bindings = _resolve_auxiliary(
        repo_root, config.get("team_tracks"), "legacy team tracks"
    )
    vote_rows, vote_bindings = _resolve_auxiliary(
        repo_root, config.get("number_votes"), "number votes"
    )
    team_by_feature, team_summary = _team_by_feature(samples, team_rows)
    pose_keypoints, pose_summary, pose_bindings = _pose_keypoints_by_feature(
        repo_root, config.get("pose_features"), samples
    )
    (
        colour_by_feature,
        pose_colour_by_feature,
        colour_summary,
        pose_colour_summary,
    ) = _colour_by_feature(samples, source_frames, pose_keypoints)
    component_by_feature = _component_by_feature(source_bindings, samples, expected)
    pair_ids = {row["pair_id"] for row in bound_pairs}
    number_by_side, number_summary = _number_by_pair(
        vote_rows, pair_ids, policy["number_full_consensus"]
    )
    scan_rows = _scan_rows(
        samples,
        features,
        tracks,
        positions,
        team_by_feature,
        colour_by_feature,
        pose_colour_by_feature,
        component_by_feature,
        policy,
    )
    temporal_rows = _temporal_rows(
        bound_pairs,
        features,
        tracks,
        positions,
        team_by_feature,
        colour_by_feature,
        pose_colour_by_feature,
        held,
        number_by_side,
        policy,
    )
    games = sorted({row["game"] for row in samples})
    curves = []
    applied_cache = {}
    for params in _grid(config):
        key = json.dumps(params, sort_keys=True)
        candidates = _apply_rule(scan_rows, params, policy["suppression_frames"])
        applied_cache[key] = candidates
        curves.append(
            {
                "params": params,
                "per_game": {
                    game: _metrics(candidates, temporal_rows, {game}) for game in games
                },
            }
        )
    structured_curves = []
    for params in _structured_grid(config):
        candidates = _apply_structured_rule(
            scan_rows, params, policy["suppression_frames"]
        )
        structured_curves.append(
            {
                "params": params,
                "per_game": {
                    game: _metrics(candidates, temporal_rows, {game}) for game in games
                },
            }
        )
    structured_candidates = _structured_summary(structured_curves, games)
    folds = []
    predictions = []
    selected_candidates = []
    for held_game in games:
        train_games = set(games) - {held_game}
        chosen = _choose_rule(curves, train_games)
        params = chosen["params"]
        candidates = applied_cache[json.dumps(params, sort_keys=True)]
        held_candidates = [row for row in candidates if row["game"] == held_game]
        held_metrics = chosen["per_game"][held_game]
        folds.append(
            {
                "held_game": held_game,
                "held_metrics": held_metrics,
                "selected_params": params,
                "train_metrics": chosen["train_metrics"],
            }
        )
        for row in held_candidates:
            selected_candidates.append(
                {
                    **row,
                    "event_kind": "scan_candidate",
                    "selected_params": params,
                }
            )
        predictions.extend(
            _pair_prediction_rows(candidates, temporal_rows, held_game, params)
        )
    aggregate = {
        field: sum(fold["held_metrics"][field] for fold in folds)
        for field in folds[0]["held_metrics"]
    }
    safe_oracle = []
    all_games = set(games)
    for row in curves:
        metrics = _sum_metrics(row["per_game"], all_games)
        if metrics["scored_wrong_cut"] == 0:
            safe_oracle.append({**row, "train_metrics": metrics})
    oracle = max(safe_oracle, key=_selection_key) if safe_oracle else None
    report = {
        "advisory_only": True,
        "automatic_split_allowed": aggregate["scored_wrong_cut"] == 0
        and aggregate["true_cut"] > 0,
        "competition": config.get("competition"),
        "cue_contract": {
            "decision": "appearance AND (one secondary family OR stable legacy-team flip)",
            "legacy_team_alone_can_cut": False,
            "number_reads_used_by_scan_rule": False,
            "pose_region_colour_available": True,
            "geometric_torso_colour_available": True,
        },
        "evaluation_scope": "seven_game_development_purity_gold",
        "feature_coverage": {
            "number": number_summary,
            "scan_boundaries": len(scan_rows),
            "team": team_summary,
            "torso_colour": colour_summary,
            "pose": pose_summary,
            "pose_torso_colour": pose_colour_summary,
        },
        "held_semantics": "questionable_diagnostics_excluded_from_fit_and_main_scores",
        "inputs": {
            **source_bindings,
            **temporal_bindings,
            "config": {"path": str(config_path), "sha256": sha256_file(config_path)},
            "evaluator_source": {
                "path": str(Path(__file__).resolve()),
                "sha256": sha256_file(Path(__file__).resolve()),
            },
            "feature_cache": cache_bindings,
            "gta_splitter_config": {"path": str(gta_path), "sha256": gta_sha},
            "legacy_team_tracks": team_bindings,
            "number_votes": vote_bindings,
            "pose_features": pose_bindings,
            "source_frames": {
                "path": str(source_frames),
                "validation": "each consumed JPEG matches frozen frame_sha256",
            },
        },
        "leave_one_game_out": {"folds": folds, "metrics": aggregate},
        "production_promotion_allowed": False,
        "schema_version": 1,
        "search_grid_frozen_before_scores": True,
        "scope": {
            "clean_pairs": len(clean),
            "component_observations": len(component_by_feature),
            "games": len(games),
            "observations": len(samples),
            "questionable_held_pairs": len(held),
            "raw_tracks": len(tracks),
        },
        "test10_opened": False,
        "training_allowed": False,
        "unseen_claim": False,
        "structured_candidate_comparison": structured_candidates,
        "zero_wrong_cut_development_oracle": (
            None
            if oracle is None
            else {
                "metrics": oracle["train_metrics"],
                "params": oracle["params"],
            }
        ),
    }
    return {
        "curves": curves,
        "predictions": sorted(
            predictions + selected_candidates,
            key=lambda row: (
                row["event_kind"],
                row["game"],
                row.get("pair_id", row.get("boundary_id", "")),
            ),
        ),
        "report": report,
        "scan_features": scan_rows,
        "structured_curves": structured_curves,
        "temporal_features": temporal_rows,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--repo-root", type=Path, default=Path.cwd())
    parser.add_argument("--feature-cache", type=Path, required=True)
    parser.add_argument("--source-frames", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        output = args.output.resolve()
        _reject_test10(output, "multi-cue evaluation output")
        if output.exists():
            raise MultiCueEvaluationError(f"output already exists: {output}")
        built = evaluate(
            args.config.resolve(),
            args.repo_root.resolve(),
            args.feature_cache.resolve(),
            args.source_frames.resolve(),
        )
        temp = output.with_name(f".{output.name}.tmp")
        if temp.exists():
            shutil.rmtree(temp)
        temp.mkdir(parents=True)
        paths = {
            "evaluation_report.json": built["report"],
            "parameter_curves.json": built["curves"],
            "structured_template_curves.json": built["structured_curves"],
        }
        for name, value in paths.items():
            _write_json(temp / name, value)
        jsonl = {
            "pair_predictions.jsonl": built["predictions"],
            "scan_boundary_features.jsonl": built["scan_features"],
            "temporal_pair_features.jsonl": built["temporal_features"],
        }
        for name, value in jsonl.items():
            _write_jsonl(temp / name, value)
        output_files = [temp / name for name in sorted(paths | jsonl)]
        manifest = {
            "advisory_only": True,
            "inputs": built["report"]["inputs"],
            "outputs": {path.name: sha256_file(path) for path in output_files},
            "production_promotion_allowed": False,
            "schema_version": 1,
            "test10_opened": False,
            "training_allowed": False,
            "unseen_claim": False,
        }
        _write_json(temp / "manifest.json", manifest)
        temp.rename(output)
        metrics = built["report"]["leave_one_game_out"]["metrics"]
        structured = built["report"]["structured_candidate_comparison"]
        independent = structured["osnet_anchor_and_dual_colour_consensus"][
            "leave_one_game_out_metrics"
        ]
        colour_consensus = structured["dual_colour_localization_consensus"][
            "leave_one_game_out_metrics"
        ]
        print(
            "multi-cue change point: "
            f"loo_wrong_cut={metrics['scored_wrong_cut']} "
            f"loo_true_cut={metrics['true_cut']} "
            f"independent_wrong_cut={independent['scored_wrong_cut']} "
            f"independent_true_cut={independent['true_cut']} "
            f"colour_consensus_wrong_cut={colour_consensus['scored_wrong_cut']} "
            f"colour_consensus_true_cut={colour_consensus['true_cut']} "
            "test10_opened=false",
            flush=True,
        )
        return 0
    except (
        GTASplitterCacheError,
        MultiCueEvaluationError,
        ReadinessError,
        OSError,
        ValueError,
    ) as exc:
        print(f"ERROR: {exc}", flush=True)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
