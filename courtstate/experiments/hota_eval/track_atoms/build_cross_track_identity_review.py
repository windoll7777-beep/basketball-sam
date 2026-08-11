"""Build a blind review queue for real cross-raw identity continuations.

The existing CBA component Gold proves purity inside one raw tracker ID, but it
contains no positive identity relation across raw IDs.  This builder closes
that specific evidence gap without using model predictions as labels:

* every structurally eligible pair is included (there is no score threshold or
  top-k candidate truncation);
* same-frame pairs are emitted separately as logically derived hard negatives;
* model scores are used only to order the human queue and stay private;
* raw IDs, component IDs, teams, scores, frame numbers, and source paths never
  enter the public review page;
* all source files and every displayed source frame are checksum-bound.

The resulting decisions are still not Gold.  They require two independent
blind reviews and conservative adjudication before connector evaluation.
"""

from __future__ import annotations

import argparse
import collections
import hashlib
import itertools
import json
import math
import sys
from pathlib import Path

from build_simple_atom_review import write_evidence_crop
from detect_track_atom_boundaries import sha256_file
from fit_deterministic_identity_lr import (
    pair_distances,
    pool_side,
    trim_outlier_frames,
)

TEMPLATE_PATH = Path(__file__).with_name("cross_track_identity_review_template.html")
TEAM_VALUES = {"A", "B"}
LABELS = ["same_identity", "different_identity", "uncertain"]


class ReviewBuildError(RuntimeError):
    """A frozen input is invalid, incomplete, or has drifted."""


def _read_json(path: Path, description: str) -> dict:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ReviewBuildError(f"{description} is unreadable: {exc}") from exc
    if not isinstance(value, dict):
        raise ReviewBuildError(f"{description} root must be a JSON object")
    return value


def _read_jsonl(path: Path, description: str) -> list[dict]:
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except OSError as exc:
        raise ReviewBuildError(f"{description} is unreadable: {exc}") from exc
    rows = []
    for line_number, line in enumerate(lines, 1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ReviewBuildError(
                f"{description} line {line_number} is invalid JSON"
            ) from exc
        if not isinstance(row, dict):
            raise ReviewBuildError(
                f"{description} line {line_number} must be a JSON object"
            )
        rows.append(row)
    return rows


def _write_json(path: Path, value: object) -> None:
    path.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    path.write_text(
        "".join(
            json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in rows
        ),
        encoding="utf-8",
    )


def _reject_test10(value: object, description: str) -> None:
    if "test10" in str(value).lower():
        raise ReviewBuildError(f"sealed test10 is forbidden in {description}: {value}")


def _resolve(repo_root: Path, recorded: object, description: str) -> Path:
    if not isinstance(recorded, str) or not recorded:
        raise ReviewBuildError(f"{description} path is missing")
    _reject_test10(recorded, description)
    path = Path(recorded)
    if not path.is_absolute():
        path = repo_root / path
    return path.resolve()


def _verify_binding(
    repo_root: Path, binding: object, description: str
) -> tuple[Path, str]:
    if not isinstance(binding, dict):
        raise ReviewBuildError(f"{description} binding is missing")
    path = _resolve(repo_root, binding.get("path"), description)
    expected = binding.get("sha256")
    if not isinstance(expected, str) or len(expected) != 64:
        raise ReviewBuildError(f"{description} binding has no valid sha256")
    if not path.is_file():
        raise ReviewBuildError(f"{description} is missing: {path}")
    actual = sha256_file(path)
    if actual != expected:
        raise ReviewBuildError(f"{description} checksum mismatch: {path}")
    return path, actual


def _index_unique(rows: list[dict], key: str, description: str) -> dict[str, dict]:
    indexed = {}
    for row in rows:
        value = row.get(key)
        if not isinstance(value, str) or not value:
            raise ReviewBuildError(f"{description} row has invalid {key}")
        if value in indexed:
            raise ReviewBuildError(f"duplicate {description} {key}: {value}")
        indexed[value] = row
    return indexed


def _raw_track_key(row: dict) -> str:
    for key in ("source_tracklet_key", "raw_tracklet_key", "tracklet_key"):
        value = row.get(key)
        if value is not None:
            return str(value)
    raise ReviewBuildError("assigned component row has no raw-track key")


def _component_groups(rows: list[dict], game: str) -> dict[str, list[dict]]:
    groups: dict[str, list[dict]] = collections.defaultdict(list)
    seen = set()
    for row in rows:
        component_id = row.get("identity_component_id")
        if component_id is None:
            continue
        component_id = str(component_id)
        identity = (component_id, int(row["frame_idx"]))
        if identity in seen:
            raise ReviewBuildError(f"{game} duplicate component observation: {identity}")
        seen.add(identity)
        groups[component_id].append(row)
    for component_id, component_rows in groups.items():
        component_rows.sort(key=lambda row: int(row["frame_idx"]))
        raw_keys = {_raw_track_key(row) for row in component_rows}
        if len(raw_keys) != 1:
            raise ReviewBuildError(
                f"{game} component spans raw tracks and is unsafe: {component_id}"
            )
    if not groups:
        raise ReviewBuildError(f"{game} has no assigned Gold components")
    return dict(groups)


def _verify_package_outputs(package: Path, description: str) -> tuple[dict, dict[str, Path]]:
    manifest_path = package / "manifest.json"
    manifest = _read_json(manifest_path, f"{description} manifest")
    outputs = manifest.get("outputs")
    if not isinstance(outputs, dict):
        raise ReviewBuildError(f"{description} manifest has no outputs")
    verified = {}
    for name, expected in outputs.items():
        if not isinstance(name, str) or not isinstance(expected, str) or len(expected) != 64:
            raise ReviewBuildError(f"{description} has invalid output binding")
        path = package / name
        if not path.is_file() or sha256_file(path) != expected:
            raise ReviewBuildError(f"{description} output checksum mismatch: {name}")
        verified[name] = path
    return manifest, verified


def _team_index(rows: list[dict], game: str) -> dict[tuple[int, int, int], str]:
    index = {}
    for row in rows:
        team = row.get("team")
        if team not in TEAM_VALUES:
            raise ReviewBuildError(f"{game} team evidence has invalid label: {team!r}")
        key = (int(row["shot_id"]), int(row["tracklet_id"]), int(row["frame_idx"]))
        previous = index.get(key)
        if previous is not None and previous != team:
            raise ReviewBuildError(f"{game} conflicting team evidence for {key}")
        index[key] = team
    if not index:
        raise ReviewBuildError(f"{game} team evidence is empty")
    return index


def _component_team(
    component_rows: list[dict],
    team_index: dict[tuple[int, int, int], str] | None,
    package_teams: set[str],
    minimum_posterior: float,
) -> tuple[str | None, float | None, str]:
    counts: collections.Counter[str] = collections.Counter()
    if team_index is not None:
        for row in component_rows:
            key = (
                int(row["shot_id"]),
                int(row["tracklet_id"]),
                int(row["frame_idx"]),
            )
            team = team_index.get(key)
            if team is not None:
                counts[team] += 1
    if counts:
        team, count = counts.most_common(1)[0]
        posterior = count / sum(counts.values())
        if posterior >= minimum_posterior:
            return team, posterior, "observation_team_posterior"
        return None, posterior, "observation_team_reject"
    if len(package_teams) == 1:
        return next(iter(package_teams)), 1.0, "simultaneous_package_consensus"
    return None, None, "team_unknown"


def _sample_component_map(
    sequences: dict[str, dict], private_pairs: list[dict], game: str
) -> tuple[dict[str, str], dict[str, set[str]]]:
    sample_to_component = {}
    package_teams: dict[str, set[str]] = collections.defaultdict(set)
    for pair in private_pairs:
        for side in ("left", "right"):
            component_id = pair.get(f"{side}_component_id")
            sequence_id = pair.get(f"{side}_sequence_id")
            if not isinstance(component_id, str) or sequence_id not in sequences:
                raise ReviewBuildError(f"{game} private pair has an invalid {side} side")
            sample_ids = sequences[sequence_id].get("sample_ids")
            if not isinstance(sample_ids, list):
                raise ReviewBuildError(f"{game} sequence has no sample_ids: {sequence_id}")
            for sample_id in sample_ids:
                if not isinstance(sample_id, str):
                    raise ReviewBuildError(f"{game} sequence sample ID is invalid")
                previous = sample_to_component.get(sample_id)
                if previous is not None and previous != component_id:
                    raise ReviewBuildError(
                        f"{game} sample maps to multiple components: {sample_id}"
                    )
                sample_to_component[sample_id] = component_id
            observed_team = pair.get("observed_team")
            if observed_team is not None:
                if observed_team not in TEAM_VALUES:
                    raise ReviewBuildError(
                        f"{game} private pair has invalid observed team: {observed_team}"
                    )
                package_teams[component_id].add(observed_team)
    return sample_to_component, dict(package_teams)


def _representations(
    features: dict[str, dict],
    sample_to_component: dict[str, str],
    minimum_samples: int,
) -> tuple[dict[str, dict], dict[str, list[str]]]:
    by_component: dict[str, list[dict]] = collections.defaultdict(list)
    sample_ids: dict[str, list[str]] = collections.defaultdict(list)
    for sample_id, component_id in sorted(sample_to_component.items()):
        feature = features.get(sample_id)
        if feature is None:
            continue
        by_component[component_id].append(feature)
        sample_ids[component_id].append(sample_id)
    representations = {}
    kept_sample_ids = {}
    for component_id, rows in sorted(by_component.items()):
        if len(rows) < minimum_samples:
            continue
        kept, dropped = trim_outlier_frames(
            rows,
            max_drop=2,
            z=2.5,
            min_keep=minimum_samples,
        )
        dropped_indices = set(dropped)
        representations[component_id] = pool_side(kept)
        kept_sample_ids[component_id] = [
            sample_id
            for index, sample_id in enumerate(sample_ids[component_id])
            if index not in dropped_indices
        ]
    return representations, kept_sample_ids


def _finite_or(value: object, fallback: float) -> float:
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        value = float(value)
        if math.isfinite(value):
            return value
    return fallback


def _visual_score(left: dict, right: dict, model_payload: dict) -> tuple[float, dict]:
    feature_names = model_payload.get("config", {}).get("features")
    model = model_payload.get("model")
    if not isinstance(feature_names, list) or not isinstance(model, dict):
        raise ReviewBuildError("selection model has no config/features or model")
    if not feature_names or "d_appr" in feature_names:
        raise ReviewBuildError("selection model must use deterministic non-appearance distances")
    coefficients = model.get("coef")
    means = model.get("mu")
    scales = model.get("sd")
    intercept = model.get("intercept")
    if not all(isinstance(values, list) for values in (coefficients, means, scales)):
        raise ReviewBuildError("selection model coefficient arrays are invalid")
    if not len(feature_names) == len(coefficients) == len(means) == len(scales):
        raise ReviewBuildError("selection model dimensions disagree")
    distances = pair_distances(left, right, 0.0)
    score = float(intercept)
    used = {}
    for name, coefficient, mean, scale in zip(
        feature_names, coefficients, means, scales
    ):
        if name not in distances:
            raise ReviewBuildError(f"selection model feature is unavailable: {name}")
        mean = float(mean)
        scale = float(scale)
        if not math.isfinite(scale) or scale <= 0:
            raise ReviewBuildError(f"selection model scale is invalid: {name}")
        value = _finite_or(distances[name], mean)
        used[name] = value
        score += float(coefficient) * (value - mean) / scale
    return score, used


def _component_meta(
    component_id: str,
    rows: list[dict],
    team: tuple[str | None, float | None, str],
) -> dict:
    frames = [int(row["frame_idx"]) for row in rows]
    return {
        "component_id": component_id,
        "raw_track_key": _raw_track_key(rows[0]),
        "frames": set(frames),
        "start_frame": min(frames),
        "end_frame": max(frames),
        "first_row": rows[frames.index(min(frames))],
        "rows_by_frame": {int(row["frame_idx"]): row for row in rows},
        "last_row": rows[frames.index(max(frames))],
        "team": team[0],
        "team_posterior": team[1],
        "team_source": team[2],
    }


def _endpoint_geometry(left: dict, right: dict) -> dict:
    if left["end_frame"] < right["start_frame"]:
        earlier, later = left, right
    elif right["end_frame"] < left["start_frame"]:
        earlier, later = right, left
    else:
        raise ReviewBuildError("endpoint geometry requires disjoint component spans")
    end = earlier["last_row"]
    start = later["first_row"]
    end_x = (float(end["x1"]) + float(end["x2"])) / 2
    end_y = (float(end["y1"]) + float(end["y2"])) / 2
    start_x = (float(start["x1"]) + float(start["x2"])) / 2
    start_y = (float(start["y1"]) + float(start["y2"])) / 2
    average_height = max(
        1.0,
        (
            float(end["y2"])
            - float(end["y1"])
            + float(start["y2"])
            - float(start["y1"])
        )
        / 2,
    )
    return {
        "earlier_component_id": earlier["component_id"],
        "later_component_id": later["component_id"],
        "temporal_gap_frames": later["start_frame"] - earlier["end_frame"] - 1,
        "endpoint_distance_body_heights": math.hypot(
            end_x - start_x, end_y - start_y
        )
        / average_height,
        "same_shot_transition": int(end["shot_id"]) == int(start["shot_id"]),
    }


def _box_iou(left: dict, right: dict) -> float:
    intersection_width = max(
        0.0,
        min(float(left["x2"]), float(right["x2"]))
        - max(float(left["x1"]), float(right["x1"])),
    )
    intersection_height = max(
        0.0,
        min(float(left["y2"]), float(right["y2"]))
        - max(float(left["y1"]), float(right["y1"])),
    )
    intersection = intersection_width * intersection_height
    left_area = max(0.0, float(left["x2"]) - float(left["x1"])) * max(
        0.0, float(left["y2"]) - float(left["y1"])
    )
    right_area = max(0.0, float(right["x2"]) - float(right["x1"])) * max(
        0.0, float(right["y2"]) - float(right["y1"])
    )
    return intersection / max(1.0, left_area + right_area - intersection)


def _normalized_center_distance(left: dict, right: dict) -> float:
    left_x = (float(left["x1"]) + float(left["x2"])) / 2
    left_y = (float(left["y1"]) + float(left["y2"])) / 2
    right_x = (float(right["x1"]) + float(right["x2"])) / 2
    right_y = (float(right["y1"]) + float(right["y2"])) / 2
    average_height = max(
        1.0,
        (
            float(left["y2"])
            - float(left["y1"])
            + float(right["y2"])
            - float(right["y1"])
        )
        / 2,
    )
    return math.hypot(left_x - right_x, left_y - right_y) / average_height


def _hard_negatives(
    metas: dict[str, dict],
    game: str,
    *,
    maximum_iou: float = 0.10,
    minimum_center_distance: float = 0.50,
) -> list[dict]:
    frame_members: dict[int, set[str]] = collections.defaultdict(set)
    for component_id, meta in metas.items():
        for frame_idx in meta["frames"]:
            frame_members[frame_idx].add(component_id)
    pair_evidence: dict[tuple[str, str], list[dict]] = collections.defaultdict(list)
    for frame_idx, members in sorted(frame_members.items()):
        for left, right in itertools.combinations(sorted(members), 2):
            if metas[left]["raw_track_key"] == metas[right]["raw_track_key"]:
                continue
            left_row = metas[left]["rows_by_frame"][frame_idx]
            right_row = metas[right]["rows_by_frame"][frame_idx]
            iou = _box_iou(left_row, right_row)
            center_distance = _normalized_center_distance(left_row, right_row)
            if iou > maximum_iou or center_distance < minimum_center_distance:
                continue
            pair_evidence[(left, right)].append(
                {
                    "center_distance_body_heights": center_distance,
                    "frame_idx": frame_idx,
                    "iou": iou,
                }
            )
    return [
        {
            "game": game,
            "label": "different_identity",
            "left_component_id": left,
            "left_raw_track_key": metas[left]["raw_track_key"],
            "logical_rule": (
                "same_frame_spatially_separate_distinct_gold_components"
            ),
            "maximum_iou_threshold": maximum_iou,
            "minimum_center_distance_body_heights": minimum_center_distance,
            "right_component_id": right,
            "right_raw_track_key": metas[right]["raw_track_key"],
            "simultaneous_frame_count": len(evidence),
            "simultaneous_frames": [row["frame_idx"] for row in evidence],
            "strongest_separation_center_distance_body_heights": max(
                row["center_distance_body_heights"] for row in evidence
            ),
            "strongest_separation_iou": min(row["iou"] for row in evidence),
        }
        for (left, right), evidence in sorted(pair_evidence.items())
    ]


def _candidate_pairs(
    *,
    game: str,
    metas: dict[str, dict],
    representations: dict[str, dict],
    model_payload: dict,
) -> tuple[list[dict], collections.Counter[str]]:
    rows = []
    excluded: collections.Counter[str] = collections.Counter()
    for left_id, right_id in itertools.combinations(sorted(metas), 2):
        left = metas[left_id]
        right = metas[right_id]
        if left["raw_track_key"] == right["raw_track_key"]:
            excluded["same_raw_track"] += 1
            continue
        if left_id not in representations or right_id not in representations:
            excluded["insufficient_feature_evidence"] += 1
            continue
        if left["frames"] & right["frames"]:
            excluded["derived_same_frame_hard_negative"] += 1
            continue
        if not (
            left["end_frame"] < right["start_frame"]
            or right["end_frame"] < left["start_frame"]
        ):
            excluded["overlapping_component_span_without_shared_gold_frame"] += 1
            continue
        geometry = _endpoint_geometry(left, right)
        visual_score, distances = _visual_score(
            representations[left_id], representations[right_id], model_payload
        )
        known_team_relation = "unknown"
        if left["team"] is not None and right["team"] is not None:
            known_team_relation = (
                "same" if left["team"] == right["team"] else "opposite"
            )
        rows.append(
            {
                "candidate_universe_rule": (
                    "cross_raw_disjoint_span_with_feature_evidence_team_is_soft_only"
                ),
                "game": game,
                "left_component_id": left_id,
                "left_raw_track_key": left["raw_track_key"],
                "left_team": left["team"],
                "left_team_posterior": left["team_posterior"],
                "left_team_source": left["team_source"],
                "right_component_id": right_id,
                "right_raw_track_key": right["raw_track_key"],
                "right_team": right["team"],
                "right_team_posterior": right["team_posterior"],
                "right_team_source": right["team_source"],
                "team_relation": known_team_relation,
                "visual_distances": distances,
                "visual_different_score": visual_score,
                **geometry,
            }
        )

    by_component: dict[str, list[dict]] = collections.defaultdict(list)
    for row in rows:
        by_component[row["left_component_id"]].append(row)
        by_component[row["right_component_id"]].append(row)
    for component_id, component_rows in by_component.items():
        ranked = sorted(
            component_rows,
            key=lambda row: (
                row["visual_different_score"],
                row["temporal_gap_frames"],
                row["left_component_id"],
                row["right_component_id"],
            ),
        )
        for rank, row in enumerate(ranked, 1):
            row[f"visual_rank_for_{component_id}"] = rank
    for row in rows:
        ranks = [
            row.pop(f"visual_rank_for_{row['left_component_id']}", None),
            row.pop(f"visual_rank_for_{row['right_component_id']}", None),
        ]
        row["reciprocal_visual_top2"] = all(
            isinstance(rank, int) and rank <= 2 for rank in ranks
        )
        row["left_visual_rank"] = ranks[0]
        row["right_visual_rank"] = ranks[1]
        row["priority_tier"] = (
            0
            if row["same_shot_transition"]
            and row["temporal_gap_frames"] <= 30
            and row["endpoint_distance_body_heights"] <= 1.0
            else 1
            if row["reciprocal_visual_top2"]
            else 2
        )
        row["team_priority"] = {"same": 0, "unknown": 1, "opposite": 2}[
            row["team_relation"]
        ]
    rows.sort(
        key=lambda row: (
            row["priority_tier"],
            row["team_priority"],
            row["visual_different_score"] if row["priority_tier"] == 1 else 0.0,
            row["temporal_gap_frames"],
            row["endpoint_distance_body_heights"],
            row["visual_different_score"],
            row["left_component_id"],
            row["right_component_id"],
        )
    )
    return rows, excluded


def _evenly_spaced_sample_ids(sample_ids: list[str], count: int, samples: dict[str, dict]) -> list[str]:
    ordered = sorted(set(sample_ids), key=lambda value: (int(samples[value]["frame_idx"]), value))
    if len(ordered) <= count:
        return ordered
    if count == 1:
        return [ordered[len(ordered) // 2]]
    indices = [round(index * (len(ordered) - 1) / (count - 1)) for index in range(count)]
    return [ordered[index] for index in indices]


def _render_html(review_items: list[dict], binding: str, reviewer: str) -> str:
    html = TEMPLATE_PATH.read_text(encoding="utf-8")
    replacements = {
        "__REVIEW_ITEMS_JSON__": json.dumps(
            review_items, ensure_ascii=False, separators=(",", ":")
        ).replace("</", "<\\/"),
        "__BINDING_JSON__": json.dumps(binding),
        "__NAMESPACE_JSON__": json.dumps(binding[:16]),
        "__REVIEWER_JSON__": json.dumps(reviewer, ensure_ascii=False),
    }
    for marker, value in replacements.items():
        if marker not in html:
            raise ReviewBuildError(f"review template is missing placeholder {marker}")
        html = html.replace(marker, value)
    return html


def _input_binding(payload: dict) -> str:
    return hashlib.sha256(
        json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


def build_review_package(
    *,
    config_path: Path,
    repo_root: Path,
    output: Path,
    reviewer: str,
) -> dict:
    if output.exists():
        raise FileExistsError(f"output already exists: {output}")
    reviewer = reviewer.strip()
    if not reviewer:
        raise ReviewBuildError("reviewer is required")
    if not TEMPLATE_PATH.is_file():
        raise ReviewBuildError(f"review template is missing: {TEMPLATE_PATH}")
    config = _read_json(config_path, "cross-track review config")
    if config.get("schema_version") != 1 or config.get("test10_opened") is not False:
        raise ReviewBuildError("config must be schema v1 with test10_opened=false")
    parameters = config.get("parameters")
    if not isinstance(parameters, dict):
        raise ReviewBuildError("config parameters are missing")
    context_samples = parameters.get("context_samples_per_side")
    minimum_feature_samples = parameters.get("minimum_feature_samples")
    team_minimum_posterior = parameters.get("team_minimum_posterior")
    if not isinstance(context_samples, int) or not 2 <= context_samples <= 8:
        raise ReviewBuildError("context_samples_per_side must be an integer in [2,8]")
    if not isinstance(minimum_feature_samples, int) or minimum_feature_samples < 4:
        raise ReviewBuildError("minimum_feature_samples must be an integer >=4")
    if not isinstance(team_minimum_posterior, (int, float)) or not 0.5 < float(
        team_minimum_posterior
    ) <= 1.0:
        raise ReviewBuildError("team_minimum_posterior must be in (0.5,1]")

    gold_config_path, gold_config_sha = _verify_binding(
        repo_root, config.get("gold_config"), "Gold config"
    )
    gold_config = _read_json(gold_config_path, "Gold config")
    if gold_config.get("test10_opened") is not False:
        raise ReviewBuildError("Gold config does not preserve sealed test10")
    model_path, model_sha = _verify_binding(
        repo_root, config.get("selection_model"), "selection model"
    )
    model_payload = _read_json(model_path, "selection model")
    game_entries = config.get("games")
    if not isinstance(game_entries, list) or not game_entries:
        raise ReviewBuildError("config games must be a non-empty array")
    configured_games = {str(entry.get("game")) for entry in game_entries}
    gold_entries = {
        str(entry.get("game")): entry for entry in gold_config.get("gold_games", [])
    }
    if configured_games != set(gold_entries):
        raise ReviewBuildError("configured games must exactly match frozen Gold games")

    bindings = {
        "config": {"path": str(config_path.resolve()), "sha256": sha256_file(config_path)},
        "gold_config": {"path": str(gold_config_path), "sha256": gold_config_sha},
        "selection_model": {"path": str(model_path), "sha256": model_sha},
        "review_template": {
            "path": str(TEMPLATE_PATH),
            "sha256": sha256_file(TEMPLATE_PATH),
        },
        "games": [],
    }
    all_candidates = []
    all_hard_negatives = []
    game_assets = {}
    game_summaries = {}
    frame_binding_rows = []

    for entry in sorted(game_entries, key=lambda row: str(row.get("game"))):
        game = str(entry.get("game", ""))
        _reject_test10(game, "review game")
        gold_entry = gold_entries[game]
        gold_package = _resolve(repo_root, gold_entry.get("package"), f"{game} Gold package")
        gold_manifest_path = gold_package / "manifest.json"
        if sha256_file(gold_manifest_path) != gold_entry.get("manifest_sha256"):
            raise ReviewBuildError(f"{game} Gold manifest checksum mismatch")
        gold_manifest, gold_outputs = _verify_package_outputs(
            gold_package, f"{game} Gold package"
        )
        if gold_manifest.get("review_tier") != "independent_dual_review":
            raise ReviewBuildError(f"{game} component package is not dual-review Gold")
        gold_rows = _read_jsonl(
            gold_outputs["component_tracklets.jsonl"], f"{game} Gold observations"
        )
        components = _component_groups(gold_rows, game)

        sim_manifest_path, sim_manifest_sha = _verify_binding(
            repo_root, entry.get("simultaneous_manifest"), f"{game} simultaneous manifest"
        )
        sim_package = sim_manifest_path.parent
        sim_manifest, sim_outputs = _verify_package_outputs(
            sim_package, f"{game} simultaneous benchmark"
        )
        if sha256_file(sim_manifest_path) != sim_manifest_sha:
            raise ReviewBuildError(f"{game} simultaneous manifest drifted during audit")
        samples = _index_unique(
            _read_jsonl(sim_outputs["samples.jsonl"], f"{game} samples"),
            "sample_id",
            f"{game} sample",
        )
        sequences = _index_unique(
            _read_jsonl(sim_outputs["sequences.jsonl"], f"{game} sequences"),
            "sequence_id",
            f"{game} sequence",
        )
        private_pairs = _read_jsonl(
            sim_outputs["private_pairs.jsonl"], f"{game} private pairs"
        )
        sample_to_component, package_teams = _sample_component_map(
            sequences, private_pairs, game
        )

        feature_path, feature_sha = _verify_binding(
            repo_root, entry.get("deterministic_features"), f"{game} deterministic features"
        )
        features = _index_unique(
            _read_jsonl(feature_path, f"{game} deterministic features"),
            "sample_id",
            f"{game} deterministic feature",
        )
        representations, component_sample_ids = _representations(
            features, sample_to_component, minimum_feature_samples
        )
        team_binding = entry.get("team_evidence")
        team_index = None
        team_path = None
        team_sha = None
        if team_binding is not None:
            team_path, team_sha = _verify_binding(
                repo_root, team_binding, f"{game} team evidence"
            )
            team_index = _team_index(
                _read_jsonl(team_path, f"{game} team evidence"), game
            )

        metas = {}
        for component_id, component_rows in sorted(components.items()):
            team = _component_team(
                component_rows,
                team_index,
                package_teams.get(component_id, set()),
                float(team_minimum_posterior),
            )
            metas[component_id] = _component_meta(component_id, component_rows, team)
        hard_negatives = _hard_negatives(metas, game)
        candidates, excluded = _candidate_pairs(
            game=game,
            metas=metas,
            representations=representations,
            model_payload=model_payload,
        )
        for row in candidates:
            left_ids = component_sample_ids[row["left_component_id"]]
            right_ids = component_sample_ids[row["right_component_id"]]
            row["left_sample_ids"] = _evenly_spaced_sample_ids(
                left_ids, context_samples, samples
            )
            row["right_sample_ids"] = _evenly_spaced_sample_ids(
                right_ids, context_samples, samples
            )
            if min(len(row["left_sample_ids"]), len(row["right_sample_ids"])) < 2:
                raise ReviewBuildError(f"{game} candidate lacks two-sided visual evidence")
            for sample_id in row["left_sample_ids"] + row["right_sample_ids"]:
                sample = samples[sample_id]
                source_frame = sim_package / sample["frame_path"]
                if not source_frame.is_file():
                    raise ReviewBuildError(f"{game} source frame is missing: {source_frame}")
                actual = sha256_file(source_frame)
                if actual != sample.get("frame_sha256"):
                    raise ReviewBuildError(f"{game} source frame checksum mismatch: {sample_id}")
                frame_binding_rows.append(
                    {"game": game, "sample_id": sample_id, "sha256": actual}
                )
        all_candidates.extend(candidates)
        all_hard_negatives.extend(hard_negatives)
        game_assets[game] = {"samples": samples, "sim_package": sim_package}
        game_binding = {
            "game": game,
            "gold_manifest": {
                "path": str(gold_manifest_path),
                "sha256": gold_entry["manifest_sha256"],
            },
            "gold_outputs": {
                name: {"path": str(path), "sha256": gold_manifest["outputs"][name]}
                for name, path in sorted(gold_outputs.items())
            },
            "simultaneous_manifest": {
                "path": str(sim_manifest_path),
                "sha256": sim_manifest_sha,
            },
            "simultaneous_outputs": {
                name: {"path": str(path), "sha256": sim_manifest["outputs"][name]}
                for name, path in sorted(sim_outputs.items())
            },
            "deterministic_features": {
                "path": str(feature_path),
                "sha256": feature_sha,
            },
            "team_evidence": (
                {"path": str(team_path), "sha256": team_sha}
                if team_path is not None
                else None
            ),
        }
        bindings["games"].append(game_binding)
        game_summaries[game] = {
            "candidate_pairs": len(candidates),
            "components": len(components),
            "components_with_feature_evidence": len(representations),
            "components_with_stable_team": sum(
                meta["team"] is not None for meta in metas.values()
            ),
            "derived_same_frame_hard_negatives": len(hard_negatives),
            "excluded_pairs": dict(sorted(excluded.items())),
        }

    all_candidates.sort(
        key=lambda row: (
            row["priority_tier"],
            row["team_priority"],
            row["game"],
            row["temporal_gap_frames"],
            row["endpoint_distance_body_heights"],
            row["visual_different_score"],
            row["left_component_id"],
            row["right_component_id"],
        )
    )
    if not all_candidates:
        raise ReviewBuildError("no real cross-raw candidate pairs passed the structural universe")
    input_payload = {
        "bindings": bindings,
        "candidate_universe": (
            "all cross-raw, disjoint-span pairs with minimum deterministic feature "
            "evidence; team and model score order but never select or label"
        ),
        "parameters": parameters,
        "required_frames": [
            {"game": game, "sample_id": sample_id, "sha256": sha256}
            for game, sample_id, sha256 in sorted(
                {
                    (row["game"], row["sample_id"], row["sha256"])
                    for row in frame_binding_rows
                }
            )
        ],
        "schema_version": 1,
        "test10_opened": False,
    }
    binding = _input_binding(input_payload)

    output.mkdir(parents=True)
    review_items = []
    private_rows = []
    for review_order, candidate in enumerate(all_candidates, 1):
        pair_key = (
            f"{candidate['game']}|{candidate['left_component_id']}|"
            f"{candidate['right_component_id']}"
        )
        review_id = "cross-track-" + hashlib.sha256(
            f"{binding}\x1f{pair_key}".encode()
        ).hexdigest()[:16]
        evidence = []
        private_evidence = []
        assets = game_assets[candidate["game"]]
        for side in ("left", "right"):
            for order, sample_id in enumerate(candidate[f"{side}_sample_ids"], 1):
                sample = assets["samples"][sample_id]
                bbox = sample["bbox"]
                row = {
                    "frame_idx": int(sample["frame_idx"]),
                    "x1": bbox[0],
                    "y1": bbox[1],
                    "x2": bbox[2],
                    "y2": bbox[3],
                }
                relative = Path("crops") / review_id / f"{side}_{order:02d}.jpg"
                source_frame = assets["sim_package"] / sample["frame_path"]
                write_evidence_crop(
                    source_frame, row, output / relative, side, order
                )
                evidence.append(
                    {"side": side, "order": order, "path": relative.as_posix()}
                )
                private_evidence.append(
                    {
                        "side": side,
                        "order": order,
                        "sample_id": sample_id,
                        "source_frame_idx": int(sample["frame_idx"]),
                        "source_frame_sha256": sample["frame_sha256"],
                        "crop_path": relative.as_posix(),
                        "crop_sha256": sha256_file(output / relative),
                    }
                )
        review_items.append(
            {
                "evidence": evidence,
                "review_id": review_id,
                "review_order": review_order,
            }
        )
        private_rows.append(
            {
                **candidate,
                "evidence": private_evidence,
                "review_id": review_id,
                "review_order": review_order,
            }
        )

    review_items_path = output / "review_items.json"
    private_path = output / "private_manifest.jsonl"
    hard_negative_path = output / "derived_hard_negatives.jsonl"
    input_binding_path = output / "input_binding.json"
    html_path = output / "index.html"
    _write_json(review_items_path, review_items)
    _write_jsonl(private_path, private_rows)
    _write_jsonl(hard_negative_path, all_hard_negatives)
    _write_json(input_binding_path, input_payload)
    html_path.write_text(
        _render_html(review_items, binding, reviewer), encoding="utf-8"
    )
    manifest = {
        "advisory_only": True,
        "binding_sha256": binding,
        "candidate_only": True,
        "candidate_universe_complete_within_frozen_feature_scope": True,
        "competition": "CBA",
        "gold_eligible": False,
        "global_candidate_universe_complete": False,
        "labels": LABELS,
        "production_change_allowed": False,
        "purpose": "blind real cross-raw identity continuation review",
        "review_cases": len(review_items),
        "review_tier_required": "independent_dual_review_plus_adjudication",
        "reviewer": reviewer,
        "schema_version": 1,
        "selection_policy": (
            "team and model scores only order the frozen feature-evidenced structural "
            "universe; they never create labels or remove eligible pairs"
        ),
        "summary": {
            "candidate_pairs": len(review_items),
            "derived_same_frame_hard_negatives": len(all_hard_negatives),
            "games": game_summaries,
            "known_team_relation": dict(
                sorted(
                    collections.Counter(
                        row["team_relation"] for row in all_candidates
                    ).items()
                )
            ),
            "priority_tiers": dict(
                sorted(
                    collections.Counter(
                        str(row["priority_tier"]) for row in all_candidates
                    ).items()
                )
            ),
        },
        "test10_opened": False,
        "training_allowed": False,
        "outputs": {
            "derived_hard_negatives.jsonl": sha256_file(hard_negative_path),
            "index.html": sha256_file(html_path),
            "input_binding.json": sha256_file(input_binding_path),
            "private_manifest.jsonl": sha256_file(private_path),
            "review_items.json": sha256_file(review_items_path),
        },
    }
    _write_json(output / "manifest.json", manifest)
    return manifest


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--repo-root", type=Path, default=Path("."))
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--reviewer", required=True)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        manifest = build_review_package(
            config_path=args.config,
            repo_root=args.repo_root.resolve(),
            output=args.output,
            reviewer=args.reviewer,
        )
    except (
        FileExistsError,
        KeyError,
        ReviewBuildError,
        TypeError,
        ValueError,
    ) as exc:
        print(str(exc), file=sys.stderr)
        return 2
    print(json.dumps(manifest["summary"], sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
