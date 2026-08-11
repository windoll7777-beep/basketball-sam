"""Evaluate the official GTA DBSCAN splitter on seven CBA purity Gold games.

The official algorithm is replayed from its frozen source contract: per-track
feature standardization, cosine DBSCAN, optional noise reassignment, and the
official maximum-cluster reduction.  The 94 clean temporal pairs are scored;
the seven questionable pairs remain diagnostics only.  Default transfer,
leave-one-game-out selection, and an explicitly non-promotable development
oracle are reported separately.
"""

from __future__ import annotations

import argparse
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
    DEFAULT_CONFIG,
    GTASplitterCacheError,
    _load_samples,
    _write_jsonl,
)


class GTASplitterEvaluationError(GTASplitterCacheError):
    """The GTA splitter evaluation contract is invalid."""


def _load_cache(
    cache_dir: Path,
    expected_samples: list[dict],
    dimension: int,
    config_sha256: str,
):
    try:
        import numpy as np
    except ImportError as exc:  # pragma: no cover - environment contract
        raise GTASplitterEvaluationError("numpy is required") from exc
    _reject_test10(cache_dir, "GTA splitter cache")
    manifest_path = cache_dir / "manifest.json"
    manifest = _read_json(manifest_path, "GTA splitter cache manifest")
    if (
        manifest.get("schema_version") != 1
        or manifest.get("test10_opened") is not False
        or manifest.get("training_allowed") is not False
    ):
        raise GTASplitterEvaluationError("GTA splitter cache safety mismatch")
    if manifest.get("inputs", {}).get("config", {}).get("sha256") != config_sha256:
        raise GTASplitterEvaluationError("GTA splitter cache config checksum mismatch")
    outputs = manifest.get("outputs")
    if not isinstance(outputs, dict):
        raise GTASplitterEvaluationError("GTA splitter cache outputs are missing")
    paths = {}
    for name in (
        "samples.jsonl",
        "features.npy",
        "pre_normalization_norms.npy",
        "feature_cache_report.json",
    ):
        path = cache_dir / name
        if not path.is_file() or sha256_file(path) != outputs.get(name):
            raise GTASplitterEvaluationError(f"cache output mismatch: {name}")
        paths[name] = path
    samples = _read_jsonl(paths["samples.jsonl"], "GTA splitter cache samples")
    public_expected = [
        {key: value for key, value in row.items() if key != "frame_root"}
        for row in expected_samples
    ]
    if samples != public_expected:
        raise GTASplitterEvaluationError("cache samples do not match frozen Gold inputs")
    features = np.load(paths["features.npy"], allow_pickle=False)
    norms = np.load(paths["pre_normalization_norms.npy"], allow_pickle=False)
    if features.shape != (len(samples), dimension) or norms.shape != (len(samples),):
        raise GTASplitterEvaluationError("cache array shape mismatch")
    if not np.isfinite(features).all() or not np.isfinite(norms).all():
        raise GTASplitterEvaluationError("cache arrays contain non-finite values")
    feature_norms = np.linalg.norm(features, axis=1)
    if not np.allclose(feature_norms, 1.0, atol=1e-5):
        raise GTASplitterEvaluationError("cache features are not L2-normalized")
    return samples, features, {
        "manifest": {"path": str(manifest_path), "sha256": sha256_file(manifest_path)},
        "outputs": {
            name: {"path": str(path), "sha256": outputs[name]}
            for name, path in paths.items()
        },
    }


def _load_temporal(repo_root: Path, gold_binding: dict) -> tuple[list[dict], set[str], dict]:
    gold_path, gold_sha = _verify_file(
        repo_root, gold_binding, "splitter Gold config"
    )
    gold = _read_json(gold_path, "splitter Gold config")
    temporal = gold.get("temporal", {})
    ledger_path, ledger_sha = _verify_file(
        repo_root, temporal.get("ledger"), "temporal pair ledger"
    )
    held_path, held_sha = _verify_file(
        repo_root, temporal.get("held"), "held temporal pairs"
    )
    rows = _read_jsonl(ledger_path, "temporal pair ledger")
    held_data = _read_json(held_path, "held temporal pairs")
    held = {row.get("pair") for row in held_data.get("pairs", [])}
    if len(rows) != temporal.get("total_pairs") or len(held) != temporal.get(
        "held_pairs"
    ):
        raise GTASplitterEvaluationError("temporal ledger counts mismatch")
    clean = [
        row
        for row in rows
        if f"{row.get('game')}::{row.get('review_id')}" not in held
    ]
    if len(clean) != temporal.get("clean_pairs"):
        raise GTASplitterEvaluationError("clean temporal pair count mismatch")
    return clean, held, {
        "gold_config": {"path": str(gold_path), "sha256": gold_sha},
        "held": {"path": str(held_path), "sha256": held_sha},
        "ledger": {"path": str(ledger_path), "sha256": ledger_sha},
    }


def _anchor_bbox(side: dict, frame_idx: int) -> tuple[float, float, float, float]:
    boxes = {
        tuple(float(row[key]) for key in ("x1", "y1", "x2", "y2"))
        for row in side.get("observations", [])
        if row.get("frame_idx") == frame_idx
    }
    if len(boxes) != 1:
        raise GTASplitterEvaluationError("temporal anchor bbox is ambiguous")
    return next(iter(boxes))


def _bind_pairs(clean: list[dict], samples: list[dict]) -> list[dict]:
    by_frame = defaultdict(list)
    for sample in samples:
        by_frame[(sample["game"], sample["frame_idx"])].append(sample)
    result = []
    for row in clean:
        game = row.get("game")
        label = row.get("label")
        if label not in {"same_identity", "different_identity"}:
            raise GTASplitterEvaluationError("temporal pair label is invalid")
        bound = []
        for side in ("left", "right"):
            frame_idx = row.get(f"{side}_anchor")
            bbox = _anchor_bbox(row.get(side, {}), frame_idx)
            matches = [
                sample
                for sample in by_frame[(game, frame_idx)]
                if tuple(sample["bbox_xyxy"]) == bbox
            ]
            if len(matches) != 1:
                raise GTASplitterEvaluationError(
                    f"temporal anchor does not match one observation: {game}"
                )
            bound.append(matches[0])
        if bound[0]["raw_tracklet_key"] != bound[1]["raw_tracklet_key"]:
            raise GTASplitterEvaluationError("temporal pair crosses raw tracks")
        result.append(
            {
                "game": game,
                "label": label,
                "left_feature_index": bound[0]["feature_index"],
                "pair_id": f"{game}::{row['review_id']}",
                "raw_tracklet_key": bound[0]["raw_tracklet_key"],
                "right_feature_index": bound[1]["feature_index"],
            }
        )
    result.sort(key=lambda row: row["pair_id"])
    return result


def _component_groups(
    bindings: dict, samples: list[dict], expected: dict
) -> dict[tuple[str, str], dict]:
    sample_index = {
        (row["game"], row["raw_tracklet_key"], row["frame_idx"]): row[
            "feature_index"
        ]
        for row in samples
    }
    groups = {}
    assigned_observations = 0
    game_names = sorted(
        key
        for key, value in bindings.items()
        if isinstance(value, dict) and "component_tracklets" in value
    )
    for game in game_names:
        path = Path(bindings[game]["component_tracklets"]["path"])
        for row in _read_jsonl(path, f"{game} Gold component rows"):
            component = row.get("identity_component_id")
            if not isinstance(component, str):
                continue
            raw_track = row.get("source_tracklet_key") or row.get(
                "raw_tracklet_key"
            )
            lookup = (game, raw_track, row.get("frame_idx"))
            if lookup not in sample_index:
                raise GTASplitterEvaluationError(
                    f"Gold component observation is absent from cache: {lookup}"
                )
            group = groups.setdefault(
                (game, component),
                {"feature_indices": [], "game": game, "raw_tracklet_key": raw_track},
            )
            if group["raw_tracklet_key"] != raw_track:
                raise GTASplitterEvaluationError("Gold component crosses raw tracks")
            group["feature_indices"].append(sample_index[lookup])
            assigned_observations += 1
    if len(groups) != expected.get("components") or assigned_observations != expected.get(
        "assigned_component_observations"
    ):
        raise GTASplitterEvaluationError("Gold component scope mismatch")
    return groups


def _grid(config: dict) -> list[dict]:
    grid = config.get("search_grid", {})
    keys = ("min_len", "eps", "min_samples", "max_k")
    values = []
    for key in keys:
        options = grid.get(key)
        if not isinstance(options, list) or not options:
            raise GTASplitterEvaluationError(f"splitter grid is missing {key}")
        values.append(options)
    rows = []
    for combination in itertools.product(*values):
        row = dict(zip(keys, combination))
        if (
            not isinstance(row["min_len"], int)
            or row["min_len"] <= 0
            or not isinstance(row["eps"], (int, float))
            or not 0 < float(row["eps"]) < 2
            or not isinstance(row["min_samples"], int)
            or row["min_samples"] <= 0
            or not isinstance(row["max_k"], int)
            or row["max_k"] <= 1
        ):
            raise GTASplitterEvaluationError("splitter grid value is invalid")
        row["eps"] = float(row["eps"])
        rows.append(row)
    return rows


def _scaled_tracks(samples: list[dict], features):
    try:
        import numpy as np
        from sklearn.preprocessing import StandardScaler
    except ImportError as exc:  # pragma: no cover - environment contract
        raise GTASplitterEvaluationError("scikit-learn is required") from exc
    grouped = defaultdict(list)
    for sample in samples:
        grouped[(sample["game"], sample["raw_tracklet_key"])].append(
            sample["feature_index"]
        )
    result = {}
    for key, indices in grouped.items():
        indices.sort(key=lambda index: samples[index]["frame_idx"])
        matrix = features[np.asarray(indices, dtype=np.int64)]
        result[key] = {
            "feature_indices": indices,
            "scaled": StandardScaler().fit_transform(matrix),
        }
    return result


def _official_labels(scaled, eps: float, min_samples: int, max_k: int):
    try:
        import numpy as np
        from scipy.spatial.distance import cdist
        from sklearn.cluster import DBSCAN
    except ImportError as exc:  # pragma: no cover - environment contract
        raise GTASplitterEvaluationError("GTA splitter dependencies are missing") from exc
    labels = DBSCAN(
        eps=eps, min_samples=min_samples, metric="cosine"
    ).fit(scaled).labels_.copy()
    unique = np.unique(labels)
    unique = unique[unique != -1]
    if -1 in labels and len(unique) > 1:
        centers = np.asarray([scaled[labels == label].mean(axis=0) for label in unique])
        for index in np.where(labels == -1)[0]:
            distances = cdist([scaled[index]], centers, metric="cosine")
            labels[index] = list(unique)[int(np.argmin(distances))]
    clusters = len(unique)
    while max_k and clusters > max_k:
        centers = np.asarray([scaled[labels == label].mean(axis=0) for label in unique])
        distances = cdist(centers, centers, metric="cosine")
        np.fill_diagonal(distances, np.inf)
        first, second = np.unravel_index(np.argmin(distances), distances.shape)
        labels[labels == unique[second]] = unique[first]
        unique = np.unique(labels)
        unique = unique[unique != -1]
        clusters = len(unique)
    if clusters <= 1:
        return np.zeros(len(scaled), dtype=np.int32)
    if np.any(labels < 0):
        raise GTASplitterEvaluationError("official split unexpectedly retained noise")
    return labels.astype(np.int32)


def _assign(params: dict, tracks: dict, observation_count: int):
    try:
        import numpy as np
    except ImportError as exc:  # pragma: no cover - environment contract
        raise GTASplitterEvaluationError("numpy is required") from exc
    assignments = np.zeros(observation_count, dtype=np.int32)
    split_tracks = 0
    eligible_tracks = 0
    eligible_observations = 0
    output_clusters = 0
    alternating_transitions = 0
    for track in tracks.values():
        indices = track["feature_indices"]
        if len(indices) < params["min_len"]:
            labels = np.zeros(len(indices), dtype=np.int32)
        else:
            eligible_tracks += 1
            eligible_observations += len(indices)
            labels = _official_labels(
                track["scaled"],
                params["eps"],
                params["min_samples"],
                params["max_k"],
            )
        clusters = len(np.unique(labels))
        split_tracks += int(clusters > 1)
        output_clusters += clusters
        alternating_transitions += int(np.sum(labels[1:] != labels[:-1]))
        assignments[np.asarray(indices, dtype=np.int64)] = labels
    return assignments, {
        "alternating_cluster_transitions": alternating_transitions,
        "eligible_observations": eligible_observations,
        "eligible_tracks": eligible_tracks,
        "input_observations": observation_count,
        "input_tracks": len(tracks),
        "observation_conservation": True,
        "output_clusters": output_clusters,
        "output_observations": observation_count,
        "split_tracks": split_tracks,
    }


def _metrics(pairs: list[dict], assignments, games: set[str] | None = None) -> dict:
    selected = [row for row in pairs if games is None or row["game"] in games]
    counts = Counter()
    for row in selected:
        predicted_different = (
            assignments[row["left_feature_index"]]
            != assignments[row["right_feature_index"]]
        )
        if row["label"] == "same_identity":
            counts["same_pairs"] += 1
            counts["wrong_cut"] += int(predicted_different)
            counts["correct_same"] += int(not predicted_different)
        else:
            counts["different_pairs"] += 1
            counts["true_cut"] += int(predicted_different)
            counts["missed_cut"] += int(not predicted_different)
    total = len(selected)
    correct = counts["correct_same"] + counts["true_cut"]
    return {
        "accuracy": correct / total if total else None,
        "automatic_pair_coverage": 1.0 if total else 0.0,
        "correct_same": counts["correct_same"],
        "different_pairs": counts["different_pairs"],
        "missed_cut": counts["missed_cut"],
        "pairs": total,
        "same_pairs": counts["same_pairs"],
        "true_cut": counts["true_cut"],
        "wrong_cut": counts["wrong_cut"],
    }


def _component_metrics(
    groups: dict[tuple[str, str], dict],
    assignments,
    games: set[str] | None = None,
) -> dict:
    try:
        import numpy as np
    except ImportError as exc:  # pragma: no cover - environment contract
        raise GTASplitterEvaluationError("numpy is required") from exc
    selected = [
        group
        for group in groups.values()
        if games is None or group["game"] in games
    ]
    observations = 0
    fragmented = 0
    wrong_observations = 0
    for group in selected:
        labels = assignments[np.asarray(group["feature_indices"], dtype=np.int64)]
        counts = Counter(int(label) for label in labels)
        observations += len(labels)
        fragmented += int(len(counts) > 1)
        wrong_observations += len(labels) - max(counts.values())
    return {
        "component_observation_accuracy": (
            (observations - wrong_observations) / observations
            if observations
            else None
        ),
        "component_observations": observations,
        "components": len(selected),
        "fragmented_components": fragmented,
        "intact_components": len(selected) - fragmented,
        "wrong_cut_observations": wrong_observations,
    }


def _selection_key(row: dict) -> tuple:
    metrics = row["metrics"]
    params = row["params"]
    return (
        metrics["true_cut"],
        params["min_len"],
        params["eps"],
        params["min_samples"],
        -params["max_k"],
    )


def evaluate(config_path: Path, repo_root: Path, cache_dir: Path) -> dict:
    config, expected_samples, source_bindings = _load_samples(config_path, repo_root)
    official = config["official"]
    config_sha = sha256_file(config_path)
    samples, features, cache_bindings = _load_cache(
        cache_dir,
        expected_samples,
        official["expected_feature_dimension"],
        config_sha,
    )
    clean, held, temporal_bindings = _load_temporal(
        repo_root, config.get("gold_config")
    )
    pairs = _bind_pairs(clean, samples)
    expected = config.get("expected", {})
    if len(pairs) != expected.get("clean_pairs") or len(held) != expected.get(
        "held_pairs"
    ):
        raise GTASplitterEvaluationError("splitter evaluation scope mismatch")
    tracks = _scaled_tracks(samples, features)
    component_groups = _component_groups(source_bindings, samples, expected)
    grid_results = []
    assignment_cache = {}
    for params in _grid(config):
        key = tuple(params[name] for name in ("min_len", "eps", "min_samples", "max_k"))
        assignments, track_metrics = _assign(params, tracks, len(samples))
        assignment_cache[key] = assignments
        grid_results.append(
            {
                "component_metrics": _component_metrics(
                    component_groups, assignments
                ),
                "metrics": _metrics(pairs, assignments),
                "params": params,
                "track_metrics": track_metrics,
            }
        )
    default = config.get("official_default")
    default_key = tuple(
        default[name] for name in ("min_len", "eps", "min_samples", "max_k")
    )
    if default_key not in assignment_cache:
        raise GTASplitterEvaluationError("official default is absent from search grid")
    default_result = next(
        row
        for row in grid_results
        if tuple(
            row["params"][name]
            for name in ("min_len", "eps", "min_samples", "max_k")
        )
        == default_key
    )
    games = sorted({row["game"] for row in samples})
    loo_folds = []
    loo_predictions = []
    for held_game in games:
        train_games = set(games) - {held_game}
        candidates = []
        for row in grid_results:
            params = row["params"]
            key = tuple(
                params[name] for name in ("min_len", "eps", "min_samples", "max_k")
            )
            metrics = _metrics(pairs, assignment_cache[key], train_games)
            component_metrics = _component_metrics(
                component_groups, assignment_cache[key], train_games
            )
            if (
                metrics["wrong_cut"] == 0
                and component_metrics["fragmented_components"] == 0
            ):
                candidates.append(
                    {
                        "component_metrics": component_metrics,
                        "key": key,
                        "metrics": metrics,
                        "params": params,
                    }
                )
        if not candidates:
            raise GTASplitterEvaluationError(f"no zero-wrong-cut train point: {held_game}")
        chosen = max(candidates, key=_selection_key)
        assignments = assignment_cache[chosen["key"]]
        held_metrics = _metrics(pairs, assignments, {held_game})
        held_component_metrics = _component_metrics(
            component_groups, assignments, {held_game}
        )
        loo_folds.append(
            {
                "held_game": held_game,
                "held_component_metrics": held_component_metrics,
                "held_metrics": held_metrics,
                "selected_params": chosen["params"],
                "train_component_metrics": chosen["component_metrics"],
                "train_metrics": chosen["metrics"],
            }
        )
        for pair in pairs:
            if pair["game"] != held_game:
                continue
            predicted_different = bool(
                assignments[pair["left_feature_index"]]
                != assignments[pair["right_feature_index"]]
            )
            loo_predictions.append(
                {
                    **pair,
                    "method": "leave_one_game_out_zero_wrong_cut",
                    "predicted_relation": (
                        "different_identity" if predicted_different else "same_identity"
                    ),
                    "selected_params": chosen["params"],
                }
            )
    loo_metrics = {
        name: sum(fold["held_metrics"][name] for fold in loo_folds)
        for name in (
            "correct_same",
            "different_pairs",
            "missed_cut",
            "pairs",
            "same_pairs",
            "true_cut",
            "wrong_cut",
        )
    }
    loo_metrics["accuracy"] = (
        (loo_metrics["correct_same"] + loo_metrics["true_cut"])
        / loo_metrics["pairs"]
    )
    loo_metrics["automatic_pair_coverage"] = 1.0
    loo_component_metrics = {
        name: sum(fold["held_component_metrics"][name] for fold in loo_folds)
        for name in (
            "component_observations",
            "components",
            "fragmented_components",
            "intact_components",
            "wrong_cut_observations",
        )
    }
    component_observations = loo_component_metrics["component_observations"]
    loo_component_metrics["component_observation_accuracy"] = (
        (
            component_observations
            - loo_component_metrics["wrong_cut_observations"]
        )
        / component_observations
    )
    oracle_candidates = [
        row
        for row in grid_results
        if row["metrics"]["wrong_cut"] == 0
        and row["component_metrics"]["fragmented_components"] == 0
    ]
    oracle = max(oracle_candidates, key=_selection_key) if oracle_candidates else None
    default_assignments = assignment_cache[default_key]
    default_predictions = []
    for pair in pairs:
        predicted_different = bool(
            default_assignments[pair["left_feature_index"]]
            != default_assignments[pair["right_feature_index"]]
        )
        default_predictions.append(
            {
                **pair,
                "method": "official_default_transfer",
                "predicted_relation": (
                    "different_identity" if predicted_different else "same_identity"
                ),
                "selected_params": default,
            }
        )
    assignments_rows = [
        {
            "feature_index": sample["feature_index"],
            "frame_idx": sample["frame_idx"],
            "game": sample["game"],
            "method": "official_default_transfer",
            "predicted_cluster": int(default_assignments[sample["feature_index"]]),
            "raw_tracklet_key": sample["raw_tracklet_key"],
            "sample_id": sample["sample_id"],
        }
        for sample in samples
    ]
    report = {
        "advisory_only": True,
        "automatic_split_allowed": loo_metrics["wrong_cut"] == 0
        and loo_component_metrics["fragmented_components"] == 0
        and loo_metrics["true_cut"] > 0,
        "competition": "CBA",
        "evaluation_scope": "seven_game_development_purity_gold",
        "held_semantics": "questionable_diagnostics_excluded_from_scores",
        "inputs": {
            **source_bindings,
            **temporal_bindings,
            "feature_cache": cache_bindings,
            "config": {"path": str(config_path), "sha256": sha256_file(config_path)},
        },
        "leave_one_game_out": {
            "component_metrics": loo_component_metrics,
            "folds": loo_folds,
            "metrics": loo_metrics,
        },
        "official_default_transfer": default_result,
        "official_method": {
            "algorithm": (
                "StandardScaler then cosine DBSCAN with official noise and max-k rules"
            ),
            "repository": official["official_repository"],
            "source_sha256": source_bindings["official_refine_tracklets_source"][
                "sha256"
            ],
        },
        "production_promotion_allowed": False,
        "schema_version": 1,
        "search_grid_frozen_before_full_splitter_scores": True,
        "scope": {
            "clean_pairs": len(pairs),
            "games": len(games),
            "observations": len(samples),
            "questionable_held_pairs": len(held),
            "raw_tracks": len(tracks),
        },
        "test10_opened": False,
        "training_allowed": False,
        "unseen_claim": False,
        "zero_wrong_cut_development_oracle": oracle,
    }
    return {
        "assignments": assignments_rows,
        "curves": grid_results,
        "predictions": sorted(
            default_predictions + loo_predictions,
            key=lambda row: (row["method"], row["pair_id"]),
        ),
        "report": report,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--repo-root", type=Path, default=Path.cwd())
    parser.add_argument("--feature-cache", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        output = args.output.resolve()
        _reject_test10(output, "GTA splitter evaluation output")
        if output.exists():
            raise GTASplitterEvaluationError(f"output already exists: {output}")
        built = evaluate(
            args.config.resolve(), args.repo_root.resolve(), args.feature_cache.resolve()
        )
        temp = output.with_name(f".{output.name}.tmp")
        if temp.exists():
            shutil.rmtree(temp)
        temp.mkdir(parents=True)
        assignments = temp / "official_default_assignments.jsonl"
        curves = temp / "parameter_curves.json"
        predictions = temp / "pair_predictions.jsonl"
        report = temp / "evaluation_report.json"
        _write_jsonl(assignments, built["assignments"])
        _write_json(curves, built["curves"])
        _write_jsonl(predictions, built["predictions"])
        _write_json(report, built["report"])
        manifest = {
            "advisory_only": True,
            "inputs": built["report"]["inputs"],
            "outputs": {
                path.name: sha256_file(path)
                for path in (assignments, curves, predictions, report)
            },
            "production_promotion_allowed": False,
            "schema_version": 1,
            "test10_opened": False,
            "training_allowed": False,
            "unseen_claim": False,
        }
        _write_json(temp / "manifest.json", manifest)
        temp.rename(output)
        default_metrics = built["report"]["official_default_transfer"]["metrics"]
        loo_metrics = built["report"]["leave_one_game_out"]["metrics"]
        print(
            "GTA official splitter: "
            f"default_wrong_cut={default_metrics['wrong_cut']} "
            f"default_true_cut={default_metrics['true_cut']} "
            f"loo_wrong_cut={loo_metrics['wrong_cut']} "
            f"loo_true_cut={loo_metrics['true_cut']} "
            "test10_opened=false",
            flush=True,
        )
        return 0
    except (
        GTASplitterEvaluationError,
        GTASplitterCacheError,
        ReadinessError,
        OSError,
        ValueError,
    ) as exc:
        print(f"ERROR: {exc}", flush=True)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
