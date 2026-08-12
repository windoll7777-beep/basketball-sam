"""Evaluate immediate and delayed motion ranking for occlusion reacquisition.

The evaluator binds the frozen candidate package and development component Gold.
It reports ranking/top-k diagnostics only; no identity merge or production change
is allowed. Unknown Gold endpoints and events without an in-universe same target
remain unavailable rather than being treated as negative evidence.
"""

from __future__ import annotations

import argparse
import collections
import json
import math
import statistics
import sys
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


DEFAULT_CONFIG = Path(__file__).with_name(
    "occlusion_reacquisition_evaluation_config.json"
)


class ReacquisitionEvaluationError(ReadinessError):
    """A reacquisition evaluation binding or record is invalid."""


def _manifest_output(manifest_path: Path, manifest: dict, name: str) -> tuple[Path, str]:
    digest = manifest.get("outputs", {}).get(name)
    if not isinstance(digest, str) or len(digest) != 64:
        raise ReacquisitionEvaluationError(f"candidate manifest does not bind {name}")
    path = (manifest_path.parent / name).resolve()
    _reject_test10(path, f"reacquisition {name}")
    if not path.is_file() or sha256_file(path) != digest:
        raise ReacquisitionEvaluationError(f"candidate output mismatch: {path}")
    return path, digest


def _component_index(rows: list[dict], game: str) -> dict[tuple[int, int, int], str | None]:
    grouped: dict[tuple[int, int, int], set[str | None]] = collections.defaultdict(set)
    for row in rows:
        shot = row.get("shot_id", 0)
        track = row.get("tracklet_id", row.get("obj_id"))
        frame = row.get("frame_idx")
        if not all(isinstance(value, int) and not isinstance(value, bool) for value in (shot, track, frame)):
            raise ReacquisitionEvaluationError(f"{game} Gold row lacks track/frame key")
        value = row.get("identity_component_id")
        grouped[(shot, track, frame)].add(str(value) if value is not None else None)
    if any(len(values) != 1 for values in grouped.values()):
        raise ReacquisitionEvaluationError(f"{game} Gold endpoint membership is ambiguous")
    return {key: next(iter(values)) for key, values in grouped.items()}


def _stable_endpoint_component(
    index: dict[tuple[int, int, int], str | None],
    shot: int,
    track: int,
    frame: int,
    *,
    side: str,
) -> tuple[str | None, int | None]:
    available = sorted(
        (key[2], component)
        for key, component in index.items()
        if key[:2] == (shot, track) and component is not None
    )
    if side == "source":
        selected = [item for item in available if item[0] <= frame]
        return (selected[-1][1], selected[-1][0]) if selected else (None, None)
    if side == "target":
        selected = [item for item in available if item[0] >= frame]
        return (selected[0][1], selected[0][0]) if selected else (None, None)
    raise ReacquisitionEvaluationError(f"unsupported endpoint side: {side}")


def _center_height(row: dict) -> tuple[float, float, float]:
    x1, y1, x2, y2 = (float(row[key]) for key in ("x1", "y1", "x2", "y2"))
    return (x1 + x2) / 2, (y1 + y2) / 2, max(1.0, y2 - y1)


def _fit_velocity(rows: list[dict]) -> tuple[float, float]:
    selected = rows[-5:]
    if len(selected) < 2:
        return 0.0, 0.0
    first = selected[0]
    last = selected[-1]
    elapsed = int(last["frame_idx"]) - int(first["frame_idx"])
    if elapsed <= 0:
        return 0.0, 0.0
    fx, fy, _ = _center_height(first)
    lx, ly, _ = _center_height(last)
    return (lx - fx) / elapsed, (ly - fy) / elapsed


def _motion_score(source: list[dict], target: list[dict], window: int) -> float:
    sx, sy, sh = _center_height(source[-1])
    vx, vy = _fit_velocity(source)
    start = int(source[-1]["frame_idx"])
    selected = target[:window]
    residuals = []
    size_penalties = []
    for row in selected:
        elapsed = int(row["frame_idx"]) - start
        tx, ty, th = _center_height(row)
        residuals.append(math.hypot(tx - (sx + vx * elapsed), ty - (sy + vy * elapsed)) / ((sh + th) / 2))
        size_penalties.append(abs(math.log(th / sh)))
    return statistics.median(residuals) + 0.25 * statistics.median(size_penalties)


def _stable_team(rows: list[dict], minimum_observations: int, minimum_fraction: float) -> str | None:
    labels = [row.get("team") for row in rows if row.get("team") in {"A", "B"}]
    if len(labels) < minimum_observations:
        return None
    counts = collections.Counter(labels)
    label, count = counts.most_common(1)[0]
    return label if count / len(labels) >= minimum_fraction else None


def _metrics(events: list[dict], ranked: dict[str, list[dict]], k: int) -> dict:
    eligible = [event for event in events if event["same_candidate_count"] > 0]
    top1 = 0
    topk = 0
    wrong_top1 = 0
    unknown_top1 = 0
    for event in eligible:
        rows = ranked[event["event_id"]]
        chosen = rows[0] if rows else None
        if chosen is not None and chosen["gold_relation"] == "same_identity":
            top1 += 1
        elif chosen is not None and chosen["gold_relation"] == "different_identity":
            wrong_top1 += 1
        elif chosen is not None:
            unknown_top1 += 1
        if any(row["gold_relation"] == "same_identity" for row in rows[:k]):
            topk += 1
    return {
        "eligible_events_with_same_candidate": len(eligible),
        "top1_same": top1,
        "top1_wrong_different": wrong_top1,
        "top1_unknown_or_outside": unknown_top1,
        f"top{k}_contains_same": topk,
        "top1_accuracy": top1 / len(eligible) if eligible else None,
        f"top{k}_recall": topk / len(eligible) if eligible else None,
    }


def evaluate(config_path: Path, repo_root: Path) -> dict:
    _reject_test10(config_path, "reacquisition evaluation config")
    config = _read_json(config_path, "reacquisition evaluation config")
    if config.get("schema_version") != 1 or config.get("test10_opened") is not False:
        raise ReacquisitionEvaluationError("config must be schema v1 with test10_opened=false")
    candidate_manifest_path, candidate_manifest_sha = _verify_file(
        repo_root, config.get("candidate_manifest"), "reacquisition candidate manifest"
    )
    candidate_manifest = _read_json(candidate_manifest_path, "reacquisition candidate manifest")
    if (
        candidate_manifest.get("advisory_only") is not True
        or candidate_manifest.get("test10_opened") is not False
        or candidate_manifest.get("production_change_allowed") is not False
    ):
        raise ReacquisitionEvaluationError("candidate manifest safety flags mismatch")
    events_path, events_sha = _manifest_output(candidate_manifest_path, candidate_manifest, "occlusion_events.jsonl")
    candidates_path, candidates_sha = _manifest_output(candidate_manifest_path, candidate_manifest, "reacquisition_candidates.jsonl")
    events = _read_jsonl(events_path, "occlusion events")
    candidates = _read_jsonl(candidates_path, "reacquisition candidates")

    gold_config_path, gold_config_sha = _verify_file(repo_root, config.get("gold_config"), "Gold config")
    gold_config = _read_json(gold_config_path, "Gold config")
    if gold_config.get("test10_opened") is not False:
        raise ReacquisitionEvaluationError("Gold config must keep test10 sealed")
    gold_by_game = {entry["game"]: entry for entry in gold_config["gold_games"]}

    connector_manifest_path, connector_manifest_sha = _verify_file(
        repo_root, config.get("connector_gold_manifest"), "connector Gold manifest"
    )
    connector_manifest = _read_json(connector_manifest_path, "connector Gold manifest")
    if (
        connector_manifest.get("review_tier") != "owner_single_review"
        or connector_manifest.get("test10_opened") is not False
        or connector_manifest.get("production_change_allowed") is not False
    ):
        raise ReacquisitionEvaluationError("connector Gold safety flags mismatch")
    reviewed_path, reviewed_sha = _manifest_output(
        connector_manifest_path, connector_manifest, "reviewed_relations.jsonl"
    )
    connector_relations = {}
    for row in _read_jsonl(reviewed_path, "connector reviewed relations"):
        if row.get("evaluation_eligible") is not True:
            continue
        game = row.get("game")
        left = row.get("left_component_id")
        right = row.get("right_component_id")
        label = row.get("label")
        if not all(isinstance(value, str) and value for value in (game, left, right)) or label not in {"same_identity", "different_identity"}:
            raise ReacquisitionEvaluationError("connector reviewed relation is invalid")
        connector_relations[(game, *sorted((left, right)))] = label

    source_manifest_path, source_manifest_sha = _verify_file(
        repo_root, config.get("connector_source_manifest"), "connector source manifest"
    )
    source_manifest = _read_json(source_manifest_path, "connector source manifest")
    if (
        source_manifest.get("candidate_only") is not True
        or source_manifest.get("test10_opened") is not False
        or source_manifest.get("global_candidate_universe_complete") is not False
    ):
        raise ReacquisitionEvaluationError("connector source manifest safety flags mismatch")
    private_path, private_sha = _manifest_output(
        source_manifest_path, source_manifest, "private_manifest.jsonl"
    )
    appearance_scores = {}
    for row in _read_jsonl(private_path, "connector private candidates"):
        game = row.get("game")
        left = row.get("left_component_id")
        right = row.get("right_component_id")
        score = row.get("visual_different_score")
        if not all(isinstance(value, str) and value for value in (game, left, right)) or not isinstance(score, (int, float)):
            raise ReacquisitionEvaluationError("connector private appearance row is invalid")
        appearance_scores[(game, *sorted((left, right)))] = float(score)

    team_policy = config.get("team_policy")
    team_bindings_value = config.get("team_evidence")
    if not isinstance(team_policy, dict) or not isinstance(team_bindings_value, list):
        raise ReacquisitionEvaluationError("team policy/evidence bindings are missing")
    minimum_team_observations = int(team_policy.get("minimum_observations"))
    minimum_team_fraction = float(team_policy.get("minimum_majority_fraction"))
    if minimum_team_observations < 1 or not 0.5 < minimum_team_fraction <= 1:
        raise ReacquisitionEvaluationError("team stability policy is invalid")
    team_by_track = {}
    team_bindings = {}
    for binding in team_bindings_value:
        game = binding.get("game")
        if not isinstance(game, str) or game in team_bindings:
            raise ReacquisitionEvaluationError("team bindings have invalid game set")
        path, digest = _verify_file(repo_root, binding, f"{game} team evidence")
        grouped = collections.defaultdict(list)
        for row in _read_jsonl(path, f"{game} team evidence"):
            grouped[(int(row.get("shot_id", 0)), int(row.get("tracklet_id", row["obj_id"])))].append(row)
        for (shot, track), rows in grouped.items():
            team_by_track[(game, shot, track)] = _stable_team(
                rows, minimum_team_observations, minimum_team_fraction
            )
        team_bindings[game] = {"path": str(path), "sha256": digest}

    tracklet_bindings = candidate_manifest.get("inputs", {}).get("tracklets")
    if not isinstance(tracklet_bindings, dict):
        raise ReacquisitionEvaluationError("candidate manifest has no tracklet bindings")
    tracks: dict[tuple[str, int, int], list[dict]] = {}
    gold_indexes = {}
    gold_bindings = {}
    for game, binding in tracklet_bindings.items():
        track_path, _ = _verify_file(repo_root, binding, f"{game} candidate-bound tracklets")
        grouped: dict[tuple[int, int], list[dict]] = collections.defaultdict(list)
        for row in _read_jsonl(track_path, f"{game} tracklets"):
            grouped[(int(row.get("shot_id", 0)), int(row.get("tracklet_id", row["obj_id"])))].append(row)
        for (shot, track), rows in grouped.items():
            tracks[(game, shot, track)] = sorted(rows, key=lambda row: row["frame_idx"])

        gold_entry = gold_by_game.get(game)
        if gold_entry is None:
            raise ReacquisitionEvaluationError(f"candidate game has no Gold package: {game}")
        manifest_path = (repo_root / gold_entry["package"] / "manifest.json").resolve()
        _reject_test10(manifest_path, f"{game} Gold manifest")
        if sha256_file(manifest_path) != gold_entry["manifest_sha256"]:
            raise ReacquisitionEvaluationError(f"{game} Gold manifest checksum mismatch")
        manifest = _read_json(manifest_path, f"{game} Gold manifest")
        component_path, component_sha = _manifest_output(manifest_path, manifest, "component_tracklets.jsonl")
        gold_indexes[game] = _component_index(_read_jsonl(component_path, f"{game} Gold rows"), game)
        gold_bindings[game] = {"manifest": {"path": str(manifest_path), "sha256": gold_entry["manifest_sha256"]}, "component_tracklets.jsonl": {"path": str(component_path), "sha256": component_sha}}

    event_by_id = {event["event_id"]: dict(event) for event in events}
    candidate_by_event: dict[str, list[dict]] = collections.defaultdict(list)
    windows = config.get("delayed_windows_frames")
    if not isinstance(windows, list) or not windows or any(not isinstance(value, int) or value < 1 for value in windows):
        raise ReacquisitionEvaluationError("delayed_windows_frames are invalid")
    scored = []
    for candidate in candidates:
        event = event_by_id.get(candidate.get("event_id"))
        if event is None:
            raise ReacquisitionEvaluationError("candidate references unknown event")
        if candidate.get("candidate_kind") == "no_assignment":
            continue
        game = event["game"]
        shot = event["shot_id"]
        source_id = event["source_tracklet_id"]
        target_id = candidate["target_tracklet_id"]
        source = tracks[(game, shot, source_id)]
        target = tracks[(game, shot, target_id)]
        source_component, source_gold_frame = _stable_endpoint_component(
            gold_indexes[game], shot, source_id, source[-1]["frame_idx"], side="source"
        )
        target_component, target_gold_frame = _stable_endpoint_component(
            gold_indexes[game], shot, target_id, target[0]["frame_idx"], side="target"
        )
        if source_component is None or target_component is None:
            relation = "unknown_or_outside"
        elif source_component == target_component:
            relation = "same_identity"
        else:
            relation = connector_relations.get(
                (game, *sorted((source_component, target_component))),
                "unknown_or_outside",
            )
        result = {**candidate, "gold_relation": relation, "source_component_id": source_component, "source_gold_frame": source_gold_frame, "target_component_id": target_component, "target_gold_frame": target_gold_frame}
        source_team = team_by_track.get((game, shot, source_id))
        target_team = team_by_track.get((game, shot, target_id))
        result["source_team"] = source_team
        result["target_team"] = target_team
        result["team_relation"] = (
            "unknown"
            if source_team is None or target_team is None
            else "same"
            if source_team == target_team
            else "opposite"
        )
        result["visual_different_score"] = (
            appearance_scores.get((game, *sorted((source_component, target_component))))
            if source_component is not None and target_component is not None
            else None
        )
        result["immediate_motion_score"] = _motion_score(source, target, 1)
        result["delayed_motion_scores"] = {str(window): _motion_score(source, target, window) for window in windows}
        scored.append(result)
        candidate_by_event[event["event_id"]].append(result)

    for event_id, event in event_by_id.items():
        relations = collections.Counter(row["gold_relation"] for row in candidate_by_event[event_id])
        event["same_candidate_count"] = relations["same_identity"]
        event["different_candidate_count"] = relations["different_identity"]
        event["unknown_candidate_count"] = relations["unknown_or_outside"]

    methods = []
    score_fields = [("immediate_motion", lambda row: row["immediate_motion_score"])] + [
        (f"delayed_motion_{window}_observations", lambda row, window=window: row["delayed_motion_scores"][str(window)])
        for window in windows
    ]
    score_fields += [
        (
            f"delayed_motion_{window}_observations_plus_team_order",
            lambda row, window=window: (
                float(row["team_relation"] == "opposite"),
                row["delayed_motion_scores"][str(window)],
            ),
        )
        for window in windows
    ]
    ranked_outputs = []
    for name, score in score_fields:
        ranked = {
            event_id: sorted(rows, key=lambda row: (score(row), row["target_tracklet_id"]))
            for event_id, rows in candidate_by_event.items()
        }
        methods.append({"method": name, **_metrics(list(event_by_id.values()), ranked, 2)})
        for event_id, rows in ranked.items():
            for rank, row in enumerate(rows, 1):
                raw_score = score(row)
                ranked_outputs.append({"event_id": event_id, "game": row["game"], "gold_relation": row["gold_relation"], "method": name, "rank": rank, "score": list(raw_score) if isinstance(raw_score, tuple) else raw_score, "target_tracklet_id": row["target_tracklet_id"], "team_relation": row["team_relation"]})

    appearance_ranked = {
        event_id: sorted(
            (row for row in rows if row["visual_different_score"] is not None),
            key=lambda row: (row["visual_different_score"], row["target_tracklet_id"]),
        )
        for event_id, rows in candidate_by_event.items()
    }
    appearance_result = {
        "method": "frozen_visual_available_subset",
        **_metrics(list(event_by_id.values()), appearance_ranked, 2),
        "available_candidates": sum(len(rows) for rows in appearance_ranked.values()),
        "candidate_universe_complete": False,
        "missing_appearance_is_negative_evidence": False,
    }
    methods.append(appearance_result)
    for event_id, rows in appearance_ranked.items():
        for rank, row in enumerate(rows, 1):
            ranked_outputs.append(
                {
                    "event_id": event_id,
                    "game": row["game"],
                    "gold_relation": row["gold_relation"],
                    "method": appearance_result["method"],
                    "rank": rank,
                    "score": row["visual_different_score"],
                    "target_tracklet_id": row["target_tracklet_id"],
                    "team_relation": row["team_relation"],
                }
            )

    return {
        "advisory_only": True,
        "automatic_identity_decisions": 0,
        "bindings": {
            "candidate_manifest": {"path": str(candidate_manifest_path), "sha256": candidate_manifest_sha},
            "occlusion_events.jsonl": {"path": str(events_path), "sha256": events_sha},
            "reacquisition_candidates.jsonl": {"path": str(candidates_path), "sha256": candidates_sha},
            "gold_config": {"path": str(gold_config_path), "sha256": gold_config_sha},
            "connector_gold_manifest": {"path": str(connector_manifest_path), "sha256": connector_manifest_sha},
            "connector_reviewed_relations.jsonl": {"path": str(reviewed_path), "sha256": reviewed_sha},
            "connector_source_manifest": {"path": str(source_manifest_path), "sha256": source_manifest_sha},
            "connector_private_manifest.jsonl": {"path": str(private_path), "sha256": private_sha},
            "team_evidence": team_bindings,
            "gold_games": gold_bindings,
        },
        "events": list(event_by_id.values()),
        "methods": methods,
        "team_policy": team_policy,
        "no_assignment_available_events": sum(
            any(
                row.get("candidate_kind") == "no_assignment"
                for row in candidates
                if row.get("event_id") == event_id
            )
            for event_id in event_by_id
        ),
        "production_change_allowed": False,
        "ranked": ranked_outputs,
        "schema_version": 1,
        "scored_candidates": scored,
        "test10_opened": False,
        "training_allowed": False,
        "unseen_claim": False,
    }


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    path.write_text("".join(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in rows), encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--repo-root", type=Path, default=Path.cwd())
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        _reject_test10(args.output, "reacquisition evaluation output")
        if args.output.exists():
            raise ReacquisitionEvaluationError(f"output already exists: {args.output}")
        result = evaluate(args.config.resolve(), args.repo_root.resolve())
        args.output.mkdir(parents=True)
        report_path = args.output / "evaluation.json"
        events_path = args.output / "classified_events.jsonl"
        candidates_path = args.output / "scored_candidates.jsonl"
        ranked_path = args.output / "ranked_candidates.jsonl"
        _write_json(report_path, {key: value for key, value in result.items() if key not in {"events", "ranked", "scored_candidates"}})
        _write_jsonl(events_path, result["events"])
        _write_jsonl(candidates_path, result["scored_candidates"])
        _write_jsonl(ranked_path, result["ranked"])
        manifest = {
            "advisory_only": True,
            "inputs": result["bindings"],
            "outputs": {path.name: sha256_file(path) for path in (report_path, events_path, candidates_path, ranked_path)},
            "production_change_allowed": False,
            "schema_version": 1,
            "test10_opened": False,
            "training_allowed": False,
        }
        _write_json(args.output / "manifest.json", manifest)
        print("reacquisition evaluation: " + " ".join(f"{row['method']}={row['top1_same']}/{row['eligible_events_with_same_candidate']}" for row in result["methods"]), flush=True)
        return 0
    except (ReacquisitionEvaluationError, ReadinessError, OSError, TypeError, ValueError, KeyError) as exc:
        print(f"reacquisition evaluation failed closed: {exc}", file=sys.stderr, flush=True)
        return 2


if __name__ == "__main__":
    sys.exit(main())
