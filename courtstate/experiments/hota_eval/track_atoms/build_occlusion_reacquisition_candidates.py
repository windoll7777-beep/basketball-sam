"""Build advisory overlap-associated dormant/reacquisition candidates.

This stage does not decide identity.  It materializes track endings near crowded
frames and every later track start in the configured gap window, plus an
explicit no-assignment hypothesis.  Gold labels and model scores are not used
to create the candidate universe.  Test10 is rejected by contract.
"""

from __future__ import annotations

import argparse
import collections
import json
import math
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
    "occlusion_reacquisition_benchmark_config.json"
)


class OcclusionCandidateError(ReadinessError):
    """An occlusion candidate input or contract is invalid."""


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    path.write_text(
        "".join(
            json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in rows
        ),
        encoding="utf-8",
    )


def _finite(value: object, description: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise OcclusionCandidateError(f"{description} must be numeric")
    result = float(value)
    if not math.isfinite(result):
        raise OcclusionCandidateError(f"{description} must be finite")
    return result


def _track_key(row: dict) -> tuple[int, int]:
    shot = row.get("shot_id", 0)
    track = row.get("tracklet_id", row.get("obj_id"))
    if isinstance(shot, bool) or not isinstance(shot, int):
        raise OcclusionCandidateError("tracklet row has invalid shot_id")
    if isinstance(track, bool) or not isinstance(track, int):
        raise OcclusionCandidateError("tracklet row has no integer tracklet_id/obj_id")
    return shot, track


def _bbox(row: dict) -> tuple[float, float, float, float]:
    values = tuple(_finite(row.get(key), f"tracklet {key}") for key in ("x1", "y1", "x2", "y2"))
    if values[2] <= values[0] or values[3] <= values[1]:
        raise OcclusionCandidateError("tracklet row has invalid bbox")
    return values


def _ioa(left: tuple[float, ...], right: tuple[float, ...]) -> float:
    width = max(0.0, min(left[2], right[2]) - max(left[0], right[0]))
    height = max(0.0, min(left[3], right[3]) - max(left[1], right[1]))
    intersection = width * height
    left_area = (left[2] - left[0]) * (left[3] - left[1])
    right_area = (right[2] - right[0]) * (right[3] - right[1])
    return max(intersection / left_area, intersection / right_area)


def _near(frame: int, crowded: set[int], window: int) -> bool:
    return any(frame + offset in crowded for offset in range(-window, window + 1))


def _validate_rows(rows: list[dict], game: str) -> None:
    seen: set[tuple[int, int, int]] = set()
    for row in rows:
        frame = row.get("frame_idx")
        if isinstance(frame, bool) or not isinstance(frame, int) or frame < 0:
            raise OcclusionCandidateError(f"{game} tracklet row has invalid frame_idx")
        shot, track = _track_key(row)
        key = shot, track, frame
        if key in seen:
            raise OcclusionCandidateError(f"{game} duplicate track observation: {key}")
        seen.add(key)
        _bbox(row)


def build_game_candidates(
    game: str,
    rows: list[dict],
    *,
    overlap_ioa: float,
    event_window: int,
    minimum_gap_frames: int,
    maximum_gap_frames: int,
) -> tuple[list[dict], list[dict], dict]:
    _validate_rows(rows, game)
    by_frame: dict[tuple[int, int], list[dict]] = collections.defaultdict(list)
    by_track: dict[tuple[int, int], list[dict]] = collections.defaultdict(list)
    for row in rows:
        shot, track = _track_key(row)
        by_frame[(shot, row["frame_idx"])].append(row)
        by_track[(shot, track)].append(row)

    crowded: dict[int, set[int]] = collections.defaultdict(set)
    for (shot, frame), frame_rows in by_frame.items():
        players = [row for row in frame_rows if row.get("cls", "player") == "player"]
        for index, left in enumerate(players):
            for right in players[index + 1 :]:
                if _ioa(_bbox(left), _bbox(right)) >= overlap_ioa:
                    crowded[shot].add(frame)

    shot_bounds: dict[int, tuple[int, int]] = {}
    for shot, frame in by_frame:
        low, high = shot_bounds.get(shot, (frame, frame))
        shot_bounds[shot] = min(low, frame), max(high, frame)

    summaries = []
    for (shot, track), track_rows in sorted(by_track.items()):
        ordered = sorted(track_rows, key=lambda row: row["frame_idx"])
        summaries.append(
            {
                "end_bbox": list(_bbox(ordered[-1])),
                "end_frame": ordered[-1]["frame_idx"],
                "shot_id": shot,
                "start_bbox": list(_bbox(ordered[0])),
                "start_frame": ordered[0]["frame_idx"],
                "tracklet_id": track,
            }
        )

    events: list[dict] = []
    candidates: list[dict] = []
    for source in summaries:
        shot = source["shot_id"]
        if source["end_frame"] >= shot_bounds[shot][1]:
            continue
        if not _near(source["end_frame"], crowded[shot], event_window):
            continue
        event_id = (
            f"{game}:shot{shot}:track{source['tracklet_id']}:end{source['end_frame']}"
        )
        event_candidates = [
            target
            for target in summaries
            if target["shot_id"] == shot
            and target["tracklet_id"] != source["tracklet_id"]
            and minimum_gap_frames
            <= target["start_frame"] - source["end_frame"]
            <= maximum_gap_frames
        ]
        events.append(
            {
                "candidate_count": len(event_candidates) + 1,
                "crowding_evidence": "same_class_bbox_symmetric_ioa",
                "event_id": event_id,
                "frame_idx": source["end_frame"],
                "game": game,
                "identity_decision": "pending",
                "memory_update_allowed": False,
                "shot_id": shot,
                "source_tracklet_id": source["tracklet_id"],
                "state": "dormant",
            }
        )
        candidates.append(
            {
                "candidate_kind": "no_assignment",
                "event_id": event_id,
                "game": game,
                "identity_decision": "pending",
                "rank_input": None,
                "shot_id": shot,
                "target_tracklet_id": None,
            }
        )
        for target in sorted(
            event_candidates,
            key=lambda row: (row["start_frame"], row["tracklet_id"]),
        ):
            candidates.append(
                {
                    "candidate_kind": "existing_track_start",
                    "event_id": event_id,
                    "game": game,
                    "gap_frames": target["start_frame"] - source["end_frame"],
                    "identity_decision": "pending",
                    "rank_input": None,
                    "shot_id": shot,
                    "source_end_bbox": source["end_bbox"],
                    "target_start_bbox": target["start_bbox"],
                    "target_start_frame": target["start_frame"],
                    "target_tracklet_id": target["tracklet_id"],
                }
            )
    return events, candidates, {
        "candidates": len(candidates),
        "crowded_frames": sum(len(value) for value in crowded.values()),
        "dormant_events": len(events),
        "no_assignment_candidates": len(events),
        "rows": len(rows),
        "tracklets": len(summaries),
    }


def build_candidates(config_path: Path, repo_root: Path) -> dict:
    _reject_test10(config_path, "occlusion reacquisition config")
    config = _read_json(config_path, "occlusion reacquisition config")
    if (
        config.get("schema_version") != 1
        or config.get("competition") != "CBA"
        or config.get("test10_opened") is not False
    ):
        raise OcclusionCandidateError(
            "config must be schema v1 CBA with test10_opened=false"
        )
    parameters = config.get("parameters")
    games = config.get("games")
    if not isinstance(parameters, dict) or not isinstance(games, list) or not games:
        raise OcclusionCandidateError("config lacks parameters or games")
    overlap_ioa = _finite(parameters.get("overlap_ioa"), "overlap_ioa")
    event_window = int(parameters.get("event_window_frames"))
    minimum_gap = int(parameters.get("minimum_gap_frames"))
    maximum_gap = int(parameters.get("maximum_gap_frames"))
    if not 0 < overlap_ioa <= 1 or min(event_window, minimum_gap) < 0 or maximum_gap < minimum_gap:
        raise OcclusionCandidateError("occlusion candidate parameters are invalid")

    all_events: list[dict] = []
    all_candidates: list[dict] = []
    summaries = {}
    bindings = {}
    seen_games = set()
    for entry in games:
        if not isinstance(entry, dict):
            raise OcclusionCandidateError("game binding must be an object")
        game = entry.get("game")
        if not isinstance(game, str) or not game or game in seen_games:
            raise OcclusionCandidateError("game bindings must have unique names")
        _reject_test10(game, "occlusion game")
        seen_games.add(game)
        path, digest = _verify_file(repo_root, entry.get("tracklets"), f"{game} tracklets")
        events, candidates, summary = build_game_candidates(
            game,
            _read_jsonl(path, f"{game} tracklets"),
            overlap_ioa=overlap_ioa,
            event_window=event_window,
            minimum_gap_frames=minimum_gap,
            maximum_gap_frames=maximum_gap,
        )
        all_events.extend(events)
        all_candidates.extend(candidates)
        summaries[game] = summary
        bindings[game] = {"path": str(path), "sha256": digest}
    return {
        "bindings": bindings,
        "candidates": all_candidates,
        "config": config,
        "events": all_events,
        "per_game": summaries,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--repo-root", type=Path, default=Path.cwd())
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        _reject_test10(args.output, "occlusion reacquisition output")
        if args.output.exists():
            raise OcclusionCandidateError(f"output already exists: {args.output}")
        built = build_candidates(args.config.resolve(), args.repo_root.resolve())
        args.output.mkdir(parents=True)
        events_path = args.output / "occlusion_events.jsonl"
        candidates_path = args.output / "reacquisition_candidates.jsonl"
        _write_jsonl(events_path, built["events"])
        _write_jsonl(candidates_path, built["candidates"])
        report_path = args.output / "report.json"
        _write_json(
            report_path,
            {
                "advisory_only": True,
                "candidate_only": True,
                "candidate_universe_rule": (
                    "same-shot track ends near same-class bbox overlap to every later "
                    "track start in the frozen gap window plus no_assignment"
                ),
                "identity_decisions_made": 0,
                "parameters": built["config"]["parameters"],
                "per_game": built["per_game"],
                "production_change_allowed": False,
                "schema_version": 1,
                "test10_opened": False,
                "training_allowed": False,
            },
        )
        manifest = {
            "advisory_only": True,
            "inputs": {
                "config": {
                    "path": str(args.config.resolve()),
                    "sha256": sha256_file(args.config.resolve()),
                },
                "tracklets": built["bindings"],
            },
            "outputs": {
                events_path.name: sha256_file(events_path),
                candidates_path.name: sha256_file(candidates_path),
                report_path.name: sha256_file(report_path),
            },
            "production_change_allowed": False,
            "schema_version": 1,
            "test10_opened": False,
            "training_allowed": False,
        }
        _write_json(args.output / "manifest.json", manifest)
        print(
            f"occlusion candidates: events={len(built['events'])} "
            f"candidates={len(built['candidates'])} identity_decisions=0",
            flush=True,
        )
        return 0
    except (OcclusionCandidateError, ReadinessError, OSError, TypeError, ValueError) as exc:
        print(f"occlusion candidate build failed closed: {exc}", file=sys.stderr, flush=True)
        return 2


if __name__ == "__main__":
    sys.exit(main())
