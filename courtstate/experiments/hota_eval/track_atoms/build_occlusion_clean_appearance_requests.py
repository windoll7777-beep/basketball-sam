"""Build label-free clean-appearance requests for occlusion reacquisition.

The package does not extract embeddings and never decides identity.  It selects
only observations whose player box has low symmetric IOA with every other
player in the same frame.  Dirty observations are excluded rather than used as
negative evidence, and candidates without clean samples remain pending.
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
    sha256_file,
)


DEFAULT_CONFIG = Path(__file__).with_name("occlusion_clean_appearance_config.json")


class CleanAppearanceError(ReadinessError):
    """A clean-appearance input or contract is invalid."""


def _write_json(path: Path, value: object) -> None:
    path.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    path.write_text(
        "".join(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in rows),
        encoding="utf-8",
    )


def _finite(value: object, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise CleanAppearanceError(f"{name} must be numeric")
    result = float(value)
    if not math.isfinite(result):
        raise CleanAppearanceError(f"{name} must be finite")
    return result


def _track_key(row: dict) -> tuple[int, int]:
    shot = row.get("shot_id", 0)
    track = row.get("tracklet_id", row.get("obj_id"))
    if isinstance(shot, bool) or not isinstance(shot, int):
        raise CleanAppearanceError("invalid shot_id")
    if isinstance(track, bool) or not isinstance(track, int):
        raise CleanAppearanceError("invalid tracklet_id/obj_id")
    return shot, track


def _bbox(row: dict) -> tuple[float, float, float, float]:
    box = tuple(_finite(row.get(key), key) for key in ("x1", "y1", "x2", "y2"))
    if box[2] <= box[0] or box[3] <= box[1]:
        raise CleanAppearanceError("invalid bbox")
    return box


def _ioa(left: tuple[float, ...], right: tuple[float, ...]) -> float:
    width = max(0.0, min(left[2], right[2]) - max(left[0], right[0]))
    height = max(0.0, min(left[3], right[3]) - max(left[1], right[1]))
    intersection = width * height
    left_area = (left[2] - left[0]) * (left[3] - left[1])
    right_area = (right[2] - right[0]) * (right[3] - right[1])
    return max(intersection / left_area, intersection / right_area)


def _sample_id(game: str, shot: int, track: int, frame: int) -> str:
    return f"{game}-shot{shot}-track{track}-f{frame:06d}"


def _verified_candidate_package(repo_root: Path, binding: object) -> tuple[Path, dict]:
    manifest_path, _ = _verify_file(repo_root, binding, "candidate manifest")
    manifest = _read_json(manifest_path, "candidate manifest")
    if (
        manifest.get("schema_version") != 1
        or manifest.get("advisory_only") is not True
        or manifest.get("production_change_allowed") is not False
        or manifest.get("test10_opened") is not False
    ):
        raise CleanAppearanceError("candidate manifest contract mismatch")
    for name in ("occlusion_events.jsonl", "reacquisition_candidates.jsonl"):
        path = manifest_path.parent / name
        if not path.is_file() or sha256_file(path) != (manifest.get("outputs") or {}).get(name):
            raise CleanAppearanceError(f"candidate output checksum mismatch: {name}")
    return manifest_path, manifest


def _select(
    rows: list[dict],
    *,
    reverse: bool,
    observation_window: int,
    maximum_samples: int,
    clean_by_observation: dict[tuple[int, int, int], tuple[bool, float]],
) -> tuple[list[dict], int]:
    ordered = sorted(rows, key=lambda row: row["frame_idx"], reverse=reverse)
    window = ordered[:observation_window]
    selected = []
    dirty = 0
    for row in window:
        shot, track = _track_key(row)
        clean, maximum_ioa = clean_by_observation[(shot, track, row["frame_idx"])]
        if not clean:
            dirty += 1
            continue
        selected.append({"row": row, "maximum_other_player_ioa": maximum_ioa})
        if len(selected) == maximum_samples:
            break
    return selected, dirty


def build_requests(config_path: Path, repo_root: Path) -> dict:
    _reject_test10(config_path, "clean appearance config")
    config = _read_json(config_path, "clean appearance config")
    if config.get("schema_version") != 1 or config.get("test10_opened") is not False:
        raise CleanAppearanceError("config must be schema v1 with test10_opened=false")
    parameters = config.get("parameters")
    if not isinstance(parameters, dict):
        raise CleanAppearanceError("config lacks parameters")
    maximum_samples = int(parameters.get("maximum_samples_per_side", 0))
    source_window = int(parameters.get("source_memory_observation_window", 0))
    target_window = int(parameters.get("target_confirmation_observation_window", 0))
    overlap_threshold = _finite(parameters.get("overlap_ioa_threshold"), "overlap threshold")
    if (
        maximum_samples <= 0
        or source_window < maximum_samples
        or target_window < maximum_samples
        or not 0 <= overlap_threshold <= 1
    ):
        raise CleanAppearanceError("clean appearance parameters are invalid")

    candidate_manifest_path, candidate_manifest = _verified_candidate_package(
        repo_root, config.get("candidate_manifest")
    )
    candidate_dir = candidate_manifest_path.parent
    events = _read_jsonl(candidate_dir / "occlusion_events.jsonl", "occlusion events")
    candidates = _read_jsonl(
        candidate_dir / "reacquisition_candidates.jsonl", "reacquisition candidates"
    )
    event_by_id = {row.get("event_id"): row for row in events}
    if len(event_by_id) != len(events) or None in event_by_id:
        raise CleanAppearanceError("events have duplicate or missing event_id")

    video_bindings = {}
    for entry in config.get("videos", []):
        if not isinstance(entry, dict) or not isinstance(entry.get("game"), str):
            raise CleanAppearanceError("invalid video binding")
        game = entry["game"]
        _reject_test10(game, "clean appearance game")
        if game in video_bindings:
            raise CleanAppearanceError(f"duplicate video binding: {game}")
        path, digest = _verify_file(repo_root, entry, f"{game} video")
        video_bindings[game] = {"path": str(path), "sha256": digest}

    tracklet_bindings = (candidate_manifest.get("inputs") or {}).get("tracklets")
    if not isinstance(tracklet_bindings, dict) or set(tracklet_bindings) != set(video_bindings):
        raise CleanAppearanceError("video games do not exactly match candidate tracklets")

    samples_by_id: dict[str, dict] = {}
    requests = []
    per_game = {}
    candidates_by_game: dict[str, list[dict]] = collections.defaultdict(list)
    for candidate in candidates:
        if candidate.get("candidate_kind") == "existing_track_start":
            candidates_by_game[str(candidate.get("game"))].append(candidate)

    for game in sorted(video_bindings):
        tracklet_path, tracklet_sha = _verify_file(
            repo_root, tracklet_bindings[game], f"{game} candidate tracklets"
        )
        rows = _read_jsonl(tracklet_path, f"{game} tracklets")
        by_track: dict[tuple[int, int], list[dict]] = collections.defaultdict(list)
        by_frame: dict[tuple[int, int], list[dict]] = collections.defaultdict(list)
        for row in rows:
            frame = row.get("frame_idx")
            if isinstance(frame, bool) or not isinstance(frame, int) or frame < 0:
                raise CleanAppearanceError(f"{game} invalid frame_idx")
            shot, track = _track_key(row)
            _bbox(row)
            by_track[(shot, track)].append(row)
            by_frame[(shot, frame)].append(row)

        clean_by_observation = {}
        for (shot, frame), frame_rows in by_frame.items():
            players = [row for row in frame_rows if row.get("cls", "player") == "player"]
            for row in frame_rows:
                _, track = _track_key(row)
                maximum_ioa = max(
                    (_ioa(_bbox(row), _bbox(other)) for other in players if _track_key(other)[1] != track),
                    default=0.0,
                )
                clean_by_observation[(shot, track, frame)] = (
                    row.get("cls", "player") == "player" and maximum_ioa < overlap_threshold,
                    maximum_ioa,
                )

        source_cache = {}
        ready = source_missing = target_missing = 0
        game_requests = candidates_by_game.get(game, [])
        for candidate in game_requests:
            event = event_by_id.get(candidate.get("event_id"))
            if event is None or event.get("game") != game:
                raise CleanAppearanceError("candidate references invalid event")
            shot = int(candidate["shot_id"])
            source_key = (shot, int(event["source_tracklet_id"]))
            target_key = (shot, int(candidate["target_tracklet_id"]))
            if source_key not in by_track or target_key not in by_track:
                raise CleanAppearanceError("candidate references missing track")
            if source_key not in source_cache:
                source_cache[source_key] = _select(
                    by_track[source_key], reverse=True, observation_window=source_window,
                    maximum_samples=maximum_samples, clean_by_observation=clean_by_observation,
                )
            source_selected, source_dirty = source_cache[source_key]
            target_selected, target_dirty = _select(
                by_track[target_key], reverse=False, observation_window=target_window,
                maximum_samples=maximum_samples, clean_by_observation=clean_by_observation,
            )

            def register(selected: list[dict], track_key: tuple[int, int]) -> list[str]:
                ids = []
                for item in selected:
                    row = item["row"]
                    sample_id = _sample_id(game, track_key[0], track_key[1], row["frame_idx"])
                    sample = {
                        "bbox": list(_bbox(row)),
                        "clean_overlap_policy": "all_other_player_symmetric_ioa_below_threshold",
                        "detection_score": float(row.get("score", 1.0)),
                        "frame_idx": row["frame_idx"],
                        "game": game,
                        "maximum_other_player_ioa": item["maximum_other_player_ioa"],
                        "sample_id": sample_id,
                        "shot_id": track_key[0],
                        "source_tracklet_id": track_key[1],
                        "video_sha256": video_bindings[game]["sha256"],
                    }
                    if sample_id in samples_by_id and samples_by_id[sample_id] != sample:
                        raise CleanAppearanceError(f"conflicting sample: {sample_id}")
                    samples_by_id[sample_id] = sample
                    ids.append(sample_id)
                return ids

            source_ids = register(source_selected, source_key)
            target_ids = register(target_selected, target_key)
            if not source_ids:
                source_missing += 1
            if not target_ids:
                target_missing += 1
            if source_ids and target_ids:
                ready += 1
            requests.append(
                {
                    "appearance_decision": "pending",
                    "candidate_kind": "existing_track_start",
                    "event_id": candidate["event_id"],
                    "game": game,
                    "identity_decision": "pending",
                    "memory_update_allowed_during_occlusion": False,
                    "request_ready": bool(source_ids and target_ids),
                    "source_dirty_observations_skipped": source_dirty,
                    "source_sample_ids": source_ids,
                    "target_dirty_observations_skipped": target_dirty,
                    "target_sample_ids": target_ids,
                    "target_tracklet_id": target_key[1],
                }
            )
        per_game[game] = {
            "real_candidates": len(game_requests),
            "requests_ready": ready,
            "source_missing_clean": source_missing,
            "target_missing_clean": target_missing,
        }

    return {
        "candidate_manifest": {"path": str(candidate_manifest_path), "sha256": sha256_file(candidate_manifest_path)},
        "config": config,
        "per_game": per_game,
        "requests": sorted(requests, key=lambda row: (row["game"], row["event_id"], row["target_tracklet_id"])),
        "samples": [samples_by_id[key] for key in sorted(samples_by_id)],
        "tracklets": {game: tracklet_bindings[game] for game in sorted(tracklet_bindings)},
        "videos": video_bindings,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--repo-root", type=Path, default=Path.cwd())
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    package = build_requests(args.config.resolve(), args.repo_root.resolve())
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    samples_path = output / "samples.jsonl"
    requests_path = output / "appearance_requests.jsonl"
    _write_jsonl(samples_path, package["samples"])
    _write_jsonl(requests_path, package["requests"])
    summary = {
        "appearance_requests": len(package["requests"]),
        "automatic_identity_decisions": 0,
        "per_game": package["per_game"],
        "requests_ready": sum(row["request_ready"] for row in package["requests"]),
        "samples": len(package["samples"]),
    }
    report_path = output / "report.json"
    _write_json(report_path, summary)
    manifest = {
        "advisory_only": True,
        "inputs": {
            "candidate_manifest": package["candidate_manifest"],
            "config": {"path": str(args.config.resolve()), "sha256": sha256_file(args.config.resolve())},
            "tracklets": package["tracklets"],
            "videos": package["videos"],
        },
        "outputs": {
            "appearance_requests.jsonl": sha256_file(requests_path),
            "report.json": sha256_file(report_path),
            "samples.jsonl": sha256_file(samples_path),
        },
        "production_change_allowed": False,
        "schema_version": 1,
        "test10_opened": False,
        "training_allowed": False,
    }
    _write_json(output / "manifest.json", manifest)
    print(json.dumps(summary, ensure_ascii=False, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
