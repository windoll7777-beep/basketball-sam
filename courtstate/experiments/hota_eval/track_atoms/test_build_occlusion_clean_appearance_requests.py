from __future__ import annotations

import json
from pathlib import Path

from audit_automatic_identity_benchmark_readiness import sha256_file
from build_occlusion_clean_appearance_requests import CleanAppearanceError, build_requests, main


def write_json(path: Path, value: object) -> None:
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.write_text("".join(json.dumps(row, sort_keys=True) + "\n" for row in rows), encoding="utf-8")


def track(frame: int, track_id: int, x1: int, x2: int) -> dict:
    return {
        "cls": "player", "frame_idx": frame, "shot_id": 1,
        "tracklet_id": track_id, "x1": x1, "y1": 0, "x2": x2, "y2": 20,
    }


def fixture(root: Path) -> Path:
    tracklets = root / "tracklets.jsonl"
    write_jsonl(
        tracklets,
        [
            track(0, 1, 0, 10),
            track(1, 1, 0, 10),
            track(1, 2, 5, 15),
            track(2, 2, 5, 15),
            track(3, 3, 20, 30),
            track(4, 3, 21, 31),
        ],
    )
    package = root / "candidates"
    package.mkdir()
    events = package / "occlusion_events.jsonl"
    candidates = package / "reacquisition_candidates.jsonl"
    report = package / "report.json"
    write_jsonl(
        events,
        [{"event_id": "game-a:shot1:track1:end1", "game": "game-a", "shot_id": 1,
          "source_tracklet_id": 1, "identity_decision": "pending", "memory_update_allowed": False}],
    )
    write_jsonl(
        candidates,
        [
            {"candidate_kind": "no_assignment", "event_id": "game-a:shot1:track1:end1",
             "game": "game-a", "shot_id": 1, "target_tracklet_id": None},
            {"candidate_kind": "existing_track_start", "event_id": "game-a:shot1:track1:end1",
             "game": "game-a", "shot_id": 1, "target_tracklet_id": 3},
        ],
    )
    write_json(report, {})
    candidate_manifest = package / "manifest.json"
    write_json(
        candidate_manifest,
        {
            "advisory_only": True,
            "inputs": {"tracklets": {"game-a": {"path": str(tracklets), "sha256": sha256_file(tracklets)}}},
            "outputs": {
                "occlusion_events.jsonl": sha256_file(events),
                "reacquisition_candidates.jsonl": sha256_file(candidates),
                "report.json": sha256_file(report),
            },
            "production_change_allowed": False,
            "schema_version": 1,
            "test10_opened": False,
        },
    )
    video = root / "game-a.mp4"
    video.write_bytes(b"bound-video")
    config = root / "config.json"
    write_json(
        config,
        {
            "candidate_manifest": {"path": str(candidate_manifest), "sha256": sha256_file(candidate_manifest)},
            "parameters": {"maximum_samples_per_side": 2, "source_memory_observation_window": 2,
                           "target_confirmation_observation_window": 2,
                           "overlap_ioa_threshold": 0.15},
            "schema_version": 1,
            "test10_opened": False,
            "videos": [{"game": "game-a", "path": str(video), "sha256": sha256_file(video)}],
        },
    )
    return config


def test_dirty_source_is_skipped_without_forcing_identity(tmp_path: Path) -> None:
    result = build_requests(fixture(tmp_path), tmp_path)
    assert len(result["requests"]) == 1
    request = result["requests"][0]
    assert request["source_dirty_observations_skipped"] == 1
    assert request["source_sample_ids"] == ["game-a-shot1-track1-f000000"]
    assert request["target_sample_ids"] == [
        "game-a-shot1-track3-f000003", "game-a-shot1-track3-f000004"
    ]
    assert request["request_ready"] is True
    assert request["identity_decision"] == request["appearance_decision"] == "pending"
    assert request["memory_update_allowed_during_occlusion"] is False


def test_main_is_deterministic_and_manifest_bound(tmp_path: Path) -> None:
    config = fixture(tmp_path)
    first, second = tmp_path / "first", tmp_path / "second"
    assert main(["--config", str(config), "--repo-root", str(tmp_path), "--output", str(first)]) == 0
    assert main(["--config", str(config), "--repo-root", str(tmp_path), "--output", str(second)]) == 0
    for name in ("samples.jsonl", "appearance_requests.jsonl", "report.json"):
        assert (first / name).read_bytes() == (second / name).read_bytes()
    manifest = json.loads((first / "manifest.json").read_text())
    assert manifest["test10_opened"] is False
    assert manifest["production_change_allowed"] is False
    assert json.loads((first / "report.json").read_text())["automatic_identity_decisions"] == 0


def test_tampered_candidate_package_fails_closed(tmp_path: Path) -> None:
    config = fixture(tmp_path)
    candidate_path = tmp_path / "candidates" / "reacquisition_candidates.jsonl"
    candidate_path.write_text(candidate_path.read_text() + "{}\n", encoding="utf-8")
    try:
        build_requests(config, tmp_path)
    except CleanAppearanceError as error:
        assert "checksum mismatch" in str(error)
    else:
        raise AssertionError("tampered candidate package was accepted")
