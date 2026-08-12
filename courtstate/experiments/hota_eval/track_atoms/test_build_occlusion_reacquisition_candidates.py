from __future__ import annotations

import json
from pathlib import Path

from audit_automatic_identity_benchmark_readiness import sha256_file
from build_occlusion_reacquisition_candidates import build_game_candidates, main


def row(frame: int, track: int, box: tuple[int, int, int, int]) -> dict:
    return {
        "cls": "player",
        "frame_idx": frame,
        "obj_id": track,
        "shot_id": 1,
        "tracklet_id": track,
        "x1": box[0],
        "y1": box[1],
        "x2": box[2],
        "y2": box[3],
    }


def write_json(path: Path, value: object) -> None:
    path.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.write_text(
        "".join(json.dumps(value, sort_keys=True) + "\n" for value in rows),
        encoding="utf-8",
    )


def fixture_rows() -> list[dict]:
    return [
        row(0, 1, (0, 0, 10, 20)),
        row(1, 1, (0, 0, 10, 20)),
        row(1, 2, (5, 0, 15, 20)),
        row(2, 2, (6, 0, 16, 20)),
        row(3, 3, (20, 0, 30, 20)),
        row(4, 3, (21, 0, 31, 20)),
    ]


def make_config(root: Path) -> Path:
    tracklets = root / "tracklets.jsonl"
    write_jsonl(tracklets, fixture_rows())
    config = root / "config.json"
    write_json(
        config,
        {
            "competition": "CBA",
            "games": [
                {
                    "game": "game-a",
                    "tracklets": {
                        "path": str(tracklets),
                        "sha256": sha256_file(tracklets),
                    },
                }
            ],
            "parameters": {
                "event_window_frames": 0,
                "maximum_gap_frames": 3,
                "minimum_gap_frames": 1,
                "overlap_ioa": 0.25,
            },
            "schema_version": 1,
            "test10_opened": False,
        },
    )
    return config


def test_candidates_include_all_starts_and_no_assignment() -> None:
    events, candidates, summary = build_game_candidates(
        "game-a",
        fixture_rows(),
        overlap_ioa=0.25,
        event_window=0,
        minimum_gap_frames=1,
        maximum_gap_frames=3,
    )
    assert [event["source_tracklet_id"] for event in events] == [1]
    assert events[0]["memory_update_allowed"] is False
    assert [candidate["candidate_kind"] for candidate in candidates] == [
        "no_assignment",
        "existing_track_start",
    ]
    assert candidates[1]["target_tracklet_id"] == 3
    assert all(candidate["identity_decision"] == "pending" for candidate in candidates)
    assert summary["no_assignment_candidates"] == summary["dormant_events"] == 1


def test_main_is_checksum_bound_deterministic_and_no_overwrite(tmp_path: Path) -> None:
    config = make_config(tmp_path)
    first = tmp_path / "out-a"
    second = tmp_path / "out-b"
    base = ["--config", str(config), "--repo-root", str(tmp_path), "--output"]
    assert main(base + [str(first)]) == 0
    assert main(base + [str(second)]) == 0
    manifest = json.loads((first / "manifest.json").read_text())
    assert manifest["test10_opened"] is False
    assert manifest["production_change_allowed"] is False
    for name in (*manifest["outputs"], "manifest.json"):
        assert (first / name).read_bytes() == (second / name).read_bytes()
    assert main(base + [str(first)]) == 2


def test_tampered_tracklets_fail_closed(tmp_path: Path) -> None:
    config = make_config(tmp_path)
    tracklets = tmp_path / "tracklets.jsonl"
    tracklets.write_text(tracklets.read_text() + "\n", encoding="utf-8")
    output = tmp_path / "out"
    assert main(
        [
            "--config",
            str(config),
            "--repo-root",
            str(tmp_path),
            "--output",
            str(output),
        ]
    ) == 2
    assert not output.exists()


def test_rejects_test10_output_path(tmp_path: Path) -> None:
    config = make_config(tmp_path)
    output = tmp_path / "test10-output"
    assert main(
        [
            "--config",
            str(config),
            "--repo-root",
            str(tmp_path),
            "--output",
            str(output),
        ]
    ) == 2
    assert not output.exists()
