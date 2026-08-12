from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np

from audit_automatic_identity_benchmark_readiness import sha256_file
from materialize_occlusion_clean_appearance_frames import FrameMaterializationError, main


def write_json(path: Path, value: object) -> None:
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.write_text("".join(json.dumps(row, sort_keys=True) + "\n" for row in rows), encoding="utf-8")


def fixture(root: Path) -> Path:
    video = root / "game-a.mp4"
    writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"mp4v"), 5.0, (64, 48))
    assert writer.isOpened()
    for value in (20, 80, 140):
        writer.write(np.full((48, 64, 3), value, dtype=np.uint8))
    writer.release()
    package = root / "requests"
    package.mkdir()
    samples = package / "samples.jsonl"
    requests = package / "appearance_requests.jsonl"
    report = package / "report.json"
    write_jsonl(samples, [{
        "bbox": [4.2, 3.8, 30.1, 40.2], "detection_score": 0.9,
        "frame_idx": 1, "game": "game-a", "sample_id": "sample-a",
        "source_tracklet_id": 7,
    }])
    write_jsonl(requests, [])
    write_json(report, {})
    manifest = package / "manifest.json"
    write_json(manifest, {
        "advisory_only": True,
        "inputs": {"videos": {"game-a": {"path": str(video), "sha256": sha256_file(video)}}},
        "outputs": {"samples.jsonl": sha256_file(samples), "appearance_requests.jsonl": sha256_file(requests), "report.json": sha256_file(report)},
        "production_change_allowed": False, "schema_version": 1,
        "test10_opened": False, "training_allowed": False,
    })
    config = root / "config.json"
    write_json(config, {"request_manifest": {"path": str(manifest), "sha256": sha256_file(manifest)}, "schema_version": 1, "test10_opened": False})
    return config


def test_materializes_checksum_bound_frame_package(tmp_path: Path) -> None:
    config = fixture(tmp_path)
    output = tmp_path / "output"
    assert main(["--config", str(config), "--repo-root", str(tmp_path), "--output", str(output)]) == 0
    sample = json.loads((output / "game-a" / "samples.jsonl").read_text())
    assert sample["bbox"] == [4, 4, 30, 40]
    assert sample["frame_path"] == "frames/f000001.jpg"
    assert sha256_file(output / "game-a" / sample["frame_path"]) == sample["frame_sha256"]
    manifest = json.loads((output / "manifest.json").read_text())
    assert manifest["summary"] == {"per_game": {"game-a": {"samples": 1, "unique_frames": 1}}, "samples": 1, "unique_frames": 1}
    assert manifest["test10_opened"] is False


def test_existing_output_fails_closed(tmp_path: Path) -> None:
    config = fixture(tmp_path)
    output = tmp_path / "output"
    output.mkdir()
    try:
        main(["--config", str(config), "--repo-root", str(tmp_path), "--output", str(output)])
    except FrameMaterializationError as error:
        assert "already exists" in str(error)
    else:
        raise AssertionError("existing output was overwritten")
