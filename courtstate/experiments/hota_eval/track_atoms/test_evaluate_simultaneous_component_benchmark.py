from __future__ import annotations

import json
import tempfile
from pathlib import Path

from detect_track_atom_boundaries import sha256_file
from evaluate_simultaneous_component_benchmark import build_report


def write_json(path: Path, payload: object) -> None:
    path.write_text(json.dumps(payload, sort_keys=True) + "\n", encoding="utf-8")


def write_rows(path: Path, rows: list[dict]) -> None:
    path.write_text(
        "".join(json.dumps(row, sort_keys=True) + "\n" for row in rows),
        encoding="utf-8",
    )


def fixture(root: Path, *, competition: str = "CBA") -> dict[str, Path]:
    benchmark = root / "benchmark"
    run = root / "run"
    materialized = run / "materialized"
    benchmark.mkdir()
    materialized.mkdir(parents=True)
    samples = []
    sequences = []
    embeddings = []
    poses = []
    tracks = []
    for sequence_index, direction in enumerate((1.0, 1.0, 0.0)):
        sample_ids = []
        for frame_offset in range(4):
            sample_id = f"sample-{sequence_index}-{frame_offset}"
            frame_idx = sequence_index * 10 + frame_offset
            handle = sequence_index * 100 + frame_offset
            sample = {
                "bbox": [0, 0, 20, 40],
                "detection_score": 0.9,
                "frame_idx": frame_idx,
                "frame_path": f"frames/f{frame_idx:06d}.jpg",
                "frame_sha256": "a" * 64,
                "frame_size": [100, 80],
                "game_id": "cba-test",
                "sample_id": sample_id,
                "source_tracklet_id": handle,
            }
            samples.append(sample)
            sample_ids.append(sample_id)
            tracks.append(
                {
                    "frame_idx": frame_idx,
                    "obj_id": handle,
                    "sample_id": sample_id,
                    "x1": 0,
                    "x2": 20,
                    "y1": 0,
                    "y2": 40,
                }
            )
            poses.append(
                {
                    "frame_idx": frame_idx,
                    "obj_id": handle,
                    "pose": {"keypoints": [None] * 17, "pose_quality": 1.0},
                    "sample_id": sample_id,
                }
            )
            vector = [1.0, 0.0] if direction == 1.0 else [0.0, 1.0]
            embeddings.append(
                {
                    "embedding": [vector],
                    "frame_idx": frame_idx,
                    "quality_score": 1.0,
                    "sample_id": sample_id,
                    "source_tracklet_id": handle,
                    "target_prompt_available": True,
                    "visibility_scores": [1.0],
                }
            )
        sequences.append(
            {
                "frame_count": 4,
                "game_id": "cba-test",
                "sample_ids": sample_ids,
                "sequence_id": f"sequence-{sequence_index}",
                "split": "development_audit",
            }
        )
    pairs = [
        {
            "anchor_frame": None,
            "gold_eligible": False,
            "hard_negative": False,
            "label": "same_identity",
            "left_component_id": "component-a",
            "left_sequence_id": "sequence-0",
            "pair_id": "pair-same",
            "provisional_single_review": True,
            "right_component_id": "component-a",
            "right_sequence_id": "sequence-1",
            "simultaneous_frames": 0,
            "split": "development_audit",
            "training_allowed": False,
        },
        {
            "anchor_frame": 20,
            "gold_eligible": False,
            "hard_negative": True,
            "label": "different_identity",
            "left_component_id": "component-a",
            "left_sequence_id": "sequence-0",
            "pair_id": "pair-different",
            "provisional_single_review": True,
            "right_component_id": "component-b",
            "right_sequence_id": "sequence-2",
            "simultaneous_frames": 4,
            "split": "development_audit",
            "training_allowed": False,
        },
    ]
    paths = {
        "samples": benchmark / "samples.jsonl",
        "tracks": benchmark / "pose_tracks.jsonl",
        "sequences": benchmark / "sequences.jsonl",
        "pairs": benchmark / "private_pairs.jsonl",
        "manifest": benchmark / "manifest.json",
        "materialized_samples": materialized / "samples.jsonl",
        "materialization_manifest": materialized / "manifest.json",
        "poses": run / "poses.jsonl",
        "pose_manifest": run / "pose-manifest.json",
        "embeddings": run / "embeddings.jsonl",
        "kpr_manifest": run / "kpr-manifest.json",
        "output": run / "evaluation.json",
        "benchmark": benchmark,
    }
    write_rows(paths["samples"], samples)
    write_rows(paths["tracks"], tracks)
    write_rows(paths["sequences"], sequences)
    write_rows(paths["pairs"], pairs)
    outputs = {
        "samples.jsonl": sha256_file(paths["samples"]),
        "pose_tracks.jsonl": sha256_file(paths["tracks"]),
        "sequences.jsonl": sha256_file(paths["sequences"]),
        "private_pairs.jsonl": sha256_file(paths["pairs"]),
    }
    write_json(
        paths["manifest"],
        {
            "advisory_only": True,
            "competition": competition,
            "gold_eligible": False,
            "identity_eligible": False,
            "outputs": outputs,
            "production_change_allowed": False,
            "provisional_single_review": True,
            "summary": {"pairs": 2, "samples": 12, "sequences": 3},
            "training_allowed": False,
        },
    )
    rebound = [row | {"frame_sha256": "b" * 64} for row in samples]
    write_rows(paths["materialized_samples"], rebound)
    write_json(
        paths["materialization_manifest"],
        {
            "advisory_only": True,
            "inputs": {
                "samples": {"sha256": sha256_file(paths["samples"])},
                "video": {"sha256": "c" * 64},
            },
            "labels_used": False,
            "output": {
                "samples": {"sha256": sha256_file(paths["materialized_samples"])}
            },
            "summary": {"samples": 12},
            "training_allowed": False,
        },
    )
    write_rows(paths["poses"], poses)
    write_rows(paths["embeddings"], embeddings)
    write_json(
        paths["pose_manifest"],
        {
            "advisory_only": True,
            "cpu_fallback_allowed": False,
            "inputs": {
                "model": {"sha256": "d" * 64},
                "samples": {"sha256": sha256_file(paths["materialized_samples"])},
                "tracks": {"sha256": sha256_file(paths["tracks"])},
            },
            "output": {"sha256": sha256_file(paths["poses"])},
            "summary": {"samples": 12, "written": 12},
            "training_allowed": False,
        },
    )
    write_json(
        paths["kpr_manifest"],
        {
            "advisory_only": True,
            "cpu_fallback_allowed": False,
            "inputs": {
                "checkpoint": {"sha256": "e" * 64},
                "pose": {"sha256": sha256_file(paths["poses"])},
                "samples": {"sha256": sha256_file(paths["materialized_samples"])},
            },
            "output": {"sha256": sha256_file(paths["embeddings"])},
            "summary": {"samples": 12, "written": 12},
            "training_allowed": False,
        },
    )
    return paths


def run(paths: dict[str, Path]) -> dict:
    return build_report(
        benchmark=paths["benchmark"],
        materialized_samples=paths["materialized_samples"],
        materialization_manifest=paths["materialization_manifest"],
        poses=paths["poses"],
        pose_manifest=paths["pose_manifest"],
        embeddings=paths["embeddings"],
        kpr_manifest=paths["kpr_manifest"],
        output=paths["output"],
    )


def test_complete_but_provisional_report_has_no_threshold() -> None:
    with tempfile.TemporaryDirectory() as directory:
        report = run(fixture(Path(directory)))
        assert report["summary"]["hard_negative_rank_auc"] == 1.0
        assert report["summary"]["complete_same_different_separation"] is True
        assert report["summary"]["proposed_threshold"] is None
        assert report["training_allowed"] is False


def test_embedding_tamper_fails_closed() -> None:
    with tempfile.TemporaryDirectory() as directory:
        paths = fixture(Path(directory))
        with paths["embeddings"].open("a", encoding="utf-8") as file:
            file.write("{}\n")
        try:
            run(paths)
        except ValueError as error:
            assert "KPR embeddings checksum mismatch" in str(error)
        else:
            raise AssertionError("tampered embeddings were accepted")


def test_non_cba_benchmark_fails_closed() -> None:
    with tempfile.TemporaryDirectory() as directory:
        paths = fixture(Path(directory), competition="FIBA")
        try:
            run(paths)
        except ValueError as error:
            assert "safe CBA" in str(error)
        else:
            raise AssertionError("non-CBA benchmark was accepted")


def test_private_embedding_field_fails_closed() -> None:
    with tempfile.TemporaryDirectory() as directory:
        paths = fixture(Path(directory))
        rows = [json.loads(line) for line in paths["embeddings"].read_text().splitlines()]
        rows[0]["identity_component_id"] = "leak"
        write_rows(paths["embeddings"], rows)
        manifest = json.loads(paths["kpr_manifest"].read_text())
        manifest["output"]["sha256"] = sha256_file(paths["embeddings"])
        write_json(paths["kpr_manifest"], manifest)
        try:
            run(paths)
        except ValueError as error:
            assert "embedding leaks private fields" in str(error)
        else:
            raise AssertionError("private embedding field was accepted")


if __name__ == "__main__":
    test_complete_but_provisional_report_has_no_threshold()
    test_embedding_tamper_fails_closed()
    test_non_cba_benchmark_fails_closed()
    test_private_embedding_field_fails_closed()
    print("OK: 4 simultaneous-component evaluator tests passed")
