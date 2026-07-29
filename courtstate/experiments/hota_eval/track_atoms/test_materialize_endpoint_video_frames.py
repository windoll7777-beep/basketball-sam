from __future__ import annotations

import sys
from pathlib import Path

import materialize_endpoint_video_frames as module
from materialize_endpoint_video_frames import rebound_sample, validate_samples


def test_label_free_samples_are_sorted_and_rebound() -> None:
    samples = [
        {"sample_id": "b", "frame_idx": 2, "frame_path": "old/f2.jpg"},
        {"sample_id": "a", "frame_idx": 1, "frame_path": "old/f1.jpg"},
    ]
    assert [row["sample_id"] for row in validate_samples(samples)] == ["a", "b"]
    rebound = rebound_sample(samples[0], "frames/f2.jpg", "abc", [1280, 720])
    assert rebound["frame_path"] == "frames/f2.jpg"
    assert rebound["frame_sha256"] == "abc"
    assert rebound["frame_size"] == [1280, 720]
    assert samples[0]["frame_path"] == "old/f2.jpg"


def test_private_label_and_conflicting_frame_path_fail_closed() -> None:
    try:
        validate_samples(
            [
                {
                    "sample_id": "a",
                    "frame_idx": 1,
                    "frame_path": "f1.jpg",
                    "label": "same_identity",
                }
            ]
        )
    except ValueError as error:
        assert "private endpoint sample" in str(error)
    else:
        raise AssertionError("private label leak was accepted")
    try:
        validate_samples(
            [
                {"sample_id": "a", "frame_idx": 1, "frame_path": "a.jpg"},
                {"sample_id": "b", "frame_idx": 1, "frame_path": "b.jpg"},
            ]
        )
    except ValueError as error:
        assert "disagree on source frame path" in str(error)
    else:
        raise AssertionError("conflicting frame paths were accepted")


def test_cli_forwards_named_paths_to_materializer() -> None:
    captured = {}
    original = module.materialize
    original_argv = sys.argv

    def fake_materialize(*args):
        captured["args"] = args
        return {"summary": {"samples": 1}}

    try:
        module.materialize = fake_materialize
        sys.argv = [
            "materialize_endpoint_video_frames.py",
            "--video",
            "video.mp4",
            "--samples",
            "samples.jsonl",
            "--dataset-output",
            "dataset",
            "--output-samples",
            "rebound.jsonl",
            "--manifest",
            "manifest.json",
        ]
        assert module.main() == 0
    finally:
        module.materialize = original
        sys.argv = original_argv
    assert captured["args"][:5] == (
        Path("video.mp4"),
        Path("samples.jsonl"),
        Path("dataset"),
        Path("rebound.jsonl"),
        Path("manifest.json"),
    )


if __name__ == "__main__":
    test_label_free_samples_are_sorted_and_rebound()
    test_private_label_and_conflicting_frame_path_fail_closed()
    test_cli_forwards_named_paths_to_materializer()
    print("OK: 3 endpoint video materialization tests passed")
