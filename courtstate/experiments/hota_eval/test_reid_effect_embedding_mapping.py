"""Tests for the R8 quality-gated embedding mapping contract."""
from __future__ import annotations

import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from attach_reid_embeddings_to_tracklets import attach
from extract_reid_osnet_checkpoint_embeddings import (
    appearance_eligible_keys,
    coverage_stats,
    prepare_rows,
    validate_quality_contract,
)


def t_attach_preserves_unembedded_rows() -> None:
    tracklets = [
        {"frame_idx": 10, "shot_id": 1, "tracklet_id": 7, "obj_id": 7},
        {"frame_idx": 11, "shot_id": 1, "tracklet_id": 7, "obj_id": 7},
    ]
    embeddings = [
        {
            "frame_idx": 10,
            "shot_id": 1,
            "source_tracklet_id": 7,
            "tracklet_key": "1:7",
            "sample_id": "sample",
            "embedding": [0.0, 1.0],
        }
    ]
    output, stats = attach(tracklets, embeddings)
    assert output[0]["embedding"] == [0.0, 1.0]
    assert "embedding" not in output[1]
    assert stats == {"tracklet_rows": 2, "embedded_rows": 1, "unembedded_rows": 1}


def t_attach_rejects_unmapped_embedding() -> None:
    embedding = {
        "frame_idx": 10,
        "shot_id": 1,
        "source_tracklet_id": 8,
        "tracklet_key": "1:8",
        "sample_id": "sample",
        "embedding": [1.0, 0.0],
    }
    try:
        attach([{"frame_idx": 10, "shot_id": 1, "tracklet_id": 7}], [embedding])
    except ValueError as error:
        assert "did not map" in str(error)
    else:
        raise AssertionError("unmapped embedding was accepted")


def t_coverage_uses_inside_player_tracklets_only() -> None:
    tracklets = [
        {"frame_idx": 1, "shot_id": 1, "tracklet_id": 7, "cls": "player", "court_region": "inside"},
        {"frame_idx": 1, "shot_id": 1, "tracklet_id": 8, "cls": "player", "court_region": "inside"},
        {"frame_idx": 1, "shot_id": 1, "tracklet_id": 9, "cls": "player", "court_region": "outside"},
    ]
    prepared = [{"tracklet_key": "1:7"}]
    stats = coverage_stats(tracklets, prepared)
    assert stats["eligible_tracklets"] == 2
    assert stats["covered_tracklets"] == 1
    assert stats["coverage"] == 0.5
    assert stats["missing_tracklet_keys"] == ["1:8"]


def t_r81_eligibility_requires_distinct_inside_observations() -> None:
    tracklets = []
    for frame in range(5):
        tracklets.append(
            {"frame_idx": frame, "shot_id": 1, "tracklet_id": 7, "cls": "player", "court_region": "inside"}
        )
    for frame in range(4):
        tracklets.append(
            {"frame_idx": frame, "shot_id": 1, "tracklet_id": 8, "cls": "player", "court_region": "inside"}
        )
    tracklets.append(
        {"frame_idx": 99, "shot_id": 1, "tracklet_id": 7, "cls": "player", "court_region": "outside"}
    )
    assert appearance_eligible_keys(tracklets, 5) == {"1:7"}
    stats = coverage_stats(tracklets, [{"tracklet_key": "1:7"}], 5)
    assert stats == {
        "eligible_tracklets": 1,
        "covered_tracklets": 1,
        "coverage": 1.0,
        "missing_tracklet_keys": [],
        "min_inside_observations": 5,
    }


def t_r81_invalid_observation_threshold_is_rejected() -> None:
    try:
        appearance_eligible_keys([], 0)
    except ValueError as error:
        assert "positive" in str(error)
    else:
        raise AssertionError("zero-observation eligibility was accepted")


def t_prepare_rows_uses_source_tracklet_id() -> None:
    with tempfile.TemporaryDirectory() as raw_directory:
        directory = Path(raw_directory)
        image = directory / "masked.jpg"
        image.write_bytes(b"test")
        prepared = prepare_rows(
            directory,
            [
                {
                    "sample_id": "sample",
                    "frame_idx": 10,
                    "shot_id": 2,
                    "source_tracklet_id": 7,
                    "positive_group_key": "shot2:tracklet7",
                    "masked_crop_path": "masked.jpg",
                    "appearance_update_allowed": True,
                    "court_region": "inside",
                }
            ],
        )
    assert prepared[0]["tracklet_key"] == "2:7"


def t_prepare_rows_rejects_unknown_court_region() -> None:
    with tempfile.TemporaryDirectory() as raw_directory:
        directory = Path(raw_directory)
        (directory / "masked.jpg").write_bytes(b"test")
        row = {
            "sample_id": "sample",
            "frame_idx": 10,
            "shot_id": 2,
            "source_tracklet_id": 7,
            "positive_group_key": "shot2:tracklet7",
            "masked_crop_path": "masked.jpg",
            "appearance_update_allowed": True,
            "court_region": "unknown",
        }
        try:
            prepare_rows(directory, [row])
        except ValueError as error:
            assert "court_region=inside" in str(error)
        else:
            raise AssertionError("unknown court region was accepted")


def t_quality_contract_rejects_cross_dataset_sample() -> None:
    dataset = [
        {
            "sample_id": "sample",
            "frame_idx": 10,
            "shot_id": 1,
            "source_tracklet_id": 7,
            "positive_group_key": "shot1:tracklet7",
            "masked_crop_path": "masked.jpg",
        }
    ]
    quality = [dataset[0] | {"frame_idx": 11}]
    try:
        validate_quality_contract(dataset, quality)
    except ValueError as error:
        assert "contract mismatch" in str(error)
    else:
        raise AssertionError("cross-dataset quality sample was accepted")


def main() -> int:
    tests = [value for name, value in sorted(globals().items()) if name.startswith("t_") and callable(value)]
    for test in tests:
        try:
            test()
            print(f"[OK] {test.__name__}", flush=True)
        except AssertionError as error:
            print(f"[FAIL] {test.__name__}: {error}", flush=True)
            return 1
    print("all passed", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
