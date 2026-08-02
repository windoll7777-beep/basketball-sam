from __future__ import annotations

import json
import tempfile
from pathlib import Path

import cv2
import numpy as np

from build_simultaneous_component_benchmark import build_benchmark
from detect_track_atom_boundaries import sha256_file


def write_json(path: Path, payload: object) -> None:
    path.write_text(json.dumps(payload, sort_keys=True), encoding="utf-8")


def write_rows(path: Path, rows: list[dict]) -> None:
    path.write_text(
        "".join(json.dumps(row, sort_keys=True) + "\n" for row in rows),
        encoding="utf-8",
    )


def fixture(root: Path, *, overlapping: bool = False) -> tuple[Path, Path]:
    frames = root / "frames"
    frames.mkdir()
    for frame_idx in range(8):
        image = np.full((120, 200, 3), 90 + frame_idx, dtype=np.uint8)
        assert cv2.imwrite(str(frames / f"f{frame_idx:06d}.jpg"), image)

    result = root / "components"
    result.mkdir()
    rows = []
    components = []
    for component_index, component_id in enumerate(("component-a", "component-b")):
        component_rows = []
        for frame_idx in range(8):
            x1 = 20 if component_index == 0 or overlapping else 120
            row = {
                "frame_idx": frame_idx,
                "identity_assignment_status": "provisional_reviewed_component",
                "identity_component_id": component_id,
                "identity_eligible": False,
                "score": 0.9,
                "source_root_track_atom_id": f"root-{component_index}",
                "source_team": "A",
                "track_atom_id": component_id,
                "tracklet_key": component_id,
                "training_allowed": False,
                "x1": x1,
                "x2": x1 + 40,
                "y1": 20,
                "y2": 100,
            }
            rows.append(row)
            component_rows.append(row)
        components.append(
            {
                "first_frame": 0,
                "frame_indices": list(range(8)),
                "identity_component_id": component_id,
                "identity_eligible": False,
                "last_frame": 7,
                "observation_count": 8,
                "provisional_single_review": True,
                "root_track_atom_id": f"root-{component_index}",
                "training_allowed": False,
            }
        )
    rows_path = result / "component_tracklets.jsonl"
    report_path = result / "identity_components.json"
    manifest_path = result / "manifest.json"
    write_rows(rows_path, rows)
    summary = {
        "assigned_observations": 16,
        "dropped_observations": 0,
        "provisional_identity_components": 2,
        "total_observations": 16,
        "unknown_observations": 0,
    }
    write_json(
        report_path,
        {
            "advisory_only": True,
            "components": components,
            "gold_eligible": False,
            "identity_eligible": False,
            "production_change_allowed": False,
            "provisional_single_review": True,
            "summary": summary,
            "training_allowed": False,
        },
    )
    write_json(
        manifest_path,
        {
            "advisory_only": True,
            "identity_eligible": False,
            "outputs": {
                "component_tracklets.jsonl": sha256_file(rows_path),
                "identity_components.json": sha256_file(report_path),
            },
            "provisional_single_review": True,
            "summary": summary,
            "training_allowed": False,
        },
    )
    return result, frames


def load_rows(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line]


def test_builds_same_and_simultaneous_hard_negative_pairs() -> None:
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        result, frames = fixture(root)
        output = root / "output"
        manifest = build_benchmark(
            competition="CBA",
            game_id="cba-test",
            component_result=result,
            frames_dir=frames,
            output=output,
        )
        assert manifest["summary"]["labels"] == {
            "different_identity": 1,
            "same_identity": 2,
        }
        assert manifest["summary"]["hard_negative_pairs"] == 1
        assert manifest["training_allowed"] is False
        pairs = load_rows(output / "private_pairs.jsonl")
        different = [row for row in pairs if row["label"] == "different_identity"]
        assert different[0]["hard_negative"] is True
        assert different[0]["simultaneous_frames"] == 8
        for path in (output / "samples.jsonl", output / "sequences.jsonl"):
            text = path.read_text()
            assert "component-a" not in text and "component-b" not in text
            assert '"label"' not in text and "hard_negative" not in text
        samples = load_rows(output / "samples.jsonl")
        tracks = load_rows(output / "pose_tracks.jsonl")
        assert {row["sample_id"] for row in samples} == {
            row["sample_id"] for row in tracks
        }
        assert len({(row["frame_idx"], row["obj_id"]) for row in tracks}) == len(tracks)


def test_overlapping_boxes_are_not_forced_different() -> None:
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        result, frames = fixture(root, overlapping=True)
        try:
            build_benchmark(
                competition="CBA",
                game_id="cba-test",
                component_result=result,
                frames_dir=frames,
                output=root / "output",
            )
        except ValueError as error:
            assert "no simultaneous same-team hard negatives" in str(error)
        else:
            raise AssertionError("overlapping components were forced different")


def test_component_tamper_fails_closed() -> None:
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        result, frames = fixture(root)
        with (result / "component_tracklets.jsonl").open("a", encoding="utf-8") as file:
            file.write("{}\n")
        try:
            build_benchmark(
                competition="CBA",
                game_id="cba-test",
                component_result=result,
                frames_dir=frames,
                output=root / "output",
            )
        except ValueError as error:
            assert "checksum mismatch" in str(error)
        else:
            raise AssertionError("tampered component rows were accepted")


def test_non_cba_fails_closed() -> None:
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        result, frames = fixture(root)
        try:
            build_benchmark(
                competition="FIBA",
                game_id="test",
                component_result=result,
                frames_dir=frames,
                output=root / "output",
            )
        except ValueError as error:
            assert "competition must be CBA" in str(error)
        else:
            raise AssertionError("non-CBA component benchmark was accepted")


def gold_fixture(root: Path) -> tuple[Path, Path]:
    frames = root / "frames"
    frames.mkdir()
    for frame_idx in range(20):
        image = np.full((120, 400, 3), 90 + frame_idx, dtype=np.uint8)
        assert cv2.imwrite(str(frames / f"f{frame_idx:06d}.jpg"), image)

    result = root / "components"
    result.mkdir()
    specs = (
        ("component-a", 20, 20, "1:11"),
        ("component-b", 16, 160, "1:12"),
        ("component-c", 15, 300, "1:13"),
    )
    rows = []
    components = []
    for component_id, frame_count, x1, tracklet_key in specs:
        frame_indices = list(range(frame_count))
        for frame_idx in frame_indices:
            rows.append(
                {
                    "frame_idx": frame_idx,
                    "identity_assignment_status": "gold_reviewed_component",
                    "identity_component_id": component_id,
                    "identity_eligible": False,
                    "review_tier": "independent_dual_review",
                    "score": 0.9,
                    "source_root_track_atom_id": f"root-{component_id}",
                    "source_team": "A",
                    "source_tracklet_key": tracklet_key,
                    "track_atom_id": component_id,
                    "tracklet_key": component_id,
                    "training_allowed": False,
                    "x1": x1,
                    "x2": x1 + 40,
                    "y1": 20,
                    "y2": 100,
                }
            )
        components.append(
            {
                "first_frame": 0,
                "frame_indices": frame_indices,
                "gold_eligible": True,
                "identity_component_id": component_id,
                "identity_eligible": False,
                "last_frame": frame_count - 1,
                "observation_count": frame_count,
                "provisional_single_review": False,
                "review_tier": "independent_dual_review",
                "source_tracklet_keys": [tracklet_key],
                "training_allowed": False,
            }
        )
    rows_path = result / "component_tracklets.jsonl"
    report_path = result / "identity_components.json"
    write_rows(rows_path, rows)
    summary = {
        "assigned_observations": 51,
        "dropped_observations": 0,
        "gold_identity_components": 3,
        "total_observations": 51,
        "unknown_observations": 0,
    }
    write_json(
        report_path,
        {
            "advisory_only": True,
            "components": components,
            "gold_eligible": True,
            "identity_eligible": False,
            "production_change_allowed": False,
            "provisional_single_review": False,
            "review_tier": "independent_dual_review",
            "summary": summary,
            "training_allowed": False,
        },
    )
    write_json(
        result / "manifest.json",
        {
            "advisory_only": True,
            "outputs": {
                "component_tracklets.jsonl": sha256_file(rows_path),
                "identity_components.json": sha256_file(report_path),
            },
            "provisional_single_review": False,
            "review_tier": "independent_dual_review",
            "summary": summary,
            "training_allowed": False,
        },
    )
    return result, frames


def build_gold(
    result: Path, frames: Path, output: Path, **overrides: object
) -> dict:
    kwargs = {
        "competition": "CBA",
        "game_id": "cba-gold-test",
        "component_result": result,
        "frames_dir": frames,
        "output": output,
        "max_samples": 16,
        "min_samples": 8,
        "review_tier": "independent_dual_review",
        "split": "train",
    }
    kwargs.update(overrides)
    return build_benchmark(**kwargs)


def test_gold_tier_builds_8_16_sequences_with_gold_flags() -> None:
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        result, frames = gold_fixture(root)
        output = root / "output"
        manifest = build_gold(result, frames, output)
        assert manifest["summary"]["labels"] == {
            "different_identity": 3,
            "same_identity": 2,
        }
        assert manifest["review_tier"] == "independent_dual_review"
        assert manifest["gold_eligible"] is True
        assert manifest["provisional_single_review"] is False
        assert manifest["identity_eligible"] is False
        assert manifest["training_allowed"] is False
        assert manifest["competition"] == "CBA"
        assert manifest["evaluation_scope"] == "train"
        assert manifest["parameters"]["minimum_samples_per_sequence"] == 8
        assert manifest["parameters"]["max_samples"] == 16
        sequences = {
            row["sequence_id"]: row
            for row in load_rows(output / "sequences.jsonl")
        }
        assert all(
            8 <= row["frame_count"] <= 16 for row in sequences.values()
        )
        assert all(row["split"] == "train" for row in sequences.values())
        pairs = load_rows(output / "private_pairs.jsonl")
        assert all(
            row["review_tier"] == "independent_dual_review"
            and row["gold_eligible"] is True
            and row["provisional_single_review"] is False
            and row["training_allowed"] is False
            and row["split"] == "train"
            for row in pairs
        )
        same_pairs = [row for row in pairs if row["label"] == "same_identity"]
        assert {row["left_component_id"] for row in same_pairs} == {
            "component-a",
            "component-b",
        }
        side_lengths = sorted(
            sequences[row[key]]["frame_count"]
            for row in same_pairs
            for key in ("left_sequence_id", "right_sequence_id")
        )
        assert side_lengths == [8, 8, 10, 10]
        for path in (output / "samples.jsonl", output / "sequences.jsonl"):
            text = path.read_text()
            assert "review_tier" not in text
            assert '"label"' not in text and "hard_negative" not in text


def test_gold_tier_skips_same_pair_below_16_observations() -> None:
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        result, frames = gold_fixture(root)
        output = root / "output"
        build_gold(result, frames, output)
        pairs = load_rows(output / "private_pairs.jsonl")
        same_components = {
            row["left_component_id"]
            for row in pairs
            if row["label"] == "same_identity"
        }
        assert "component-c" not in same_components
        # 15-observation component still serves hard-negative context (8+ rows)
        assert any(
            row["hard_negative"] is True
            and "component-c"
            in (row["left_component_id"], row["right_component_id"])
            for row in pairs
        )


def test_gold_tier_rejects_provisional_components() -> None:
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        result, frames = fixture(root)
        try:
            build_gold(result, frames, root / "output")
        except ValueError as error:
            assert "unsafe flags" in str(error) or "review tier" in str(error)
        else:
            raise AssertionError("provisional components accepted as gold tier")


def test_provisional_tier_rejects_gold_components() -> None:
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        result, frames = gold_fixture(root)
        try:
            build_benchmark(
                competition="CBA",
                game_id="cba-test",
                component_result=result,
                frames_dir=frames,
                output=root / "output",
            )
        except ValueError as error:
            assert "unsafe flags" in str(error)
        else:
            raise AssertionError("gold components accepted as provisional tier")


def test_gold_tier_requires_training_split() -> None:
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        result, frames = gold_fixture(root)
        try:
            build_gold(result, frames, root / "output", split="development_audit")
        except ValueError as error:
            assert "split must be train/tune/test" in str(error)
        else:
            raise AssertionError("gold tier accepted a development_audit split")


def test_gold_tier_requires_8_16_sample_bounds() -> None:
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        result, frames = gold_fixture(root)
        for overrides in ({"min_samples": 4}, {"max_samples": 24}):
            try:
                build_gold(result, frames, root / f"output-{len(overrides)}", **overrides)
            except ValueError as error:
                assert "8-16" in str(error)
            else:
                raise AssertionError(f"gold tier accepted {overrides}")


def test_provisional_split_must_stay_development_audit() -> None:
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        result, frames = fixture(root)
        try:
            build_benchmark(
                competition="CBA",
                game_id="cba-test",
                component_result=result,
                frames_dir=frames,
                output=root / "output",
                split="train",
            )
        except ValueError as error:
            assert "development_audit" in str(error)
        else:
            raise AssertionError("provisional benchmark accepted a training split")


if __name__ == "__main__":
    test_builds_same_and_simultaneous_hard_negative_pairs()
    test_overlapping_boxes_are_not_forced_different()
    test_component_tamper_fails_closed()
    test_non_cba_fails_closed()
    print("OK: 4 simultaneous-component benchmark tests passed")
