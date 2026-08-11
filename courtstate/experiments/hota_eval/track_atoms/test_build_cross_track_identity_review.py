from __future__ import annotations

import hashlib
import json
import tempfile
from pathlib import Path

import cv2
import numpy as np

from build_cross_track_identity_review import (
    ReviewBuildError,
    _component_meta,
    _hard_negatives,
    build_review_package,
)
from detect_track_atom_boundaries import sha256_file


def _write_json(path: Path, value: object) -> None:
    path.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    path.write_text(
        "".join(json.dumps(row, sort_keys=True) + "\n" for row in rows),
        encoding="utf-8",
    )


def _binding(path: Path, root: Path) -> dict:
    return {"path": str(path.relative_to(root)), "sha256": sha256_file(path)}


def _component_row(component: str, raw: str, frame: int, team_obj: int) -> dict:
    return {
        "frame_idx": frame,
        "identity_component_id": component,
        "shot_id": 0,
        "source_tracklet_key": raw,
        "tracklet_id": team_obj,
        "x1": 30 + team_obj * 8,
        "x2": 80 + team_obj * 8,
        "y1": 20,
        "y2": 130,
    }


def _fixture(root: Path, *, sealed_game: bool = False) -> Path:
    game = "test10" if sealed_game else "fixture-game"
    gold = root / "gold"
    sim = root / "sim"
    gold.mkdir()
    sim.mkdir()
    (sim / "frames").mkdir()

    components = {
        "component-a": ("0:1", [1, 2], 1, "A"),
        "component-b": ("0:2", [4, 5], 2, "A"),
        "component-c": ("0:3", [2, 3], 15, "B"),
    }
    gold_rows = []
    team_rows = []
    for component, (raw, frames, obj_id, team) in components.items():
        for frame in frames:
            gold_rows.append(_component_row(component, raw, frame, obj_id))
            team_rows.append(
                {
                    "frame_idx": frame,
                    "shot_id": 0,
                    "team": team,
                    "tracklet_id": obj_id,
                }
            )
    _write_jsonl(gold / "component_tracklets.jsonl", gold_rows)
    _write_json(
        gold / "identity_components.json",
        {
            "components": [
                {"identity_component_id": component} for component in components
            ]
        },
    )
    gold_manifest = {
        "outputs": {
            "component_tracklets.jsonl": sha256_file(
                gold / "component_tracklets.jsonl"
            ),
            "identity_components.json": sha256_file(
                gold / "identity_components.json"
            ),
        },
        "review_tier": "independent_dual_review",
        "schema_version": 1,
    }
    _write_json(gold / "manifest.json", gold_manifest)

    for frame in range(1, 6):
        image = np.full((160, 220, 3), 35 + frame * 12, dtype=np.uint8)
        assert cv2.imwrite(str(sim / "frames" / f"f{frame:06d}.jpg"), image)
    samples = []
    features = []
    sequences = []
    sequence_by_component = {}
    for component_index, (component, (_, frames, obj_id, team)) in enumerate(
        components.items(), 1
    ):
        sample_ids = []
        for sample_index in range(4):
            frame = frames[sample_index % len(frames)]
            sample_id = f"sample-{component_index}-{sample_index}"
            sample_ids.append(sample_id)
            frame_path = sim / "frames" / f"f{frame:06d}.jpg"
            samples.append(
                {
                    "bbox": [30 + obj_id * 8, 20, 80 + obj_id * 8, 130],
                    "frame_idx": frame,
                    "frame_path": f"frames/f{frame:06d}.jpg",
                    "frame_sha256": sha256_file(frame_path),
                    "sample_id": sample_id,
                }
            )
            features.append(
                {
                    "sample_id": sample_id,
                    "shoe_lab": [
                        20.0 + component_index * 10,
                        30.0 + sample_index,
                        40.0,
                    ],
                }
            )
        sequence_id = f"sequence-{component_index}"
        sequence_by_component[component] = sequence_id
        sequences.append({"sample_ids": sample_ids, "sequence_id": sequence_id})
    private_pairs = [
        {
            "label": "same_identity",
            "left_component_id": component,
            "left_sequence_id": sequence_by_component[component],
            "observed_team": team,
            "right_component_id": component,
            "right_sequence_id": sequence_by_component[component],
        }
        for component, (_, _, _, team) in components.items()
    ]
    private_pairs.append(
        {
            "label": "different_identity",
            "left_component_id": "component-a",
            "left_sequence_id": sequence_by_component["component-a"],
            "observed_team": None,
            "right_component_id": "component-c",
            "right_sequence_id": sequence_by_component["component-c"],
        }
    )
    _write_jsonl(sim / "samples.jsonl", samples)
    _write_jsonl(sim / "sequences.jsonl", sequences)
    _write_jsonl(sim / "private_pairs.jsonl", private_pairs)
    sim_manifest = {
        "outputs": {
            name: sha256_file(sim / name)
            for name in ("samples.jsonl", "sequences.jsonl", "private_pairs.jsonl")
        },
        "schema_version": 1,
    }
    _write_json(sim / "manifest.json", sim_manifest)

    features_path = root / "features.jsonl"
    team_path = root / "team.jsonl"
    model_path = root / "model.json"
    _write_jsonl(features_path, features)
    _write_jsonl(team_path, team_rows)
    _write_json(
        model_path,
        {
            "config": {"features": ["d_shoe"]},
            "model": {"coef": [1.0], "intercept": 0.0, "mu": [10.0], "sd": [5.0]},
        },
    )
    gold_config_path = root / "gold-config.json"
    _write_json(
        gold_config_path,
        {
            "gold_games": [
                {
                    "game": game,
                    "manifest_sha256": sha256_file(gold / "manifest.json"),
                    "package": str(gold.relative_to(root)),
                }
            ],
            "schema_version": 1,
            "test10_opened": False,
        },
    )
    config_path = root / "config.json"
    _write_json(
        config_path,
        {
            "games": [
                {
                    "deterministic_features": _binding(features_path, root),
                    "game": game,
                    "simultaneous_manifest": _binding(sim / "manifest.json", root),
                    "team_evidence": _binding(team_path, root),
                }
            ],
            "gold_config": _binding(gold_config_path, root),
            "parameters": {
                "context_samples_per_side": 2,
                "minimum_feature_samples": 4,
                "team_minimum_posterior": 0.75,
            },
            "schema_version": 1,
            "selection_model": _binding(model_path, root),
            "test10_opened": False,
        },
    )
    return config_path


def test_review_package_is_complete_within_scope_blind_and_reviewer_specific() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        config = _fixture(root)
        package_a = root / "package-a"
        package_b = root / "package-b"
        manifest_a = build_review_package(
            config_path=config,
            repo_root=root,
            output=package_a,
            reviewer="reviewer_a",
        )
        manifest_b = build_review_package(
            config_path=config,
            repo_root=root,
            output=package_b,
            reviewer="reviewer_b",
        )
        assert manifest_a["review_cases"] == 2
        assert manifest_a["summary"]["derived_same_frame_hard_negatives"] == 1
        assert manifest_a["summary"]["known_team_relation"] == {
            "opposite": 1,
            "same": 1,
        }
        assert manifest_a["candidate_universe_complete_within_frozen_feature_scope"]
        assert manifest_a["global_candidate_universe_complete"] is False
        assert manifest_a["binding_sha256"] == manifest_b["binding_sha256"]
        assert (package_a / "review_items.json").read_bytes() == (
            package_b / "review_items.json"
        ).read_bytes()
        assert (package_a / "private_manifest.jsonl").read_bytes() == (
            package_b / "private_manifest.jsonl"
        ).read_bytes()
        assert (package_a / "index.html").read_bytes() != (
            package_b / "index.html"
        ).read_bytes()

        page = (package_a / "index.html").read_text(encoding="utf-8")
        public = (package_a / "review_items.json").read_text(encoding="utf-8")
        private = (package_a / "private_manifest.jsonl").read_text(encoding="utf-8")
        for secret in (
            "component-a",
            "fixture-game",
            "visual_different_score",
            "team_posterior",
            "source_frame_idx",
        ):
            assert secret not in page
            assert secret not in public
        assert "component-a" in private
        assert "visual_different_score" in private
        assert "reviewer_a" in page and "reviewer_b" not in page


def test_tampered_bound_input_fails_before_output() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        config = _fixture(root)
        (root / "features.jsonl").write_text("{}\n", encoding="utf-8")
        output = root / "package"
        try:
            build_review_package(
                config_path=config,
                repo_root=root,
                output=output,
                reviewer="reviewer_a",
            )
        except ReviewBuildError as exc:
            assert "checksum mismatch" in str(exc)
        else:
            raise AssertionError("tampered deterministic features were accepted")
        assert not output.exists()


def test_sealed_test10_is_rejected() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        config = _fixture(root, sealed_game=True)
        try:
            build_review_package(
                config_path=config,
                repo_root=root,
                output=root / "package",
                reviewer="reviewer_a",
            )
        except ReviewBuildError as exc:
            assert "test10" in str(exc)
        else:
            raise AssertionError("sealed test10 entered the cross-track review queue")


def test_review_id_is_bound_not_a_raw_pair_hash() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        config = _fixture(root)
        output = root / "package"
        manifest = build_review_package(
            config_path=config,
            repo_root=root,
            output=output,
            reviewer="reviewer_a",
        )
        rows = [
            json.loads(line)
            for line in (output / "private_manifest.jsonl")
            .read_text(encoding="utf-8")
            .splitlines()
        ]
        raw_pair_hashes = {
            hashlib.sha256(
                f"{row['game']}|{row['left_component_id']}|{row['right_component_id']}".encode()
            ).hexdigest()[:16]
            for row in rows
        }
        assert all(row["review_id"].split("-")[-1] not in raw_pair_hashes for row in rows)
        assert all(manifest["binding_sha256"] not in row["review_id"] for row in rows)


def test_same_frame_hard_negative_requires_spatial_separation() -> None:
    def rows(component: str, raw: str, x1: int, x2: int) -> list[dict]:
        return [
            {
                "frame_idx": 1,
                "identity_component_id": component,
                "shot_id": 0,
                "source_tracklet_key": raw,
                "tracklet_id": int(raw.split(":")[-1]),
                "x1": x1,
                "x2": x2,
                "y1": 20,
                "y2": 120,
            }
        ]

    left = rows("a", "0:1", 20, 70)
    duplicate = rows("b", "0:2", 25, 75)
    separate = rows("c", "0:3", 150, 200)
    metas = {
        "a": _component_meta("a", left, (None, None, "test")),
        "b": _component_meta("b", duplicate, (None, None, "test")),
        "c": _component_meta("c", separate, (None, None, "test")),
    }
    negatives = _hard_negatives(metas, "test3")
    pairs = {
        (row["left_component_id"], row["right_component_id"])
        for row in negatives
    }
    assert ("a", "b") not in pairs
    assert ("a", "c") in pairs
    assert ("b", "c") in pairs
