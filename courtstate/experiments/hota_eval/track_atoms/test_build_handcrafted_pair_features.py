from __future__ import annotations

import json
from pathlib import Path

import pytest

from build_handcrafted_pair_features import (
    BuildError,
    build_pair_features,
    sha256_file,
)


def _write_json(path: Path, payload: object) -> None:
    path.write_text(json.dumps(payload, sort_keys=True), encoding="utf-8")


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    path.write_text(
        "".join(json.dumps(row, sort_keys=True) + "\n" for row in rows),
        encoding="utf-8",
    )


def _det_row(sample_id: str, offset: float) -> dict:
    return {
        "sample_id": sample_id,
        "frame_idx": 1,
        "shoe_lab": [offset, 0.0, 0.0],
        "face_lab": [offset, 0.0, 0.0],
        "knee_lab_l": [offset, 0.0, 0.0],
        "knee_lab_r": [offset, 0.0, 0.0],
        "skin_lab": [offset, 0.0, 0.0],
        "upperarm_lab": [offset, 0.0, 0.0],
        "headband_delta_lab": 0.0,
        "prop_arm_torso": 1.0 + offset,
        "prop_shoulder_torso": 1.0,
        "prop_hip_shoulder": 1.0,
        "prop_leg_torso": 2.0,
    }


def _build_inputs(root: Path) -> dict:
    package = root / "package"
    package.mkdir()
    samples = []
    sequences = []
    det_rows = []
    for side, offset in (("l", 10.0), ("r", 40.0)):
        sample_ids = []
        for frame in range(3):
            source_id = f"game-a::sample-{side}{frame}"
            dataset_id = f"game-a::game-a::sample-{side}{frame}"
            samples.append(
                {"dataset_sample_id": dataset_id, "source_sample_id": source_id}
            )
            sample_ids.append(dataset_id)
            det_rows.append(_det_row(source_id, offset))
        sequences.append(
            {
                "game_id": "game-a",
                "sample_ids": sample_ids,
                "sequence_id": f"seq-{side}",
                "split": "train",
            }
        )
    _write_jsonl(package / "samples.jsonl", samples)
    _write_jsonl(package / "sequences.jsonl", sequences)
    _write_json(
        package / "manifest.json",
        {
            "outputs": {
                name: sha256_file(package / name)
                for name in ("samples.jsonl", "sequences.jsonl")
            }
        },
    )

    dataset = root / "dataset"
    dataset.mkdir()
    labels = [
        {
            "label": "different_identity",
            "left_sequence_id": "seq-l",
            "pair_id": "pair-train",
            "right_sequence_id": "seq-r",
            "split": "train",
        },
        {
            "label": "same_identity",
            "left_sequence_id": "seq-l",
            "pair_id": "pair-test",
            "right_sequence_id": "seq-l",
            "split": "test",
        },
    ]
    _write_jsonl(dataset / "private_labels.jsonl", labels)
    _write_json(
        dataset / "manifest.json",
        {
            "inputs": {
                "package": {"manifest_sha256": sha256_file(package / "manifest.json")}
            },
            "mode": "training",
            "outputs": {
                "private_labels.jsonl": sha256_file(dataset / "private_labels.jsonl")
            },
            "training_allowed": True,
        },
    )

    det_feats = root / "det-feats.jsonl"
    _write_jsonl(det_feats, det_rows)
    return {
        "dataset": dataset,
        "det_feats": det_feats,
        "output": root / "pair-features.json",
        "package": package,
    }


def test_build_pair_features_happy_path(tmp_path: Path) -> None:
    fixture = _build_inputs(tmp_path)
    payload = build_pair_features(
        fixture["package"],
        fixture["dataset"],
        [fixture["det_feats"]],
        fixture["output"],
    )
    # 只含 train/tune;test split pair 绝不进输出。
    assert set(payload["pairs"]) == {"pair-train"}
    values = payload["pairs"]["pair-train"]
    # 两侧 offset 差 30:Lab 距离 = 30,比例差 = 30。
    assert values["d_shoe"] == pytest.approx(30.0)
    assert values["d_face"] == pytest.approx(30.0)
    assert values["d_prop"] == pytest.approx(30.0)
    assert payload["splits"] == ["train"]
    assert payload["summary"]["non_null_per_feature"]["d_shoe"] == 1


def test_build_pair_features_rejects_unbound_dataset(tmp_path: Path) -> None:
    fixture = _build_inputs(tmp_path)
    manifest_path = fixture["dataset"] / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    manifest["inputs"]["package"]["manifest_sha256"] = "f" * 64
    _write_json(manifest_path, manifest)
    with pytest.raises(BuildError, match="does not bind this package"):
        build_pair_features(
            fixture["package"],
            fixture["dataset"],
            [fixture["det_feats"]],
            fixture["output"],
        )


def test_build_pair_features_rejects_mixed_game_det_feats(tmp_path: Path) -> None:
    fixture = _build_inputs(tmp_path)
    rows = [
        json.loads(line)
        for line in fixture["det_feats"].read_text().splitlines()
        if line.strip()
    ]
    rows[0]["sample_id"] = "game-b::sample-x"
    _write_jsonl(fixture["det_feats"], rows)
    with pytest.raises(BuildError, match="mixes games"):
        build_pair_features(
            fixture["package"],
            fixture["dataset"],
            [fixture["det_feats"]],
            fixture["output"],
        )
