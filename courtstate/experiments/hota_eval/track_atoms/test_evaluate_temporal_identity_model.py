from __future__ import annotations

import json
from argparse import Namespace
from pathlib import Path

import pytest

from evaluate_temporal_identity_model import (
    EvalError,
    evaluate,
    sha256_file,
)


def _write_json(path: Path, payload: object) -> None:
    path.write_text(json.dumps(payload, sort_keys=True), encoding="utf-8")


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    path.write_text(
        "".join(json.dumps(row, sort_keys=True) + "\n" for row in rows),
        encoding="utf-8",
    )


TEST_PAIRS = [
    # pair_id, label, generic_kpr_distance(基线弱:一对 same 比 different 远)
    ("test-p0", "same_identity", 0.40),
    ("test-p1", "same_identity", 0.30),
    ("test-p2", "different_identity", 0.35),
    ("test-p3", "different_identity", 0.90),
]
TUNE_PAIRS = [
    ("tune-p0", "same_identity", 0.30),
    ("tune-p1", "different_identity", 0.80),
]


def _build_fixture(root: Path) -> dict:
    package = root / "package"
    package.mkdir()
    _write_jsonl(package / "private_pairs.jsonl", [{"pair_id": "x"}])
    _write_json(
        package / "manifest.json",
        {
            "competition": "CBA",
            "outputs": {
                "private_pairs.jsonl": sha256_file(package / "private_pairs.jsonl")
            },
        },
    )

    dataset = root / "dataset"
    dataset.mkdir()
    labels = []
    for pair_id, label, generic in TEST_PAIRS + TUNE_PAIRS:
        split = pair_id.split("-")[0]
        labels.append(
            {
                "generic_kpr_distance": generic,
                "label": label,
                "left_sequence_id": f"{pair_id}-left",
                "pair_id": pair_id,
                "right_sequence_id": f"{pair_id}-right",
                "source_case_id": f"case-{pair_id}",
                "split": split,
            }
        )
    sequences = []
    for label_row in labels:
        for side in ("left", "right"):
            sequences.append(
                {
                    "game_id": "game-x",
                    "observations": [
                        {"frame_idx": 10, "frame_sha256": "a", "bbox": [0, 0, 1, 1]},
                        {"frame_idx": 20, "frame_sha256": "b", "bbox": [0, 0, 1, 1]},
                    ],
                    "sequence_id": label_row[f"{side}_sequence_id"],
                    "split": label_row["split"],
                }
            )
    _write_jsonl(dataset / "private_labels.jsonl", labels)
    _write_jsonl(dataset / "dataset_sequences.jsonl", sequences)
    _write_json(
        dataset / "manifest.json",
        {
            "inputs": {
                "package": {
                    "manifest_sha256": sha256_file(package / "manifest.json"),
                    "path": str(package),
                }
            },
            "mode": "training",
            "outputs": {
                "dataset_sequences.jsonl": sha256_file(
                    dataset / "dataset_sequences.jsonl"
                ),
                "private_labels.jsonl": sha256_file(dataset / "private_labels.jsonl"),
            },
            "training_allowed": True,
        },
    )

    training = root / "training"
    training.mkdir()
    (training / "head-weights.pt").write_bytes(b"frozen-weights")
    _write_json(
        training / "threshold.json",
        {
            "distance_threshold": 0.5,
            "frozen_on": "tune",
            "rule": "zero_merge_max_recall",
            "schema_version": 1,
        },
    )
    _write_jsonl(
        training / "tune-distances.jsonl",
        [
            {"distance": 0.10, "pair_id": "tune-p0", "split": "tune"},
            {"distance": 0.90, "pair_id": "tune-p1", "split": "tune"},
        ],
    )
    _write_json(training / "training-record.json", {"config": {}})
    _write_json(training / "tune-report.json", {"auc": 1.0})
    _write_json(
        training / "manifest.json",
        {
            "model_mode": "temporal_identity_head_v1",
            "outputs": {
                name: sha256_file(training / name)
                for name in (
                    "head-weights.pt",
                    "threshold.json",
                    "training-record.json",
                    "tune-distances.jsonl",
                    "tune-report.json",
                )
            },
        },
    )
    return {
        "dataset": dataset,
        "distances_dir": root / "infer",
        "output": root / "evaluation",
        "package": package,
        "root": root,
        "training": training,
    }


def _write_distances(fixture: dict, distances: dict[str, float]) -> Path:
    infer_dir = fixture["distances_dir"]
    if infer_dir.exists():
        for child in infer_dir.iterdir():
            child.unlink()
    else:
        infer_dir.mkdir()
    path = infer_dir / "distances.jsonl"
    _write_jsonl(
        path,
        [
            {"distance": distance, "pair_id": pair_id, "split": "test"}
            for pair_id, distance in sorted(distances.items())
        ],
    )
    _write_json(
        infer_dir / "infer-manifest.json",
        {
            "infer_mode": "temporal_identity_head_inference",
            "inputs": {
                "training_manifest": {
                    "path": str(fixture["training"] / "manifest.json"),
                    "sha256": sha256_file(fixture["training"] / "manifest.json"),
                },
                "weights": {
                    "path": str(fixture["training"] / "head-weights.pt"),
                    "sha256": sha256_file(fixture["training"] / "head-weights.pt"),
                },
            },
            "outputs": {"distances.jsonl": sha256_file(path)},
            "split": "test",
        },
    )
    return path


def _args(fixture: dict, distances: Path, output: Path | None = None) -> Namespace:
    return Namespace(
        distances=distances,
        distances_manifest=fixture["distances_dir"] / "infer-manifest.json",
        training_manifest=fixture["training"] / "manifest.json",
        dataset=fixture["dataset"],
        package=fixture["package"],
        output=output or fixture["output"],
        development_preview=False,
    )


GOOD_DISTANCES = {"test-p0": 0.10, "test-p1": 0.20, "test-p2": 0.80, "test-p3": 0.90}


def test_evaluate_pass(tmp_path: Path) -> None:
    fixture = _build_fixture(tmp_path)
    distances = _write_distances(fixture, GOOD_DISTANCES)
    evaluation = evaluate(_args(fixture, distances))
    assert evaluation["overall_pass"] is True
    assert all(gate["passed"] for gate in evaluation["gates"].values())
    assert evaluation["test_report"]["auc"] == 1.0
    # 基线重算:generic 距离 (0.40,0.30) vs (0.35,0.90) → AUC 0.75。
    assert evaluation["generic_kpr_baseline_auc"] == 0.75
    assert evaluation["gates"]["merge_errors"]["different_total"] == 2
    assert evaluation["tune_report"]["auc"] == 1.0
    detail = evaluation["pairs"][0]
    assert detail["left_frames"] == [10, 20]
    assert detail["source_case_id"] == "case-test-p0"
    manifest = json.loads((fixture["output"] / "manifest.json").read_text())
    assert manifest["summary"]["overall_pass"] is True


def test_evaluate_gate_fail_still_judges(tmp_path: Path) -> None:
    fixture = _build_fixture(tmp_path)
    # test-p2(different)距离 0.20 ≤ 阈值 0.5 → 错并 1,门槛不过但判分完成。
    distances = _write_distances(
        fixture, {**GOOD_DISTANCES, "test-p2": 0.20}
    )
    evaluation = evaluate(_args(fixture, distances))
    assert evaluation["overall_pass"] is False
    assert evaluation["gates"]["merge_errors"]["passed"] is False
    assert evaluation["gates"]["merge_errors"]["actual"] == 1


def test_evaluate_auc_gate_fail(tmp_path: Path) -> None:
    fixture = _build_fixture(tmp_path)
    # 距离交叉 → AUC 0.75 < 0.90。
    distances = _write_distances(
        fixture,
        {"test-p0": 0.10, "test-p1": 0.85, "test-p2": 0.20, "test-p3": 0.90},
    )
    evaluation = evaluate(_args(fixture, distances))
    assert evaluation["overall_pass"] is False
    assert evaluation["gates"]["auc"]["passed"] is False
    assert evaluation["test_report"]["auc"] == 0.75


def test_evaluate_rejects_missing_pair(tmp_path: Path) -> None:
    fixture = _build_fixture(tmp_path)
    incomplete = dict(GOOD_DISTANCES)
    del incomplete["test-p3"]
    distances = _write_distances(fixture, incomplete)
    with pytest.raises(EvalError, match="missing"):
        evaluate(_args(fixture, distances))


def test_evaluate_rejects_extra_pair(tmp_path: Path) -> None:
    fixture = _build_fixture(tmp_path)
    distances = _write_distances(fixture, {**GOOD_DISTANCES, "test-p9": 0.5})
    with pytest.raises(EvalError, match="extra"):
        evaluate(_args(fixture, distances))


def test_evaluate_rejects_tampered_distances(tmp_path: Path) -> None:
    fixture = _build_fixture(tmp_path)
    distances = _write_distances(fixture, GOOD_DISTANCES)
    distances.write_text(distances.read_text() + " ", encoding="utf-8")
    with pytest.raises(EvalError, match="distances checksum mismatch"):
        evaluate(_args(fixture, distances))


def test_evaluate_rejects_tampered_threshold(tmp_path: Path) -> None:
    fixture = _build_fixture(tmp_path)
    distances = _write_distances(fixture, GOOD_DISTANCES)
    threshold_path = fixture["training"] / "threshold.json"
    _write_json(
        threshold_path,
        {"distance_threshold": 0.05, "frozen_on": "tune", "rule": "x"},
    )
    with pytest.raises(EvalError, match="threshold checksum mismatch"):
        evaluate(_args(fixture, distances))


def test_evaluate_rejects_adapter_package_mismatch(tmp_path: Path) -> None:
    fixture = _build_fixture(tmp_path)
    distances = _write_distances(fixture, GOOD_DISTANCES)
    manifest_path = fixture["dataset"] / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    manifest["inputs"]["package"]["manifest_sha256"] = "0" * 64
    _write_json(manifest_path, manifest)
    with pytest.raises(EvalError, match="seed package manifest"):
        evaluate(_args(fixture, distances))


def test_evaluate_rejects_existing_output(tmp_path: Path) -> None:
    fixture = _build_fixture(tmp_path)
    distances = _write_distances(fixture, GOOD_DISTANCES)
    fixture["output"].mkdir()
    with pytest.raises(FileExistsError):
        evaluate(_args(fixture, distances))


def test_evaluate_development_preview_marks_non_acceptance(tmp_path: Path) -> None:
    fixture = _build_fixture(tmp_path)
    distances = _write_distances(fixture, GOOD_DISTANCES)
    args = _args(fixture, distances)
    args.development_preview = True
    evaluation = evaluate(args)
    assert evaluation["development_preview"] is True
    assert evaluation["acceptance_verdict"] == "not_an_acceptance_run"
    assert evaluation["evaluation_mode"] == "temporal_identity_development_preview"
    assert "overall_pass" not in evaluation
    assert "contract" not in evaluation
    # 门槛数字仍作为信息给出。
    assert evaluation["gates"]["auc"]["actual"] == 1.0


def test_evaluate_number_channel_stats(tmp_path: Path) -> None:
    fixture = _build_fixture(tmp_path)
    distances_path = fixture["distances_dir"]
    distances_path.mkdir()
    path = distances_path / "distances.jsonl"
    rows = [
        {"distance": 0.10, "number_flags": [1, 1, 0], "pair_id": "test-p0",
         "split": "test"},
        {"distance": 0.20, "number_flags": [1, 1, 0], "pair_id": "test-p1",
         "split": "test"},
        {"distance": 0.80, "number_flags": [1, 0, 1], "pair_id": "test-p2",
         "split": "test"},
        {"distance": 0.90, "number_flags": [0, 0, 0], "pair_id": "test-p3",
         "split": "test"},
    ]
    _write_jsonl(path, rows)
    _write_json(
        distances_path / "infer-manifest.json",
        {
            "infer_mode": "temporal_identity_head_inference",
            "inputs": {
                "training_manifest": {
                    "path": str(fixture["training"] / "manifest.json"),
                    "sha256": sha256_file(fixture["training"] / "manifest.json"),
                },
                "weights": {
                    "path": str(fixture["training"] / "head-weights.pt"),
                    "sha256": sha256_file(fixture["training"] / "head-weights.pt"),
                },
            },
            "outputs": {"distances.jsonl": sha256_file(path)},
            "split": "test",
        },
    )
    evaluation = evaluate(_args(fixture, path))
    channel = evaluation["number_channel"]
    assert channel["tiers"] == {
        "absent": 1,
        "present_different": 1,
        "present_same": 2,
    }
    # 同号档两对都是 same_identity,异号档是 different_identity → 全部命中。
    assert channel["label_match"] == {"present_different": 1, "present_same": 2}
    assert channel["model_correct"] == {"present_different": 1, "present_same": 2}
