from __future__ import annotations

import json
from pathlib import Path

from audit_automatic_identity_benchmark_readiness import sha256_file
from evaluate_automatic_identity_purity_candidates import (
    evaluate_purity_candidates,
    main,
)


def write_json(path: Path, value: object) -> None:
    path.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.write_text(
        "".join(json.dumps(row, sort_keys=True) + "\n" for row in rows),
        encoding="utf-8",
    )


def bind(path: Path) -> dict:
    return {"path": str(path), "sha256": sha256_file(path)}


def make_fixture(root: Path, *, only_correct: bool = False) -> Path:
    package = root / "gold"
    package.mkdir()
    rows = [
        {"frame_idx": 1, "identity_component_id": "A", "source_tracklet_key": "1:1"},
        {"frame_idx": 2, "identity_component_id": "A", "source_tracklet_key": "1:1"},
        {"frame_idx": 3, "identity_component_id": "B", "source_tracklet_key": "1:1"},
        {"frame_idx": 4, "identity_component_id": None, "source_tracklet_key": "1:1"},
    ]
    write_jsonl(package / "component_tracklets.jsonl", rows)
    write_json(
        package / "identity_components.json",
        {
            "components": [
                {"identity_component_id": "A"},
                {"identity_component_id": "B"},
            ]
        },
    )
    manifest = {
        "outputs": {
            "component_tracklets.jsonl": sha256_file(
                package / "component_tracklets.jsonl"
            ),
            "identity_components.json": sha256_file(
                package / "identity_components.json"
            ),
        },
        "review_tier": "independent_dual_review",
    }
    write_json(package / "manifest.json", manifest)
    gold_config = root / "gold-config.json"
    write_json(
        gold_config,
        {
            "gold_games": [
                {
                    "expected": {
                        "assigned_observations": 3,
                        "components": 2,
                        "observations": 4,
                        "unknown_observations": 1,
                    },
                    "game": "game-a",
                    "manifest_sha256": sha256_file(package / "manifest.json"),
                    "package": str(package),
                }
            ],
            "test10_opened": False,
        },
    )
    tracklets = root / "tracks.jsonl"
    write_jsonl(tracklets, [])
    frames_manifest = root / "frames-manifest.json"
    write_json(frames_manifest, {"frames": []})
    candidates = [
        {
            "left_stable_frame": 2,
            "right_stable_frame": 3,
            "score": 0.9,
            "tracklet_key": "1:1",
        }
    ]
    if not only_correct:
        candidates += [
            {
                "left_stable_frame": 1,
                "right_stable_frame": 2,
                "score": 0.8,
                "tracklet_key": "1:1",
            },
            {
                "left_stable_frame": 3,
                "right_stable_frame": 4,
                "score": 0.7,
                "tracklet_key": "1:1",
            },
            {
                "left_stable_frame": 9,
                "right_stable_frame": 5,
                "score": 0.6,
                "tracklet_key": "1:1",
            },
        ]
    candidate_report = root / "candidates.json"
    write_json(
        candidate_report,
        {
            "advisory_only": True,
            "candidates": candidates,
            "inputs": {
                "frames_manifest": bind(frames_manifest),
                "tracklets": bind(tracklets),
            },
            "parameters": {"threshold": 0.5},
            "schema_version": 1,
            "summary": {"boundary_candidates_after_suppression": len(candidates)},
        },
    )
    config = root / "config.json"
    write_json(
        config,
        {
            "candidate_reports": [
                {"game": "game-a", **bind(candidate_report)}
            ],
            "gold_config": bind(gold_config),
            "schema_version": 1,
            "test10_opened": False,
        },
    )
    return config


def test_classifies_correct_wrong_and_unknown_candidates(tmp_path: Path) -> None:
    config = make_fixture(tmp_path)
    report = evaluate_purity_candidates(config, tmp_path)
    assert report["summary"] == {
        "candidates": 4,
        "correct_cut_different_component": 1,
        "games": 1,
        "judged_candidates": 2,
        "unknown_or_outside": 2,
        "wrong_cut_same_component": 1,
    }
    assert report["candidate_precision"] == 0.5
    assert report["detector_boundary_recall"] is None
    assert report["input_binding_complete"] is True
    assert report["promotion_allowed"] is False


def test_zero_wrong_cut_candidate_set_can_pass_candidate_precision_gate(
    tmp_path: Path,
) -> None:
    config = make_fixture(tmp_path, only_correct=True)
    output = tmp_path / "out"
    assert main(
        ["--config", str(config), "--repo-root", str(tmp_path), "--output", str(output)]
    ) == 0
    report = json.loads((output / "purity_candidate_evaluation.json").read_text())
    assert report["promotion_allowed"] is True
    assert report["candidate_precision"] == 1.0


def test_wrong_cut_writes_advisory_report_and_exits_one(tmp_path: Path) -> None:
    config = make_fixture(tmp_path)
    output = tmp_path / "out"
    assert main(
        ["--config", str(config), "--repo-root", str(tmp_path), "--output", str(output)]
    ) == 1
    manifest = json.loads((output / "manifest.json").read_text())
    assert manifest["promotion_allowed"] is False
    assert manifest["test10_opened"] is False


def test_tampered_candidate_report_fails_closed(tmp_path: Path) -> None:
    config = make_fixture(tmp_path)
    candidate = tmp_path / "candidates.json"
    with candidate.open("a", encoding="utf-8") as handle:
        handle.write("\n")
    output = tmp_path / "out"
    assert main(
        ["--config", str(config), "--repo-root", str(tmp_path), "--output", str(output)]
    ) == 2
    assert not output.exists()


def test_rejects_test10_output_path(tmp_path: Path) -> None:
    config = make_fixture(tmp_path)
    output = tmp_path / "test10-output"
    assert main(
        ["--config", str(config), "--repo-root", str(tmp_path), "--output", str(output)]
    ) == 2
    assert not output.exists()
