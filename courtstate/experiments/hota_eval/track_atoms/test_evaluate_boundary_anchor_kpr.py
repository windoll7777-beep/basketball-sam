from __future__ import annotations

import json
import tempfile
from pathlib import Path

from detect_track_atom_boundaries import sha256_file
from evaluate_boundary_anchor_kpr import build_report, evaluate


def write_json(path: Path, payload: object) -> None:
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.write_text(
        "".join(json.dumps(row, sort_keys=True) + "\n" for row in rows),
        encoding="utf-8",
    )


def embedding(sample_id: str, vector: list[float]) -> dict:
    return {
        "embedding": [vector, vector],
        "quality_score": 1.0,
        "sample_id": sample_id,
        "target_prompt_available": True,
        "visibility_scores": [1.0, 0.5],
    }


def test_gap_uses_exact_anchors_not_mixed_context() -> None:
    samples = [
        {"frame_idx": 1, "sample_id": "left-anchor"},
        {"frame_idx": 3, "sample_id": "right-anchor"},
        {"frame_idx": 4, "sample_id": "right-poison"},
    ]
    case = {
        "case_id": "gap",
        "event_kind": "gap",
        "gold_eligible": True,
        "label": "different_identity",
        "left_frame": 1,
        "left_sample_ids": ["left-anchor"],
        "right_frame": 3,
        "right_sample_ids": ["right-anchor", "right-poison"],
    }
    embeddings = [
        embedding("left-anchor", [1.0, 0.0]),
        embedding("right-anchor", [0.0, 1.0]),
        embedding("right-poison", [1.0, 0.0]),
    ]
    report = evaluate(samples, [case], embeddings)
    assert report["cases"][0]["anchor_distance"] == 1.0
    assert report["cases"][0]["right_anchor_sample_id"] == "right-anchor"
    assert report["pooling_contamination_excluded"] is True
    assert report["summary"]["proposed_threshold"] is None


def test_continuous_uses_closest_observation_on_each_side() -> None:
    samples = [
        {"frame_idx": 5, "sample_id": "left-far"},
        {"frame_idx": 9, "sample_id": "left-near"},
        {"frame_idx": 11, "sample_id": "right-near"},
        {"frame_idx": 15, "sample_id": "right-far"},
    ]
    case = {
        "case_id": "continuous",
        "event_kind": "continuous",
        "gold_eligible": True,
        "label": "same_identity",
        "left_sample_ids": ["left-far", "left-near"],
        "right_sample_ids": ["right-near", "right-far"],
        "split_after_frame": 10,
    }
    embeddings = [
        embedding("left-far", [0.0, 1.0]),
        embedding("left-near", [1.0, 0.0]),
        embedding("right-near", [1.0, 0.0]),
        embedding("right-far", [0.0, 1.0]),
    ]
    row = evaluate(samples, [case], embeddings)["cases"][0]
    assert row["left_anchor_sample_id"] == "left-near"
    assert row["right_anchor_sample_id"] == "right-near"
    assert row["anchor_distance"] == 0.0


def test_missing_exact_gap_anchor_fails_closed() -> None:
    samples = [
        {"frame_idx": 1, "sample_id": "left"},
        {"frame_idx": 4, "sample_id": "right"},
    ]
    case = {
        "case_id": "missing",
        "event_kind": "gap",
        "gold_eligible": True,
        "label": "different_identity",
        "left_frame": 1,
        "left_sample_ids": ["left"],
        "right_frame": 3,
        "right_sample_ids": ["right"],
    }
    embeddings = [embedding("left", [1.0, 0.0]), embedding("right", [0.0, 1.0])]
    try:
        evaluate(samples, [case], embeddings)
    except ValueError as exc:
        assert "exactly one anchor" in str(exc)
    else:
        raise AssertionError("missing exact gap anchor must fail")


def test_embedding_private_field_leak_fails_closed() -> None:
    samples = [
        {"frame_idx": 1, "sample_id": "left"},
        {"frame_idx": 2, "sample_id": "right"},
    ]
    case = {
        "case_id": "leak",
        "event_kind": "gap",
        "gold_eligible": True,
        "label": "same_identity",
        "left_frame": 1,
        "left_sample_ids": ["left"],
        "right_frame": 2,
        "right_sample_ids": ["right"],
    }
    embeddings = [embedding("left", [1.0, 0.0]), embedding("right", [1.0, 0.0])]
    embeddings[0]["label"] = "same_identity"
    try:
        evaluate(samples, [case], embeddings)
    except ValueError as exc:
        assert "leaks private fields" in str(exc)
    else:
        raise AssertionError("private embedding leak must fail")


def _write_package(root: Path, manifest: dict | None) -> tuple[Path, Path, Path, Path]:
    package = root / "package"
    package.mkdir()
    samples_path = package / "samples.jsonl"
    cases_path = package / "private_cases.jsonl"
    embeddings_path = package / "embeddings.jsonl"
    write_jsonl(
        samples_path,
        [
            {"frame_idx": 1, "sample_id": "left"},
            {"frame_idx": 2, "sample_id": "right"},
        ],
    )
    write_jsonl(
        cases_path,
        [
            {
                "case_id": "gap",
                "event_kind": "gap",
                "gold_eligible": True,
                "label": "different_identity",
                "left_frame": 1,
                "left_sample_ids": ["left"],
                "right_frame": 2,
                "right_sample_ids": ["right"],
            }
        ],
    )
    write_jsonl(
        embeddings_path,
        [embedding("left", [1.0, 0.0]), embedding("right", [0.0, 1.0])],
    )
    if manifest is not None:
        write_json(package / "manifest.json", manifest)
    return package, samples_path, cases_path, embeddings_path


def test_build_report_writes_competition_and_binds_manifest() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        package, samples, cases, embeddings = _write_package(
            root, {"competition": "CBA", "training_allowed": False}
        )
        report = build_report(samples, cases, embeddings, root / "report.json")
        assert report["competition"] == "CBA"
        binding = report["inputs"]["package_manifest"]
        assert binding["path"] == str(package / "manifest.json")
        assert binding["sha256"] == sha256_file(package / "manifest.json")


def test_missing_or_non_cba_competition_fails_closed() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        # manifest 缺 competition 字段
        _, samples, cases, embeddings = _write_package(
            root, {"training_allowed": False}
        )
        try:
            build_report(samples, cases, embeddings, root / "r1.json")
        except ValueError as error:
            assert "competition=CBA" in str(error)
        else:
            raise AssertionError("manifest without competition was accepted")
        # 非 CBA
        write_json(
            Path(samples).parent / "manifest.json", {"competition": "FIBA"}
        )
        try:
            build_report(samples, cases, embeddings, root / "r2.json")
        except ValueError as error:
            assert "competition=CBA" in str(error)
        else:
            raise AssertionError("non-CBA competition was accepted")
        # manifest 文件整体缺失
        Path(samples).parent.joinpath("manifest.json").unlink()
        try:
            build_report(samples, cases, embeddings, root / "r3.json")
        except ValueError as error:
            assert "manifest is missing" in str(error)
        else:
            raise AssertionError("missing package manifest was accepted")


if __name__ == "__main__":
    test_gap_uses_exact_anchors_not_mixed_context()
    test_continuous_uses_closest_observation_on_each_side()
    test_missing_exact_gap_anchor_fails_closed()
    test_embedding_private_field_leak_fails_closed()
    test_build_report_writes_competition_and_binds_manifest()
    test_missing_or_non_cba_competition_fails_closed()
    print("OK: 6 exact boundary-anchor KPR tests passed")
