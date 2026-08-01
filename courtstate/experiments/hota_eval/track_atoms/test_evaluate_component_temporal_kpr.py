from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

import evaluate_component_temporal_kpr as module
from detect_track_atom_boundaries import sha256_file
from evaluate_component_temporal_kpr import build_report, evaluate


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


def embedding(sample_id: str, vector: list[float], quality: float = 1.0) -> dict:
    return {
        "sample_id": sample_id,
        "embedding": [vector, vector],
        "visibility_scores": [1.0, 0.5],
        "quality_score": quality,
        "target_prompt_available": True,
    }


def fixtures() -> tuple[list[dict], list[dict], list[dict]]:
    ids = [
        "same1-l",
        "same1-r",
        "same2-l-context",
        "same2-l-anchor",
        "same2-r-anchor",
        "same2-r-context",
        "diff-l-context",
        "diff-l-anchor",
        "diff-r-anchor",
        "diff-r-context",
    ]
    samples = [{"sample_id": sample_id} for sample_id in ids]
    cases = [
        {
            "case_id": "a",
            "review_id": "same-1",
            "source": "lineage_followup",
            "label": "same_identity",
            "gold_eligible": False,
            "provisional_metric_eligible": True,
            "exclusion_reason": None,
            "left_sample_ids": ["same1-l"],
            "right_sample_ids": ["same1-r"],
            "left_anchor_sample_id": "same1-l",
            "right_anchor_sample_id": "same1-r",
        },
        {
            "case_id": "b",
            "review_id": "same-2",
            "source": "lineage_followup",
            "label": "same_identity",
            "gold_eligible": False,
            "provisional_metric_eligible": True,
            "exclusion_reason": None,
            "left_sample_ids": ["same2-l-context", "same2-l-anchor"],
            "right_sample_ids": ["same2-r-anchor", "same2-r-context"],
            "left_anchor_sample_id": "same2-l-anchor",
            "right_anchor_sample_id": "same2-r-anchor",
        },
        {
            "case_id": "c",
            "review_id": "different-1",
            "source": "terminal_adjacent_1",
            "label": "different_identity",
            "gold_eligible": False,
            "provisional_metric_eligible": True,
            "exclusion_reason": None,
            "left_sample_ids": ["diff-l-context", "diff-l-anchor"],
            "right_sample_ids": ["diff-r-anchor", "diff-r-context"],
            "left_anchor_sample_id": "diff-l-anchor",
            "right_anchor_sample_id": "diff-r-anchor",
        },
        {
            "case_id": "d",
            "review_id": "uncertain-1",
            "source": "lineage_followup",
            "label": "uncertain",
            "gold_eligible": False,
            "provisional_metric_eligible": False,
            "exclusion_reason": "reviewed_uncertain",
        },
    ]
    embeddings = [
        embedding("same1-l", [1.0, 0.0]),
        embedding("same1-r", [1.0, 0.0]),
        embedding("same2-l-context", [1.0, 0.0], 10.0),
        embedding("same2-l-anchor", [1.0, 0.0]),
        embedding("same2-r-anchor", [0.8, 0.6]),
        embedding("same2-r-context", [1.0, 0.0], 10.0),
        embedding("diff-l-context", [1.0, 0.0], 10.0),
        embedding("diff-l-anchor", [1.0, 0.0]),
        embedding("diff-r-anchor", [0.99, 0.1]),
        embedding("diff-r-context", [0.0, 1.0], 10.0),
    ]
    return samples, cases, embeddings


def test_temporal_pool_is_compared_without_freezing_threshold() -> None:
    samples, cases, embeddings = fixtures()
    report = evaluate(samples, cases, embeddings)
    summary = report["summary"]
    assert summary["eligible_relations"] == 3
    assert summary["excluded_relations"] == 1
    assert summary["single_anchor"]["change_rank_auc"] == 0.5
    assert summary["quality_weighted_temporal_pool"]["change_rank_auc"] == 1.0
    assert summary["temporal_minus_anchor_auc"] == 0.5
    assert summary["quality_weighted_temporal_pool"][
        "complete_same_different_separation"
    ] is True
    assert summary["proposed_threshold"] is None
    assert (
        summary["status"]
        == "development_complete_separation_requires_independent_confirmation"
    )
    assert report["training_allowed"] is False


def test_missing_embedding_fails_closed() -> None:
    samples, cases, embeddings = fixtures()
    try:
        evaluate(samples, cases, embeddings[:-1])
    except ValueError as error:
        assert "coverage mismatch" in str(error)
    else:
        raise AssertionError("incomplete embedding coverage was accepted")


def test_public_component_membership_leak_fails_closed() -> None:
    samples, cases, embeddings = fixtures()
    samples[0]["identity_component_id"] = "private-component"
    try:
        evaluate(samples, cases, embeddings)
    except ValueError as error:
        assert "leaks private fields" in str(error)
    else:
        raise AssertionError("component membership leak was accepted")


def test_cli_forwards_named_paths_to_report_builder() -> None:
    captured = {}
    original = module.build_report
    original_argv = sys.argv

    def fake_build_report(*args):
        captured["args"] = args
        return {"summary": {"eligible_relations": 1}}

    try:
        module.build_report = fake_build_report
        sys.argv = [
            "evaluate_component_temporal_kpr.py",
            "--samples",
            "samples.jsonl",
            "--private-cases",
            "cases.jsonl",
            "--embeddings",
            "embeddings.jsonl",
            "--output",
            "report.json",
        ]
        assert module.main() == 0
    finally:
        module.build_report = original
        sys.argv = original_argv
    assert captured["args"] == (
        Path("samples.jsonl"),
        Path("cases.jsonl"),
        Path("embeddings.jsonl"),
        Path("report.json"),
    )


def test_build_report_writes_competition_and_binds_manifest() -> None:
    samples, cases, embeddings = fixtures()
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        package = root / "package"
        package.mkdir()
        samples_path = package / "samples.jsonl"
        cases_path = package / "private_cases.jsonl"
        embeddings_path = package / "embeddings.jsonl"
        write_jsonl(samples_path, samples)
        write_jsonl(cases_path, cases)
        write_jsonl(embeddings_path, embeddings)
        write_json(
            package / "manifest.json",
            {"competition": "CBA", "training_allowed": False},
        )
        report = build_report(
            samples_path, cases_path, embeddings_path, root / "report.json"
        )
        assert report["competition"] == "CBA"
        binding = report["inputs"]["package_manifest"]
        assert binding["path"] == str(package / "manifest.json")
        assert binding["sha256"] == sha256_file(package / "manifest.json")


def test_missing_or_non_cba_competition_fails_closed() -> None:
    samples, cases, embeddings = fixtures()
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        package = root / "package"
        package.mkdir()
        samples_path = package / "samples.jsonl"
        cases_path = package / "private_cases.jsonl"
        embeddings_path = package / "embeddings.jsonl"
        write_jsonl(samples_path, samples)
        write_jsonl(cases_path, cases)
        write_jsonl(embeddings_path, embeddings)
        # manifest 缺 competition 字段
        write_json(package / "manifest.json", {"training_allowed": False})
        try:
            build_report(samples_path, cases_path, embeddings_path, root / "r1.json")
        except ValueError as error:
            assert "competition=CBA" in str(error)
        else:
            raise AssertionError("manifest without competition was accepted")
        # 非 CBA
        write_json(package / "manifest.json", {"competition": "FIBA"})
        try:
            build_report(samples_path, cases_path, embeddings_path, root / "r2.json")
        except ValueError as error:
            assert "competition=CBA" in str(error)
        else:
            raise AssertionError("non-CBA competition was accepted")
        # manifest 文件整体缺失
        (package / "manifest.json").unlink()
        try:
            build_report(samples_path, cases_path, embeddings_path, root / "r3.json")
        except ValueError as error:
            assert "manifest is missing" in str(error)
        else:
            raise AssertionError("missing package manifest was accepted")


if __name__ == "__main__":
    test_temporal_pool_is_compared_without_freezing_threshold()
    test_missing_embedding_fails_closed()
    test_public_component_membership_leak_fails_closed()
    test_cli_forwards_named_paths_to_report_builder()
    test_build_report_writes_competition_and_binds_manifest()
    test_missing_or_non_cba_competition_fails_closed()
    print("OK: 6 component temporal KPR evaluation tests passed")
