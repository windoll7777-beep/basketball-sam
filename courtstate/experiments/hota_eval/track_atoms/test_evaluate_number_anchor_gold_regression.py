"""Hermetic failure-path tests for the number-anchor Gold regression."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from detect_track_atom_boundaries import sha256_file
from evaluate_number_anchor_gold_regression import (
    RegressionError,
    audit_temporal_ledger,
    evaluate_gold_rows,
    load_bound_file,
    reject_test10_output,
    reject_test10_paths,
    write_failure_manifest,
)


def test_evaluate_gold_rows_detects_merge_split_unknown_and_duplicate() -> None:
    rows = [
        {"frame_idx": 1, "identity_component_id": "g1",
         "predicted_identity_id": "p", "decision_tier": "auto_number"},
        {"frame_idx": 1, "identity_component_id": "g2",
         "predicted_identity_id": "p", "decision_tier": "auto_number"},
        {"frame_idx": 2, "identity_component_id": "g1",
         "predicted_identity_id": "q", "decision_tier": "auto_number"},
        {"frame_idx": 3, "identity_component_id": None,
         "predicted_identity_id": "r", "decision_tier": "auto_number"},
        {"frame_idx": 4, "identity_component_id": "g3", "decision_tier": "pending"},
    ]
    metrics = evaluate_gold_rows(rows)
    assert metrics["wrong_merge"] == 1
    assert metrics["wrong_split"] == 1
    assert metrics["unknown_promotions"] == 1
    assert metrics["same_frame_identity_conflicts"] == 1
    assert metrics["observation_conservation"] == 5


def test_pending_gold_rows_are_abstentions_not_false_auto_decisions() -> None:
    rows = [
        {"frame_idx": 1, "identity_component_id": "g1", "decision_tier": "pending"},
        {"frame_idx": 2, "identity_component_id": None, "decision_tier": "pending"},
    ]
    metrics = evaluate_gold_rows(rows)
    assert metrics["auto_coverage"] == 0.0
    assert metrics["wrong_merge"] == 0
    assert metrics["wrong_split"] == 0
    assert metrics["unknown_promotions"] == 0


def test_bound_file_rejects_checksum_tampering(tmp_path: Path) -> None:
    path = tmp_path / "input.json"
    path.write_text("{}\n", encoding="utf-8")
    binding = {"path": "input.json", "sha256": sha256_file(path)}
    assert load_bound_file(tmp_path, binding, "input") == path
    path.write_text('{"tampered": true}\n', encoding="utf-8")
    with pytest.raises(RegressionError, match="checksum mismatch"):
        load_bound_file(tmp_path, binding, "input")


def test_failure_manifest_invalidates_reused_pass_directory(tmp_path: Path) -> None:
    output = tmp_path / "regression"
    output.mkdir()
    (output / "manifest.json").write_text('{"passed": true}\n', encoding="utf-8")
    write_failure_manifest(output, "checksum mismatch")
    manifest = json.loads((output / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["passed"] is False
    assert manifest["outputs"] == {}


def test_test10_path_is_rejected_but_false_seal_field_is_allowed() -> None:
    reject_test10_paths({"schema_version": 1, "test10_opened": False,
                         "input": {"path": "outputs/test9/file.json"}})
    with pytest.raises(RegressionError, match="test10"):
        reject_test10_paths({"test10_opened": False,
                             "input": {"path": "outputs/test10/file.json"}})
    with pytest.raises(RegressionError, match="test10 output"):
        reject_test10_output(Path("outputs/test10-regression"))


def test_temporal_held_pairs_cannot_leak_into_clean_count(tmp_path: Path) -> None:
    ledger = tmp_path / "ledger.jsonl"
    held = tmp_path / "held.json"
    ledger.write_text("\n".join([
        json.dumps({"game": "g", "review_id": "a", "label": "same_identity"}),
        json.dumps({"game": "g", "review_id": "b", "label": "different_identity"}),
    ]) + "\n", encoding="utf-8")
    held.write_text(json.dumps({"pairs": [{"pair": "g::b"}]}) + "\n", encoding="utf-8")
    config = {
        "ledger": {"path": "ledger.jsonl", "sha256": sha256_file(ledger)},
        "held": {"path": "held.json", "sha256": sha256_file(held)},
        "total_pairs": 2,
        "held_pairs": 1,
        "clean_pairs": 1,
    }
    report = audit_temporal_ledger(tmp_path, config)
    assert report["clean_pairs"] == 1
    assert report["held_pairs"] == 1
    assert report["held_promotions"] == 0
    assert report["manual_queue"] == 1
