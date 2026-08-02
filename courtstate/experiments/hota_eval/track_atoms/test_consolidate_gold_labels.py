from __future__ import annotations

import json
from pathlib import Path

import pytest

from consolidate_gold_labels import consolidate_gold_labels
from detect_track_atom_boundaries import sha256_file


def _write_json(path: Path, payload: object) -> None:
    path.write_text(json.dumps(payload, sort_keys=True), encoding="utf-8")


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    path.write_text(
        "".join(json.dumps(row, sort_keys=True) + "\n" for row in rows),
        encoding="utf-8",
    )


def reconciliation(root: Path, family: str, questions: list[dict]) -> Path:
    directory = root / f"reconcile-dual-{family}-v1"
    directory.mkdir()
    report = {
        "advisory_only": True,
        "questions": questions,
        "schema_version": 1,
        "source_binding_sha256": "e" * 64,
        "summary": {},
    }
    _write_json(directory / "reconciliation.json", report)
    _write_json(
        directory / "manifest.json",
        {"outputs": {"reconciliation.json": sha256_file(directory / "reconciliation.json")}},
    )
    return directory


def question(review_id: str, order: int, first: str, second: str) -> dict:
    return {
        "agreed": first == second,
        "first_label": first,
        "gold_eligible": first == second and first != "uncertain",
        "review_id": review_id,
        "review_order": order,
        "second_label": second,
    }


def adjudication(root: Path, rows: list[dict]) -> Path:
    directory = root / "adjudication-final-v1"
    directory.mkdir()
    _write_jsonl(directory / "final_labels.jsonl", rows)
    _write_json(
        directory / "manifest.json",
        {"outputs": {"final_labels.jsonl": sha256_file(directory / "final_labels.jsonl")}},
    )
    return directory


def adj_row(source: str, label: str, eligible: bool) -> dict:
    return {
        "family": "boundary",
        "final_label": label,
        "gold_eligible": eligible,
        "resolution": "adjudicated" if eligible else "held_uncertain",
        "review_order": 1,
        "source_package": "pkg",
        "source_review_id": source,
    }


def fixture(root: Path) -> dict:
    recon = reconciliation(
        root,
        "lineage-followup",
        [
            question("atom-1", 1, "same_identity", "same_identity"),
            question("atom-2", 2, "different_identity", "uncertain"),
            question("atom-3", 3, "uncertain", "uncertain"),
        ],
    )
    adj = adjudication(
        root,
        [
            adj_row("atom-2", "different_identity", True),
            adj_row("atom-3", "uncertain", False),
        ],
    )
    return {"recon": recon, "adj": adj}


def run(tmp_path: Path, fx: dict) -> dict:
    return consolidate_gold_labels(
        reconciliation_dirs=[("lineage-followup", fx["recon"])],
        adjudication_final=fx["adj"],
        output=tmp_path / "out",
    )


def test_consolidate_success(tmp_path: Path) -> None:
    manifest = run(tmp_path, fixture(tmp_path))
    assert manifest["summary"] == {
        "adjudicated": 1,
        "agreed": 1,
        "gold_eligible": 2,
        "held_uncertain": 1,
        "questions": 3,
    }
    rows = [
        json.loads(line)
        for line in (tmp_path / "out" / "gold_labels.jsonl").read_text().splitlines()
    ]
    by_id = {row["review_id"]: row for row in rows}
    assert by_id["atom-1"]["final_label"] == "same_identity"
    assert by_id["atom-1"]["resolution"] == "agreed"
    assert by_id["atom-2"]["final_label"] == "different_identity"
    assert by_id["atom-2"]["adjudicated_label"] == "different_identity"
    assert by_id["atom-3"]["gold_eligible"] is False
    assert by_id["atom-3"]["final_label"] == "uncertain"


def test_first_review_completion_row_is_skipped(tmp_path: Path) -> None:
    fx = fixture(tmp_path)
    extra = adj_row("atom-localized", "pure_track", True)
    extra["resolution"] = "first_review_completion"
    with (fx["adj"] / "final_labels.jsonl").open("a", encoding="utf-8") as file:
        file.write(json.dumps(extra, sort_keys=True) + "\n")
    _write_json(
        fx["adj"] / "manifest.json",
        {"outputs": {"final_labels.jsonl": sha256_file(fx["adj"] / "final_labels.jsonl")}},
    )
    manifest = run(tmp_path, fx)
    assert manifest["summary"]["questions"] == 3


def test_missing_adjudication_fails(tmp_path: Path) -> None:
    fx = fixture(tmp_path)
    rows = [
        row
        for row in (
            json.loads(line)
            for line in (fx["adj"] / "final_labels.jsonl").read_text().splitlines()
        )
        if row["source_review_id"] != "atom-2"
    ]
    _write_jsonl(fx["adj"] / "final_labels.jsonl", rows)
    _write_json(
        fx["adj"] / "manifest.json",
        {"outputs": {"final_labels.jsonl": sha256_file(fx["adj"] / "final_labels.jsonl")}},
    )
    with pytest.raises(ValueError, match="lack adjudication"):
        run(tmp_path, fx)


def test_agreed_uncertain_needs_no_adjudication(tmp_path: Path) -> None:
    recon = reconciliation(
        tmp_path,
        "whole-track",
        [
            question("trk-1", 1, "pure_track", "pure_track"),
            question("trk-2", 2, "uncertain", "uncertain"),
        ],
    )
    manifest = consolidate_gold_labels(
        reconciliation_dirs=[("whole-track", recon)],
        adjudication_final=None,
        output=tmp_path / "out",
    )
    assert manifest["summary"] == {
        "adjudicated": 0,
        "agreed": 2,
        "gold_eligible": 1,
        "held_uncertain": 0,
        "questions": 2,
    }
    rows = [
        json.loads(line)
        for line in (tmp_path / "out" / "gold_labels.jsonl").read_text().splitlines()
    ]
    by_id = {row["review_id"]: row for row in rows}
    assert by_id["trk-2"]["final_label"] == "uncertain"
    assert by_id["trk-2"]["resolution"] == "agreed"
    assert by_id["trk-2"]["gold_eligible"] is False


def test_disagreement_without_adjudication_final_fails(tmp_path: Path) -> None:
    fx = fixture(tmp_path)
    with pytest.raises(ValueError, match="lack adjudication"):
        consolidate_gold_labels(
            reconciliation_dirs=[("lineage-followup", fx["recon"])],
            adjudication_final=None,
            output=tmp_path / "out",
        )


def test_orphan_adjudication_fails(tmp_path: Path) -> None:
    fx = fixture(tmp_path)
    with (fx["adj"] / "final_labels.jsonl").open("a", encoding="utf-8") as file:
        file.write(json.dumps(adj_row("atom-9", "same_identity", True), sort_keys=True) + "\n")
    _write_json(
        fx["adj"] / "manifest.json",
        {"outputs": {"final_labels.jsonl": sha256_file(fx["adj"] / "final_labels.jsonl")}},
    )
    with pytest.raises(ValueError, match="no queued question"):
        run(tmp_path, fx)


def test_checksum_mismatch_fails(tmp_path: Path) -> None:
    fx = fixture(tmp_path)
    (fx["recon"] / "reconciliation.json").write_text("{}", encoding="utf-8")
    with pytest.raises(ValueError, match="checksum mismatch"):
        run(tmp_path, fx)


def test_output_must_not_exist(tmp_path: Path) -> None:
    fx = fixture(tmp_path)
    (tmp_path / "out").mkdir()
    with pytest.raises(FileExistsError):
        run(tmp_path, fx)
