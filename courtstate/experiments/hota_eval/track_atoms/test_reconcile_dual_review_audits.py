from __future__ import annotations

import json
from pathlib import Path

import pytest

from detect_track_atom_boundaries import sha256_file
from reconcile_dual_review_audits import reconcile_audits

BINDING = "b" * 64


def decision(review_id: str, order: int, label: str) -> dict:
    return {
        "label": label,
        "review_id": review_id,
        "review_order": order,
        "review_seconds": 5,
        "schema_version": 1,
        "source_binding_sha256": BINDING,
    }


def audit(root: Path, name: str, rows: list[dict], binding: str = BINDING) -> Path:
    audit_dir = root / name
    audit_dir.mkdir()
    rows = [{**row, "source_binding_sha256": binding} for row in rows]
    decisions = audit_dir / "submitted_decisions.jsonl"
    decisions.write_text(
        "".join(json.dumps(row, sort_keys=True) + "\n" for row in rows),
        encoding="utf-8",
    )
    (audit_dir / "manifest.json").write_text(
        json.dumps(
            {
                "advisory_only": True,
                "outputs": {
                    "submitted_decisions.jsonl": sha256_file(decisions),
                },
                "schema_version": 1,
                "source_binding_sha256": binding,
            },
            sort_keys=True,
        ),
        encoding="utf-8",
    )
    return audit_dir


def base_rows() -> list[dict]:
    return [
        decision("atom-1", 1, "same_identity"),
        decision("atom-2", 2, "different_identity"),
        decision("atom-3", 3, "uncertain"),
    ]


def test_agreements_are_gold_eligible(tmp_path: Path) -> None:
    first = audit(tmp_path, "a", base_rows())
    second = audit(tmp_path, "b", base_rows())
    report = reconcile_audits(
        first_audit=first, second_audit=second, output=tmp_path / "out"
    )
    assert report["summary"] == {
        "agreed": 3,
        "disagreement_queue": 1,
        "gold_eligible": 2,
        "questions": 3,
    }
    queue = (tmp_path / "out" / "disagreements.jsonl").read_text().splitlines()
    assert len(queue) == 1
    assert json.loads(queue[0])["review_id"] == "atom-3"
    manifest = json.loads((tmp_path / "out" / "manifest.json").read_text())
    assert manifest["outputs"]["reconciliation.json"] == sha256_file(
        tmp_path / "out" / "reconciliation.json"
    )


def test_disagreement_is_not_gold_eligible(tmp_path: Path) -> None:
    first = audit(tmp_path, "a", base_rows())
    second_rows = base_rows()
    second_rows[0] = decision("atom-1", 1, "different_identity")
    second = audit(tmp_path, "b", second_rows)
    report = reconcile_audits(
        first_audit=first, second_audit=second, output=tmp_path / "out"
    )
    question = report["questions"][0]
    assert question["agreed"] is False
    assert question["gold_eligible"] is False
    assert report["summary"]["gold_eligible"] == 1
    assert report["summary"]["disagreement_queue"] == 2


def test_binding_mismatch_fails(tmp_path: Path) -> None:
    first = audit(tmp_path, "a", base_rows())
    second = audit(tmp_path, "b", base_rows(), binding="c" * 64)
    with pytest.raises(ValueError, match="different review content"):
        reconcile_audits(
            first_audit=first, second_audit=second, output=tmp_path / "out"
        )


def test_question_set_mismatch_fails(tmp_path: Path) -> None:
    first = audit(tmp_path, "a", base_rows())
    second = audit(tmp_path, "b", base_rows()[1:])
    with pytest.raises(ValueError, match="different question sets"):
        reconcile_audits(
            first_audit=first, second_audit=second, output=tmp_path / "out"
        )


def test_invalid_label_fails(tmp_path: Path) -> None:
    first = audit(tmp_path, "a", base_rows())
    bad = decision("atom-1", 1, "same")
    second = audit(tmp_path, "b", [bad, *base_rows()[1:]])
    with pytest.raises(ValueError, match="invalid decision row"):
        reconcile_audits(
            first_audit=first, second_audit=second, output=tmp_path / "out"
        )


def test_output_must_not_exist(tmp_path: Path) -> None:
    first = audit(tmp_path, "a", base_rows())
    second = audit(tmp_path, "b", base_rows())
    (tmp_path / "out").mkdir()
    with pytest.raises(FileExistsError):
        reconcile_audits(
            first_audit=first, second_audit=second, output=tmp_path / "out"
        )
