from __future__ import annotations

import json
import tempfile
from pathlib import Path

from detect_track_atom_boundaries import sha256_file
from validate_cross_track_identity_review import validate_submission


def _write_json(path: Path, value: object) -> None:
    path.write_text(json.dumps(value, sort_keys=True) + "\n", encoding="utf-8")


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    path.write_text(
        "".join(json.dumps(row, sort_keys=True) + "\n" for row in rows),
        encoding="utf-8",
    )


def _fixture(root: Path) -> tuple[Path, Path]:
    package = root / "package"
    package.mkdir()
    binding = "a" * 64
    review_items = [
        {"evidence": [], "review_id": "r1", "review_order": 1},
        {"evidence": [], "review_id": "r2", "review_order": 2},
    ]
    private = [
        {
            "game": "test3",
            "priority_tier": 0,
            "review_id": "r1",
            "review_order": 1,
            "team_relation": "same",
        },
        {
            "game": "test5",
            "priority_tier": 2,
            "review_id": "r2",
            "review_order": 2,
            "team_relation": "opposite",
        },
    ]
    _write_json(package / "review_items.json", review_items)
    _write_jsonl(package / "private_manifest.jsonl", private)
    (package / "index.html").write_text("blind page", encoding="utf-8")
    _write_jsonl(package / "derived_hard_negatives.jsonl", [])
    _write_json(package / "input_binding.json", {"test10_opened": False})
    outputs = {
        name: sha256_file(package / name)
        for name in (
            "index.html",
            "review_items.json",
            "private_manifest.jsonl",
            "derived_hard_negatives.jsonl",
            "input_binding.json",
        )
    }
    _write_json(
        package / "manifest.json",
        {
            "binding_sha256": binding,
            "gold_eligible": False,
            "outputs": outputs,
            "purpose": "blind real cross-raw identity continuation review",
            "review_cases": 2,
            "reviewer": "reviewer_a",
            "test10_opened": False,
        },
    )
    decisions = root / "decisions.jsonl"
    _write_jsonl(
        decisions,
        [
            {
                "label": "same_identity",
                "review_id": "r1",
                "review_order": 1,
                "review_seconds": 4,
                "reviewer": "reviewer_a",
                "schema_version": 1,
                "source_binding_sha256": binding,
            },
            {
                "label": "uncertain",
                "review_id": "r2",
                "review_order": 2,
                "review_seconds": 8,
                "reviewer": "reviewer_a",
                "schema_version": 1,
                "source_binding_sha256": binding,
            },
        ],
    )
    return package, decisions


def test_complete_submission_is_preserved_but_not_gold() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        package, decisions = _fixture(root)
        output = root / "validated"
        manifest = validate_submission(
            package=package, decisions_path=decisions, output=output
        )
        assert manifest["status"] == (
            "single_review_complete_requires_independent_second_review"
        )
        assert manifest["summary"]["labels"] == {
            "same_identity": 1,
            "uncertain": 1,
        }
        assert manifest["summary"]["coverage"] == 1.0
        assert (output / "submitted_decisions.jsonl").read_bytes() == decisions.read_bytes()
        report = json.loads((output / "single_review_audit.json").read_text())
        assert report["gold_eligible"] is False
        assert report["independent_second_review_required"] is True


def test_reviewer_mismatch_fails_before_output() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        package, decisions = _fixture(root)
        text = decisions.read_text(encoding="utf-8").replace(
            '"reviewer": "reviewer_a"', '"reviewer": "reviewer_b"'
        )
        decisions.write_text(text, encoding="utf-8")
        output = root / "validated"
        try:
            validate_submission(package=package, decisions_path=decisions, output=output)
        except ValueError as exc:
            assert "reviewer" in str(exc)
        else:
            raise AssertionError("mismatched reviewer was accepted")
        assert not output.exists()


def test_tampered_extra_package_output_is_rejected() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        package, decisions = _fixture(root)
        (package / "derived_hard_negatives.jsonl").write_text("{}\n", encoding="utf-8")
        output = root / "validated"
        try:
            validate_submission(package=package, decisions_path=decisions, output=output)
        except ValueError as exc:
            assert "checksum mismatch" in str(exc)
        else:
            raise AssertionError("tampered hard negatives were accepted")
        assert not output.exists()
