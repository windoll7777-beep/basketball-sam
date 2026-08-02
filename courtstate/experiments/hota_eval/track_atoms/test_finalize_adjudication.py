from __future__ import annotations

import json
from pathlib import Path

import pytest

from detect_track_atom_boundaries import sha256_file
from finalize_adjudication import finalize_adjudication


def _write_json(path: Path, payload: object) -> None:
    path.write_text(json.dumps(payload, sort_keys=True), encoding="utf-8")


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    path.write_text(
        "".join(json.dumps(row, sort_keys=True) + "\n" for row in rows),
        encoding="utf-8",
    )


def fixture(root: Path) -> dict:
    package = root / "adj-package"
    package.mkdir()
    items = [
        {
            "evidence": [],
            "family": "boundary",
            "labels": ["same_identity", "different_identity", "uncertain"],
            "review_id": "adjudication-01",
            "review_order": 1,
        },
        {
            "evidence": [],
            "family": "integrity",
            "labels": ["pure_track", "impure_track", "uncertain"],
            "review_id": "adjudication-02",
            "review_order": 2,
        },
    ]
    _write_json(package / "review_items.json", items)
    binding = sha256_file(package / "review_items.json")
    (package / "index.html").write_text(binding, encoding="utf-8")
    _write_jsonl(
        package / "private_manifest.jsonl",
        [
            {
                "family": "boundary",
                "review_id": "adjudication-01",
                "review_order": 1,
                "source_package": "review-lineage",
                "source_review_id": "atom-x",
            },
            {
                "family": "integrity",
                "review_id": "adjudication-02",
                "review_order": 2,
                "source_package": "review-localized",
                "source_review_id": "integrity-y",
            },
        ],
    )
    _write_json(
        package / "manifest.json",
        {
            "advisory_only": True,
            "binding_sha256": binding,
            "outputs": {
                "index.html": sha256_file(package / "index.html"),
                "private_manifest.jsonl": sha256_file(package / "private_manifest.jsonl"),
                "review_items.json": sha256_file(package / "review_items.json"),
            },
            "review_cases": 2,
            "schema_version": 1,
        },
    )
    reconciliation = root / "recon"
    reconciliation.mkdir()
    _write_jsonl(
        reconciliation / "disagreements.jsonl",
        [
            {
                "first_label": "same_identity",
                "review_id": "atom-x",
                "review_order": 3,
                "second_label": "uncertain",
            }
        ],
    )
    localized = root / "packages" / "review-localized"
    localized.mkdir(parents=True)
    _write_json(
        localized / "manifest.json",
        {"advisory_only": True, "binding_sha256": "c" * 64},
    )
    _write_json(
        localized / "review_items.json",
        [
            {"review_id": "integrity-y", "review_order": 2},
            {"review_id": "integrity-z", "review_order": 1},
        ],
    )
    return {"binding": binding, "package": package, "reconciliation": reconciliation}


def decisions(binding: str) -> list[dict]:
    return [
        {
            "label": "different_identity",
            "review_id": "adjudication-01",
            "review_order": 1,
            "review_seconds": 9,
            "reviewer": "owner_adjudication",
            "schema_version": 1,
            "source_binding_sha256": binding,
        },
        {
            "label": "pure_track",
            "review_id": "adjudication-02",
            "review_order": 2,
            "review_seconds": 4,
            "reviewer": "owner_adjudication",
            "schema_version": 1,
            "source_binding_sha256": binding,
        },
    ]


def run(tmp_path: Path, rows: list[dict], fx: dict) -> dict:
    decisions_path = tmp_path / "decisions.jsonl"
    _write_jsonl(decisions_path, rows)
    return finalize_adjudication(
        package=fx["package"],
        decisions_path=decisions_path,
        reconciliation_dirs=[("lineage-followup", fx["reconciliation"])],
        review_packages=tmp_path / "packages",
        output=tmp_path / "out",
    )


def test_finalize_success(tmp_path: Path) -> None:
    fx = fixture(tmp_path)
    report = run(tmp_path, decisions(fx["binding"]), fx)
    assert report["summary"] == {
        "adjudicated": 2,
        "derived_first_review": 1,
        "held_uncertain": 0,
        "questions": 2,
    }
    derived = [
        json.loads(line)
        for line in (tmp_path / "out" / "derived_first_review_decisions.jsonl")
        .read_text()
        .splitlines()
    ]
    assert derived[0]["review_id"] == "integrity-y"
    assert derived[0]["review_order"] == 2
    assert derived[0]["source_binding_sha256"] == "c" * 64
    submitted = (tmp_path / "out" / "submitted_decisions.jsonl").read_bytes()
    assert submitted == (tmp_path / "decisions.jsonl").read_bytes()


def test_uncertain_is_held(tmp_path: Path) -> None:
    fx = fixture(tmp_path)
    rows = decisions(fx["binding"])
    rows[0]["label"] = "uncertain"
    report = run(tmp_path, rows, fx)
    assert report["summary"]["held_uncertain"] == 1
    assert report["questions"][0]["gold_eligible"] is False


def test_wrong_binding_fails(tmp_path: Path) -> None:
    fx = fixture(tmp_path)
    with pytest.raises(ValueError, match="invalid adjudication decision"):
        run(tmp_path, decisions("d" * 64), fx)


def test_missing_answer_fails(tmp_path: Path) -> None:
    fx = fixture(tmp_path)
    with pytest.raises(ValueError, match="does not answer every question"):
        run(tmp_path, decisions(fx["binding"])[:1], fx)


def test_label_outside_allowed_set_fails(tmp_path: Path) -> None:
    fx = fixture(tmp_path)
    rows = decisions(fx["binding"])
    rows[0]["label"] = "pure_track"
    with pytest.raises(ValueError, match="invalid adjudication decision"):
        run(tmp_path, rows, fx)


def test_output_must_not_exist(tmp_path: Path) -> None:
    fx = fixture(tmp_path)
    (tmp_path / "out").mkdir()
    with pytest.raises(FileExistsError):
        run(tmp_path, decisions(fx["binding"]), fx)
