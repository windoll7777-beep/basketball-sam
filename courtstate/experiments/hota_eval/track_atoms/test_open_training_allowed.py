from __future__ import annotations

import json
from pathlib import Path

import pytest

from detect_track_atom_boundaries import sha256_file
from open_training_allowed import open_training_allowed


def _write_json(path: Path, payload: object) -> None:
    path.write_text(json.dumps(payload, sort_keys=True), encoding="utf-8")


def fixture(root: Path) -> Path:
    source = root / "source-pkg"
    source.mkdir()
    ledger = source / "private_pairs.jsonl"
    ledger.write_text(
        json.dumps({"pair_id": "p1", "training_allowed": False}, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    _write_json(
        source / "manifest.json",
        {
            "gold_eligible": True,
            "outputs": {"private_pairs.jsonl": sha256_file(ledger)},
            "review_tier": "independent_dual_review",
            "training_allowed": False,
        },
    )
    _write_json(source / "evaluation.json", {"training_allowed": False})
    seed = root / "seed"
    seed.mkdir()
    seed_ledger = seed / "private_pairs.jsonl"
    seed_ledger.write_text(
        json.dumps({"pair_id": "p1", "training_allowed": False}, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    _write_json(
        seed / "manifest.json",
        {
            "inputs": {
                "sources": [
                    {
                        "evaluation": {
                            "path": str(source / "evaluation.json"),
                            "sha256": sha256_file(source / "evaluation.json"),
                        },
                        "game_id": "g1",
                        "manifest": {
                            "path": str(source / "manifest.json"),
                            "sha256": sha256_file(source / "manifest.json"),
                        },
                        "private_cases": {
                            "path": str(ledger),
                            "sha256": sha256_file(ledger),
                        },
                    }
                ]
            },
            "outputs": {"private_pairs.jsonl": sha256_file(seed_ledger)},
            "training_allowed": False,
        },
    )
    return seed


def test_open_flips_everything_and_rebinds(tmp_path: Path) -> None:
    seed = fixture(tmp_path)
    open_training_allowed(seed=seed, approved_by="owner", note="Gate 7/8 后批准")
    manifest = json.loads((seed / "manifest.json").read_text())
    assert manifest["training_allowed"] is True
    assert manifest["training_allowed_decision"]["approved_by"] == "owner"
    pair = json.loads((seed / "private_pairs.jsonl").read_text().strip())
    assert pair["training_allowed"] is True
    source = manifest["inputs"]["sources"][0]
    source_manifest = json.loads(Path(source["manifest"]["path"]).read_text())
    assert source_manifest["training_allowed"] is True
    assert source["manifest"]["sha256"] == sha256_file(
        Path(source["manifest"]["path"])
    )
    assert source_manifest["outputs"]["private_pairs.jsonl"] == sha256_file(
        Path(source["private_cases"]["path"])
    )
    source_eval = json.loads(Path(source["evaluation"]["path"]).read_text())
    assert source_eval["training_allowed"] is True
    assert source["evaluation"]["sha256"] == sha256_file(
        Path(source["evaluation"]["path"])
    )
    ledger_row = json.loads(Path(source["private_cases"]["path"]).read_text().strip())
    assert ledger_row["training_allowed"] is True
    assert source["private_cases"]["sha256"] == sha256_file(
        Path(source["private_cases"]["path"])
    )
    record = json.loads((seed / "training-decision-v1.json").read_text())
    assert record["approved_by"] == "owner"


def test_refuses_second_open(tmp_path: Path) -> None:
    seed = fixture(tmp_path)
    open_training_allowed(seed=seed, approved_by="owner", note="first")
    with pytest.raises(ValueError, match="not closed"):
        open_training_allowed(seed=seed, approved_by="owner", note="second")


def test_refuses_tampered_source(tmp_path: Path) -> None:
    seed = fixture(tmp_path)
    ledger = tmp_path / "source-pkg" / "private_pairs.jsonl"
    ledger.write_text(ledger.read_text() + " \n", encoding="utf-8")
    with pytest.raises(ValueError, match="checksum mismatch"):
        open_training_allowed(seed=seed, approved_by="owner", note="x")
