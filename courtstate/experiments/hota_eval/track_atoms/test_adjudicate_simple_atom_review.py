from __future__ import annotations

import json
import tempfile
from pathlib import Path

from adjudicate_simple_atom_review import build_adjudication
from build_simple_atom_review import build_package
from reconcile_simple_atom_review import build_reconciliation
from test_build_simple_atom_review import write_fixture
from test_reconcile_simple_atom_review import write_decisions


def prepare(root: Path) -> tuple[Path, Path, Path]:
    tracklets, ledgers, frames = write_fixture(root)
    package = root / "package"
    build_package(tracklets, ledgers, frames, package, 2)
    second_decisions = root / "second.jsonl"
    write_decisions(package, second_decisions, ["same_identity", "uncertain"])
    prior_result = root / "prior-result"
    build_reconciliation(package, second_decisions, prior_result)

    disagreement_package = root / "disagreement-package"
    build_package(
        tracklets,
        [prior_result / "disagreement_ledger.json"],
        frames,
        disagreement_package,
        2,
    )
    adjudication_decisions = root / "adjudication.jsonl"
    write_decisions(disagreement_package, adjudication_decisions, ["different_identity"])
    return disagreement_package, adjudication_decisions, prior_result


def test_adjudication_finalizes_only_clear_labels() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        package, decisions, prior_result = prepare(root)
        first = root / "first"
        second = root / "second"
        first_manifest = build_adjudication(package, decisions, prior_result, first)
        second_manifest = build_adjudication(package, decisions, prior_result, second)
        assert first_manifest == second_manifest
        assert first_manifest["summary"] == {
            "adjudicated": 1,
            "different_identity": 1,
            "gold_eligible": 2,
            "keep_connected": 1,
            "remains_uncertain": 0,
            "resolved": 1,
            "review_cases": 2,
            "same_identity": 1,
            "split": 1,
            "uncertain": 0,
        }
        for name in (
            "submitted_adjudication.jsonl",
            "adjudication.json",
            "final_boundary_ledger.json",
            "manifest.json",
        ):
            assert (first / name).read_bytes() == (second / name).read_bytes()
        report = json.loads((first / "adjudication.json").read_text(encoding="utf-8"))
        assert report["cases"][0]["first_review_label"] == "different_identity"
        assert report["cases"][0]["second_review_label"] == "uncertain"
        assert report["cases"][0]["adjudication_label"] == "different_identity"
        assert report["cases"][0]["gold_eligible"] is True
        ledger = json.loads((first / "final_boundary_ledger.json").read_text(encoding="utf-8"))
        assert all(event["gold_eligible"] is True for event in ledger["events"])


def test_uncertain_adjudication_stays_ineligible() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        package, decisions, prior_result = prepare(root)
        write_decisions(package, decisions, ["uncertain"])
        manifest = build_adjudication(package, decisions, prior_result, root / "result")
        assert manifest["summary"]["gold_eligible"] == 1
        assert manifest["summary"]["remains_uncertain"] == 1
        assert manifest["summary"]["split"] == 1
        ledger = json.loads(
            (root / "result" / "final_boundary_ledger.json").read_text(encoding="utf-8")
        )
        assert sum(event["gold_eligible"] is False for event in ledger["events"]) == 1


def test_tampered_prior_result_fails_closed() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        package, decisions, prior_result = prepare(root)
        ledger = prior_result / "conservative_boundary_ledger.json"
        ledger.write_bytes(ledger.read_bytes() + b"\n")
        try:
            build_adjudication(package, decisions, prior_result, root / "result")
        except ValueError as error:
            assert "checksum mismatch" in str(error)
        else:
            raise AssertionError("tampered prior result was accepted")


if __name__ == "__main__":
    test_adjudication_finalizes_only_clear_labels()
    test_uncertain_adjudication_stays_ineligible()
    test_tampered_prior_result_fails_closed()
    print("OK: 3 simple atom-review adjudication tests passed")
