from __future__ import annotations

import json
import tempfile
from pathlib import Path

from build_simple_atom_review import build_package
from reconcile_simple_atom_review import build_reconciliation, validate_inputs
from test_build_simple_atom_review import write_fixture


def write_decisions(package: Path, output: Path, labels: list[str]) -> None:
    manifest = json.loads((package / "manifest.json").read_text(encoding="utf-8"))
    items = json.loads((package / "review_items.json").read_text(encoding="utf-8"))
    rows = []
    for item, label in zip(items, labels):
        rows.append({
            "schema_version": 1,
            "review_id": item["review_id"],
            "review_order": item["review_order"],
            "label": label,
            "reviewer": "owner_second_review",
            "review_seconds": 3,
            "source_binding_sha256": manifest["binding_sha256"],
        })
    output.write_text(
        "".join(json.dumps(row, sort_keys=True) + "\n" for row in rows),
        encoding="utf-8",
    )


def prepare(root: Path) -> tuple[Path, Path]:
    tracklets, ledgers, frames = write_fixture(root)
    package = root / "package"
    build_package(tracklets, ledgers, frames, package, 2)
    decisions = root / "decisions.jsonl"
    write_decisions(package, decisions, ["same_identity", "uncertain"])
    return package, decisions


def test_reconciliation_is_conservative_and_deterministic() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        package, decisions = prepare(root)
        first = root / "first"
        second = root / "second"
        first_manifest = build_reconciliation(package, decisions, first)
        second_manifest = build_reconciliation(package, decisions, second)
        assert first_manifest == second_manifest
        assert first_manifest["summary"] == {
            "agreements": 1,
            "disagreements": 1,
            "gold_eligible": 1,
            "keep_connected": 1,
            "review_cases": 2,
            "split": 1,
        }
        for name in (
            "submitted_decisions.jsonl",
            "reconciliation.json",
            "conservative_boundary_ledger.json",
            "disagreement_ledger.json",
            "manifest.json",
        ):
            assert (first / name).read_bytes() == (second / name).read_bytes()

        report = json.loads((first / "reconciliation.json").read_text(encoding="utf-8"))
        assert report["cases"][1]["status"] == "disagreement"
        assert report["cases"][1]["resolved_label"] == "uncertain"
        assert report["cases"][1]["atom_boundary_action"] == "split"
        assert report["cases"][1]["gold_eligible"] is False
        ledger = json.loads((first / "disagreement_ledger.json").read_text(encoding="utf-8"))
        assert len(ledger["events"]) == 1
        assert "label" not in ledger["events"][0]


def test_invalid_decisions_fail_closed() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        package, decisions = prepare(root)
        original = decisions.read_text(encoding="utf-8").splitlines()
        bad_cases = {
            "missing": original[:1],
            "duplicate": [original[0], original[0]],
            "wrong_binding": [
                json.dumps({**json.loads(original[0]), "source_binding_sha256": "0" * 64}),
                original[1],
            ],
            "invalid_label": [
                json.dumps({**json.loads(original[0]), "label": "guess"}),
                original[1],
            ],
        }
        for name, lines in bad_cases.items():
            bad = root / f"{name}.jsonl"
            bad.write_text("\n".join(lines) + "\n", encoding="utf-8")
            try:
                validate_inputs(package, bad)
            except ValueError:
                pass
            else:
                raise AssertionError(f"{name} decisions were accepted")

        review_items_path = package / "review_items.json"
        original_items = review_items_path.read_bytes()
        review_items_path.write_bytes(original_items + b"\n")
        try:
            validate_inputs(package, decisions)
        except ValueError as error:
            assert "checksum mismatch" in str(error)
        else:
            raise AssertionError("tampered review package was accepted")
        finally:
            review_items_path.write_bytes(original_items)


if __name__ == "__main__":
    test_reconciliation_is_conservative_and_deterministic()
    test_invalid_decisions_fail_closed()
    print("OK: 2 simple atom-review reconciliation tests passed")
