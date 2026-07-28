from __future__ import annotations

import json
import tempfile
from pathlib import Path

from build_simple_atom_review import build_package
from evaluate_blind_candidate_review import build_audit
from test_build_simple_atom_review import write_fixture
from test_reconcile_simple_atom_review import write_decisions


def prepare(root: Path) -> tuple[Path, Path, Path, Path]:
    tracklets, _, frames = write_fixture(root)
    gap = root / "gap.json"
    gap.write_text(
        json.dumps(
            {
                "summary": {"gap_events": 2, "boundary_candidates": 1},
                "events": [
                    {
                        "tracklet_key": "0:1",
                        "left_frame": 3,
                        "right_frame": 5,
                        "boundary_candidate": True,
                        "score": 0.7,
                    },
                    {
                        "tracklet_key": "0:1",
                        "left_frame": 4,
                        "right_frame": 6,
                        "boundary_candidate": False,
                        "score": 0.2,
                    },
                ],
            }
        ),
        encoding="utf-8",
    )
    continuous = root / "continuous.json"
    continuous.write_text(
        json.dumps(
            {
                "summary": {"boundary_candidates_after_suppression": 1},
                "candidates": [
                    {
                        "tracklet_key": "0:1",
                        "split_after_frame": 5,
                        "left_stable_frame": 5,
                        "right_stable_frame": 6,
                        "boundary_candidate": True,
                        "score": 0.8,
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    package = root / "package"
    build_package(
        tracklets,
        [gap, continuous],
        frames,
        package,
        2,
        candidate_only=True,
    )
    decisions = root / "decisions.jsonl"
    write_decisions(package, decisions, ["same_identity", "uncertain"])
    return package, decisions, gap, continuous


def test_single_review_audit_is_provisional_and_deterministic() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        package, decisions, gap, continuous = prepare(root)
        first = root / "first"
        second = root / "second"
        first_manifest = build_audit(package, decisions, gap, continuous, first)
        second_manifest = build_audit(package, decisions, gap, continuous, second)
        assert first_manifest == second_manifest
        for name in (
            "submitted_decisions.jsonl",
            "candidate_precision_audit.json",
            "manifest.json",
        ):
            assert (first / name).read_bytes() == (second / name).read_bytes()
        report = json.loads(
            (first / "candidate_precision_audit.json").read_text(encoding="utf-8")
        )
        assert report["provisional_single_review"] is True
        assert report["gold_eligible"] is False
        assert report["overall"]["reviewed_candidates"] == 2
        assert report["overall"]["eligible_candidates"] == 1
        assert report["overall"]["tp"] == 0
        assert report["overall"]["fp"] == 1
        assert report["overall"]["excluded_uncertain"] == 1
        assert report["overall"]["candidate_precision"] == 0.0
        assert report["overall"]["recall"] is None


def test_wrong_prediction_binding_fails_closed() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        package, decisions, gap, continuous = prepare(root)
        continuous.write_text(
            continuous.read_text(encoding="utf-8") + "\n", encoding="utf-8"
        )
        try:
            build_audit(package, decisions, gap, continuous, root / "output")
        except ValueError as error:
            assert "do not match review-package ledger bindings" in str(error)
        else:
            raise AssertionError("changed prediction report was accepted")


if __name__ == "__main__":
    test_single_review_audit_is_provisional_and_deterministic()
    test_wrong_prediction_binding_fails_closed()
    print("OK: 2 blind candidate-review evaluation tests passed")
