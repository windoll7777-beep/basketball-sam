from __future__ import annotations

import json
import tempfile
from pathlib import Path

from evaluate_atom_boundary_detectors import build_report, evaluate


def fixture() -> tuple[dict, dict, dict]:
    gold = {
        "events": [
            {
                "tracklet_key": "0:1",
                "left_frame": 1,
                "right_frame": 3,
                "label": "different_identity",
                "gold_eligible": True,
            },
            {
                "tracklet_key": "0:1",
                "left_frame": 3,
                "right_frame": 5,
                "label": "different_identity",
                "gold_eligible": True,
            },
            {
                "tracklet_key": "0:2",
                "left_frame": 4,
                "right_frame": 6,
                "label": "same_identity",
                "gold_eligible": True,
            },
            {
                "tracklet_key": "0:3",
                "split_after_frame": 8,
                "label": "different_identity",
                "gold_eligible": True,
            },
            {
                "tracklet_key": "0:4",
                "split_after_frame": 9,
                "label": "same_identity",
                "gold_eligible": True,
            },
            {
                "tracklet_key": "0:5",
                "split_after_frame": 10,
                "label": "uncertain",
                "gold_eligible": False,
            },
        ]
    }
    gap = {
        "parameters": {"score_threshold": 0.55},
        "summary": {"gap_events": 3, "boundary_candidates": 1},
        "events": [
            {
                "tracklet_key": "0:1",
                "left_frame": 1,
                "right_frame": 3,
                "boundary_candidate": True,
                "score": 0.8,
            },
            {
                "tracklet_key": "0:1",
                "left_frame": 3,
                "right_frame": 5,
                "boundary_candidate": False,
                "score": 0.4,
            },
            {
                "tracklet_key": "0:2",
                "left_frame": 4,
                "right_frame": 6,
                "boundary_candidate": False,
                "score": 0.2,
            },
        ],
    }
    continuous = {
        "parameters": {"score_threshold": 0.55},
        "summary": {
            "boundary_candidates_after_suppression": 3,
            "evaluated_contiguous_splits": 99,
        },
        "candidates": [
            {
                "tracklet_key": "0:3",
                "split_after_frame": 8,
                "boundary_candidate": True,
                "score": 0.9,
            },
            {
                "tracklet_key": "0:4",
                "split_after_frame": 9,
                "boundary_candidate": True,
                "score": 0.8,
            },
            {
                "tracklet_key": "0:5",
                "split_after_frame": 10,
                "boundary_candidate": True,
                "score": 0.7,
            },
        ],
    }
    return gold, gap, continuous


def test_metrics_respect_scope_and_uncertain() -> None:
    gold, gap, continuous = fixture()
    report = evaluate(gold, gap, continuous)
    assert report["gap"]["summary"] == {
        "reviewed_events": 3,
        "eligible_events": 3,
        "tp": 1,
        "fp": 0,
        "fn": 1,
        "tn": 1,
        "excluded_ineligible": 0,
        "precision": 1.0,
        "recall": 0.5,
        "f1": 0.666667,
        "detector_gap_events": 3,
        "detector_candidates": 1,
        "metric_scope": "precision covers all detector candidates; recall covers reviewed known positives only",
        "status": "advisory_only_recall_gate_failed",
    }
    assert report["gap"]["detector_parameters"] == {"score_threshold": 0.55}
    assert report["gap"]["detector_input_summary"] == {
        "gap_events": 3,
        "boundary_candidates": 1,
    }
    continuous_summary = report["continuous"]["summary"]
    assert continuous_summary["tp"] == 1
    assert continuous_summary["fp"] == 1
    assert continuous_summary["excluded_ineligible"] == 1
    assert continuous_summary["precision"] == 0.5
    assert continuous_summary["recall"] is None
    assert continuous_summary["f1"] is None


def test_unreviewed_candidate_fails_closed() -> None:
    gold, gap, continuous = fixture()
    gap["events"].append(
        {
            "tracklet_key": "0:9",
            "left_frame": 20,
            "right_frame": 22,
            "boundary_candidate": True,
        }
    )
    gap["summary"]["boundary_candidates"] = 2
    gap["summary"]["gap_events"] = 4
    try:
        evaluate(gold, gap, continuous)
    except ValueError as error:
        assert "lack final review" in str(error)
    else:
        raise AssertionError("unreviewed gap candidate was accepted")


def test_continuous_candidate_flag_fails_closed() -> None:
    gold, gap, continuous = fixture()
    continuous["candidates"][0]["boundary_candidate"] = False
    try:
        evaluate(gold, gap, continuous)
    except ValueError as error:
        assert "must all be marked" in str(error)
    else:
        raise AssertionError("non-candidate row was accepted in continuous candidates")


def test_report_is_deterministic_and_content_bound() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        gold, gap, continuous = fixture()
        paths = {}
        for name, payload in (("gold", gold), ("gap", gap), ("continuous", continuous)):
            path = root / f"{name}.json"
            path.write_text(json.dumps(payload), encoding="utf-8")
            paths[name] = path
        first = root / "first.json"
        second = root / "second.json"
        build_report(paths["gold"], paths["gap"], paths["continuous"], first)
        build_report(paths["gold"], paths["gap"], paths["continuous"], second)
        assert first.read_bytes() == second.read_bytes()
        report = json.loads(first.read_text(encoding="utf-8"))
        assert len(report["inputs"]["gold_ledger"]["sha256"]) == 64


if __name__ == "__main__":
    test_metrics_respect_scope_and_uncertain()
    test_unreviewed_candidate_fails_closed()
    test_continuous_candidate_flag_fails_closed()
    test_report_is_deterministic_and_content_bound()
    print("OK: 4 final boundary-detector evaluation tests passed")
