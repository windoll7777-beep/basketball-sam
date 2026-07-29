from __future__ import annotations

import json
import tempfile
from pathlib import Path

from build_impure_track_boundary_review import select_candidates
from detect_track_atom_boundaries import sha256_file
from evaluate_impure_track_boundary_review import (
    evaluate,
    load_quality_notes,
    load_selection_scope,
    relabel_boundary_pair_units,
)


def integrity_report() -> dict:
    return {
        "provisional_single_review": True,
        "tracks": [
            {"tracklet_key": "0:1", "label": "impure_track"},
            {"tracklet_key": "0:2", "label": "impure_track"},
            {"tracklet_key": "0:3", "label": "pure_track"},
            {"tracklet_key": "0:4", "label": "uncertain"},
        ],
    }


def test_selection_is_label_informed_and_preserves_unresolved() -> None:
    gap = {
        "events": [
            {
                "tracklet_key": "0:1",
                "left_frame": 3,
                "right_frame": 7,
                "boundary_candidate": True,
            },
            {
                "tracklet_key": "0:2",
                "left_frame": 4,
                "right_frame": 6,
                "boundary_candidate": False,
            },
            {
                "tracklet_key": "0:3",
                "left_frame": 8,
                "right_frame": 10,
                "boundary_candidate": True,
            },
        ]
    }
    continuous = {"candidates": []}
    report = select_candidates(integrity_report(), gap, continuous)
    assert report["label_informed_selection"] is True
    assert report["held_out_evaluation"] is False
    assert report["summary"] == {
        "impure_tracks": 2,
        "selected_candidates": 1,
        "tracks_with_candidates": 1,
        "unresolved_impure_tracks": 1,
    }
    assert report["events"][0]["source_detector"] == "gap"
    assert report["unresolved_impure_track_keys"] == ["0:2"]


def test_selection_combines_gap_and_continuous_candidates() -> None:
    gap = {
        "events": [
            {
                "tracklet_key": "0:1",
                "left_frame": 3,
                "right_frame": 7,
                "boundary_candidate": True,
            }
        ]
    }
    continuous = {
        "candidates": [
            {
                "tracklet_key": "0:2",
                "split_after_frame": 9,
                "left_stable_frame": 7,
                "right_stable_frame": 12,
                "boundary_candidate": True,
            }
        ]
    }
    report = select_candidates(integrity_report(), gap, continuous)
    assert report["summary"]["selected_candidates"] == 2
    assert report["summary"]["unresolved_impure_tracks"] == 0
    assert {event["source_detector"] for event in report["events"]} == {
        "gap",
        "continuous",
    }


def test_evaluation_stays_provisional_after_localization() -> None:
    private_rows = [
        {
            "review_id": "a",
            "review_order": 1,
            "tracklet_key": "0:1",
            "event_kind": "contiguous_boundary",
            "left_anchor": 7,
            "right_anchor": 12,
            "source_event": {
                "split_after_frame": 9,
                "source_detector": "continuous",
            },
        },
        {
            "review_id": "b",
            "review_order": 2,
            "tracklet_key": "0:2",
            "event_kind": "gap_boundary",
            "left_anchor": 3,
            "right_anchor": 7,
            "source_event": {
                "left_frame": 3,
                "right_frame": 7,
                "source_detector": "gap",
            },
        },
    ]
    decisions = [
        {
            "review_id": "a",
            "label": "different_identity",
            "review_seconds": 3,
        },
        {"review_id": "b", "label": "same_identity", "review_seconds": 2},
    ]
    report = evaluate(private_rows, decisions)
    assert report["summary"]["tracks_with_localized_candidate_boundary"] == 1
    assert report["summary"]["tracks_still_unlocalized"] == 1
    assert report["summary"]["detector_boundary_recall"] is None
    assert report["gold_eligible"] is False
    assert report["training_allowed"] is False


def test_selection_scope_is_bound_and_label_informed() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        selection_path = root / "selection.json"
        selection = {
            "review_mode": "impure_track_candidate_boundary_localization",
            "label_informed_selection": True,
            "held_out_evaluation": False,
            "impure_track_keys": ["0:1", "0:2"],
            "unresolved_impure_track_keys": ["0:2"],
            "events": [
                {
                    "tracklet_key": "0:1",
                    "boundary_candidate": True,
                    "localization_reason": (
                        "candidate_on_owner_marked_impure_track"
                    ),
                    "source_detector": "continuous",
                }
            ],
        }
        selection_path.write_text(json.dumps(selection), encoding="utf-8")
        manifest = {
            "inputs": {
                "ledgers": [
                    {
                        "path": str(selection_path),
                        "sha256": sha256_file(selection_path),
                    }
                ]
            }
        }
        private_rows = [{"source_event": selection["events"][0]}]
        scope = load_selection_scope(manifest, private_rows)
        assert scope["review_mode"] == "impure_track_candidate_boundary_localization"
        assert scope["impure_track_keys"] == ["0:1", "0:2"]
        assert scope["unresolved_impure_track_keys"] == ["0:2"]


def test_adjacent_selection_scope_is_distinct_from_detector_candidates() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        selection_path = root / "selection.json"
        event = {
            "tracklet_key": "atom-short",
            "split_after_frame": 4,
            "left_stable_frame": 4,
            "right_stable_frame": 5,
            "boundary_pair": True,
            "localization_reason": (
                "exhaustive_adjacent_pair_on_owner_marked_impure_track"
            ),
            "source_detector": "exhaustive_adjacent",
        }
        selection = {
            "review_mode": "impure_track_adjacent_boundary_localization",
            "label_informed_selection": True,
            "held_out_evaluation": False,
            "impure_track_keys": ["atom-short"],
            "unresolved_impure_track_keys": [],
            "events": [event],
        }
        selection_path.write_text(json.dumps(selection), encoding="utf-8")
        manifest = {
            "inputs": {
                "ledgers": [
                    {
                        "path": str(selection_path),
                        "sha256": sha256_file(selection_path),
                    }
                ]
            }
        }
        scope = load_selection_scope(manifest, [{"source_event": event}])
        assert scope["review_mode"] == "impure_track_adjacent_boundary_localization"
        assert scope["impure_track_keys"] == ["atom-short"]


def test_adjacent_report_units_do_not_claim_detector_candidates() -> None:
    report = evaluate(
        [
            {
                "review_id": "a",
                "review_order": 1,
                "tracklet_key": "atom-short",
                "event_kind": "contiguous_boundary",
                "left_anchor": 4,
                "right_anchor": 5,
                "source_event": {
                    "split_after_frame": 4,
                    "source_detector": "exhaustive_adjacent",
                },
            }
        ],
        [{"review_id": "a", "label": "different_identity", "review_seconds": 2}],
    )
    relabel_boundary_pair_units(report)
    assert report["summary"]["reviewed_boundary_pairs"] == 1
    assert report["summary"]["different_boundary_pairs"] == 1
    assert "reviewed_candidates" not in report["summary"]
    assert report["tracks"][0]["status"] == "boundary_pair_localized"
    assert report["summary"]["detector_boundary_recall"] is None


def test_quality_notes_only_bind_to_uncertain_decisions() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        path = root / "notes.json"
        path.write_text(
            json.dumps(
                {
                    "schema_version": 1,
                    "source_binding_sha256": "binding",
                    "submitted_decisions_sha256": "decisions",
                    "notes": [
                        {
                            "review_id": "a",
                            "reason_codes": [
                                "box_not_attached_to_single_person",
                                "front_back_ownership_ambiguous",
                            ],
                            "comment_zh": "框内前后人物归属不清。",
                        }
                    ],
                }
            ),
            encoding="utf-8",
        )
        notes = load_quality_notes(
            path,
            [{"review_id": "a", "label": "uncertain"}],
            "binding",
            "decisions",
        )
        assert notes["a"]["reason_codes"] == [
            "box_not_attached_to_single_person",
            "front_back_ownership_ambiguous",
        ]


if __name__ == "__main__":
    test_selection_is_label_informed_and_preserves_unresolved()
    test_selection_combines_gap_and_continuous_candidates()
    test_evaluation_stays_provisional_after_localization()
    test_selection_scope_is_bound_and_label_informed()
    test_adjacent_selection_scope_is_distinct_from_detector_candidates()
    test_adjacent_report_units_do_not_claim_detector_candidates()
    test_quality_notes_only_bind_to_uncertain_decisions()
    print("OK: 7 impure-track boundary localization tests passed")
