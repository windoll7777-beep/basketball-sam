from __future__ import annotations

from compare_generic_kpr_crossgame import compare


def reports() -> tuple[dict, dict]:
    window2_cases = [
        {
            "case_id": "w-same",
            "label": "same_identity",
            "gold_eligible": True,
            "anchor_distance": 0.30,
        },
        {
            "case_id": "w-diff-hard",
            "label": "different_identity",
            "gold_eligible": True,
            "anchor_distance": 0.15,
        },
        {
            "case_id": "w-diff-easy",
            "label": "different_identity",
            "gold_eligible": True,
            "anchor_distance": 0.50,
        },
        {
            "case_id": "w-uncertain",
            "label": "uncertain",
            "gold_eligible": False,
            "anchor_distance": 0.20,
        },
    ]
    window2 = {
        "advisory_only": True,
        "anchor_only": True,
        "pooling_contamination_excluded": True,
        "production_change_allowed": False,
        "training_allowed": False,
        "summary": {"eligible_cases": 3},
        "cases": window2_cases,
    }
    cba3_cases = [
        {
            "case_id": "c-same",
            "label": "same_identity",
            "single_anchor_distance": 0.20,
        },
        {
            "case_id": "c-diff",
            "label": "different_identity",
            "single_anchor_distance": 0.40,
        },
    ]
    cba3 = {
        "advisory_only": True,
        "provisional_single_review": True,
        "gold_eligible": False,
        "production_change_allowed": False,
        "training_allowed": False,
        "summary": {"eligible_relations": 2},
        "cases": cba3_cases,
    }
    return window2, cba3


def test_crossgame_overlap_rejects_standalone_threshold() -> None:
    window2, cba3 = reports()
    summary = compare(window2, cba3)["summary"]
    assert summary["metrics"]["cba3"]["complete_same_different_separation"] is True
    assert summary["metrics"]["window2"]["complete_same_different_separation"] is False
    assert summary["metrics"]["combined"]["complete_same_different_separation"] is False
    transfer = summary["cba3_threshold_transferred_to_window2"]
    assert transfer["diagnostic_threshold"] == 0.3
    assert transfer["false_negative"] == 1
    assert transfer["recall"] == 0.5
    assert summary["standalone_generic_kpr_rejected"] is True
    assert summary["proposed_production_threshold"] is None
    assert summary["generic_kpr_role"] == "weak_evidence_only"


def test_unsafe_or_count_mismatched_report_fails_closed() -> None:
    window2, cba3 = reports()
    window2["training_allowed"] = True
    try:
        compare(window2, cba3)
    except ValueError as error:
        assert "unsafe flags" in str(error)
    else:
        raise AssertionError("training-allowed input was accepted")
    window2, cba3 = reports()
    window2["anchor_only"] = False
    try:
        compare(window2, cba3)
    except ValueError as error:
        assert "exact anchors" in str(error)
    else:
        raise AssertionError("mixed-pool Window 2 input was accepted")
    window2, cba3 = reports()
    cba3["summary"]["eligible_relations"] = 99
    try:
        compare(window2, cba3)
    except ValueError as error:
        assert "count mismatch" in str(error)
    else:
        raise AssertionError("mismatched case count was accepted")


if __name__ == "__main__":
    test_crossgame_overlap_rejects_standalone_threshold()
    test_unsafe_or_count_mismatched_report_fails_closed()
    print("OK: 2 cross-game generic KPR comparison tests passed")
