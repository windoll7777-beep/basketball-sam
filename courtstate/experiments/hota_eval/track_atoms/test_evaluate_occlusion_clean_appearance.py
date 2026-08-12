from evaluate_occlusion_clean_appearance import _ranking_metrics


def test_ranking_metrics_preserve_unknown_and_topk() -> None:
    ranked = {
        "a": [
            {"gold_relation": "unknown_or_outside"},
            {"gold_relation": "same_identity"},
        ],
        "b": [
            {"gold_relation": "same_identity"},
            {"gold_relation": "different_identity"},
        ],
        "c": [{"gold_relation": "different_identity"}],
    }
    assert _ranking_metrics(ranked) == {
        "eligible_events_with_same_candidate": 2,
        "top1_same": 1,
        "top1_reviewed_different": 0,
        "top1_unknown": 1,
        "top2_contains_same": 2,
    }
