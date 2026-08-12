from evaluate_occlusion_clean_appearance import _distribution, _pair_auc, _ranking_metrics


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


def test_distribution_and_pair_auc_do_not_masquerade_as_accuracy() -> None:
    assert _distribution([0.1, 0.5, 0.9]) == {
        "count": 3, "maximum": 0.9, "median": 0.5, "minimum": 0.1
    }
    assert _pair_auc([0.8, 0.6], [0.7, 0.5]) == 0.75
    assert _pair_auc([], [0.5]) is None
