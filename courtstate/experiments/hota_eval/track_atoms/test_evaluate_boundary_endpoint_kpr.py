from __future__ import annotations

from evaluate_boundary_endpoint_kpr import aggregate_side, evaluate, rank_auc


def embedding(sample_id: str, vector: list[float], quality: float = 1.0) -> dict:
    return {
        "sample_id": sample_id,
        "embedding": [vector, vector],
        "visibility_scores": [1.0, 0.5],
        "quality_score": quality,
        "target_prompt_available": True,
    }


def fixtures() -> tuple[list[dict], list[dict], list[dict]]:
    sample_ids = ["same-l", "same-r", "diff-l", "diff-r", "unc-l", "unc-r"]
    samples = [{"sample_id": sample_id} for sample_id in sample_ids]
    cases = [
        {
            "case_id": "a",
            "event_key": "gap|0:1|1|3",
            "event_kind": "gap",
            "label": "same_identity",
            "gold_eligible": True,
            "detector_outcome": "tn",
            "primary_error": False,
            "left_sample_ids": ["same-l"],
            "right_sample_ids": ["same-r"],
        },
        {
            "case_id": "b",
            "event_key": "gap|0:2|1|3",
            "event_kind": "gap",
            "label": "different_identity",
            "gold_eligible": True,
            "detector_outcome": "fn",
            "primary_error": True,
            "left_sample_ids": ["diff-l"],
            "right_sample_ids": ["diff-r"],
        },
        {
            "case_id": "c",
            "event_key": "continuous|0:3|1",
            "event_kind": "continuous",
            "label": "uncertain",
            "gold_eligible": False,
            "detector_outcome": "excluded_ineligible",
            "primary_error": False,
            "left_sample_ids": ["unc-l"],
            "right_sample_ids": ["unc-r"],
        },
    ]
    embeddings = [
        embedding("same-l", [1.0, 0.0]),
        embedding("same-r", [1.0, 0.0]),
        embedding("diff-l", [1.0, 0.0]),
        embedding("diff-r", [0.0, 1.0]),
        embedding("unc-l", [1.0, 0.0]),
        embedding("unc-r", [0.5, 0.5]),
    ]
    return samples, cases, embeddings


def test_complete_separation_proposes_window_4_threshold() -> None:
    samples, cases, embeddings = fixtures()
    report = evaluate(samples, cases, embeddings)
    summary = report["summary"]
    assert summary["cases"] == 3
    assert summary["eligible_cases"] == 2
    assert summary["uncertain_cases"] == 1
    assert summary["change_rank_auc"] == 1.0
    assert summary["complete_same_different_separation"] is True
    assert summary["proposed_window_4_threshold"] == 0.5
    assert summary["all_endpoint_prompts_available"] is True
    assert summary["status"] == "eligible_to_freeze_for_window_4"


def test_missing_embedding_fails_closed() -> None:
    samples, cases, embeddings = fixtures()
    try:
        evaluate(samples, cases, embeddings[:-1])
    except ValueError as error:
        assert "coverage mismatch" in str(error)
    else:
        raise AssertionError("incomplete embedding coverage was accepted")


def test_missing_target_prompt_blocks_threshold_freeze() -> None:
    samples, cases, embeddings = fixtures()
    embeddings[0]["target_prompt_available"] = False
    summary = evaluate(samples, cases, embeddings)["summary"]
    assert summary["complete_same_different_separation"] is True
    assert summary["all_endpoint_prompts_available"] is False
    assert summary["proposed_window_4_threshold"] is None
    assert summary["status"] == "development_signal_insufficient"


def test_quality_weighting_and_tied_auc() -> None:
    rows = {
        "weak": embedding("weak", [0.0, 1.0], 0.1),
        "strong": embedding("strong", [1.0, 0.0], 0.9),
    }
    aggregate = aggregate_side(["weak", "strong"], rows)
    assert aggregate is not None
    assert aggregate["embedding"][0, 0] > aggregate["embedding"][0, 1]
    assert rank_auc([0.5], [0.5]) == 0.5


if __name__ == "__main__":
    test_complete_separation_proposes_window_4_threshold()
    test_missing_embedding_fails_closed()
    test_missing_target_prompt_blocks_threshold_freeze()
    test_quality_weighting_and_tied_auc()
    print("OK: 4 boundary endpoint KPR evaluation tests passed")
