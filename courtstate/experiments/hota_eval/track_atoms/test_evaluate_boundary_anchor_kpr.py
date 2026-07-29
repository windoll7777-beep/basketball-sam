from __future__ import annotations

from evaluate_boundary_anchor_kpr import evaluate


def embedding(sample_id: str, vector: list[float]) -> dict:
    return {
        "embedding": [vector, vector],
        "quality_score": 1.0,
        "sample_id": sample_id,
        "target_prompt_available": True,
        "visibility_scores": [1.0, 0.5],
    }


def test_gap_uses_exact_anchors_not_mixed_context() -> None:
    samples = [
        {"frame_idx": 1, "sample_id": "left-anchor"},
        {"frame_idx": 3, "sample_id": "right-anchor"},
        {"frame_idx": 4, "sample_id": "right-poison"},
    ]
    case = {
        "case_id": "gap",
        "event_kind": "gap",
        "gold_eligible": True,
        "label": "different_identity",
        "left_frame": 1,
        "left_sample_ids": ["left-anchor"],
        "right_frame": 3,
        "right_sample_ids": ["right-anchor", "right-poison"],
    }
    embeddings = [
        embedding("left-anchor", [1.0, 0.0]),
        embedding("right-anchor", [0.0, 1.0]),
        embedding("right-poison", [1.0, 0.0]),
    ]
    report = evaluate(samples, [case], embeddings)
    assert report["cases"][0]["anchor_distance"] == 1.0
    assert report["cases"][0]["right_anchor_sample_id"] == "right-anchor"
    assert report["pooling_contamination_excluded"] is True
    assert report["summary"]["proposed_threshold"] is None


def test_continuous_uses_closest_observation_on_each_side() -> None:
    samples = [
        {"frame_idx": 5, "sample_id": "left-far"},
        {"frame_idx": 9, "sample_id": "left-near"},
        {"frame_idx": 11, "sample_id": "right-near"},
        {"frame_idx": 15, "sample_id": "right-far"},
    ]
    case = {
        "case_id": "continuous",
        "event_kind": "continuous",
        "gold_eligible": True,
        "label": "same_identity",
        "left_sample_ids": ["left-far", "left-near"],
        "right_sample_ids": ["right-near", "right-far"],
        "split_after_frame": 10,
    }
    embeddings = [
        embedding("left-far", [0.0, 1.0]),
        embedding("left-near", [1.0, 0.0]),
        embedding("right-near", [1.0, 0.0]),
        embedding("right-far", [0.0, 1.0]),
    ]
    row = evaluate(samples, [case], embeddings)["cases"][0]
    assert row["left_anchor_sample_id"] == "left-near"
    assert row["right_anchor_sample_id"] == "right-near"
    assert row["anchor_distance"] == 0.0


def test_missing_exact_gap_anchor_fails_closed() -> None:
    samples = [
        {"frame_idx": 1, "sample_id": "left"},
        {"frame_idx": 4, "sample_id": "right"},
    ]
    case = {
        "case_id": "missing",
        "event_kind": "gap",
        "gold_eligible": True,
        "label": "different_identity",
        "left_frame": 1,
        "left_sample_ids": ["left"],
        "right_frame": 3,
        "right_sample_ids": ["right"],
    }
    embeddings = [embedding("left", [1.0, 0.0]), embedding("right", [0.0, 1.0])]
    try:
        evaluate(samples, [case], embeddings)
    except ValueError as exc:
        assert "exactly one anchor" in str(exc)
    else:
        raise AssertionError("missing exact gap anchor must fail")


def test_embedding_private_field_leak_fails_closed() -> None:
    samples = [
        {"frame_idx": 1, "sample_id": "left"},
        {"frame_idx": 2, "sample_id": "right"},
    ]
    case = {
        "case_id": "leak",
        "event_kind": "gap",
        "gold_eligible": True,
        "label": "same_identity",
        "left_frame": 1,
        "left_sample_ids": ["left"],
        "right_frame": 2,
        "right_sample_ids": ["right"],
    }
    embeddings = [embedding("left", [1.0, 0.0]), embedding("right", [1.0, 0.0])]
    embeddings[0]["label"] = "same_identity"
    try:
        evaluate(samples, [case], embeddings)
    except ValueError as exc:
        assert "leaks private fields" in str(exc)
    else:
        raise AssertionError("private embedding leak must fail")


if __name__ == "__main__":
    test_gap_uses_exact_anchors_not_mixed_context()
    test_continuous_uses_closest_observation_on_each_side()
    test_missing_exact_gap_anchor_fails_closed()
    test_embedding_private_field_leak_fails_closed()
    print("OK: 4 exact boundary-anchor KPR tests passed")
