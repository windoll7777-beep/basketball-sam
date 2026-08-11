from __future__ import annotations

from finalize_owner_cross_track_identity_gold import apply_recheck_labels


def test_recheck_labels_replace_only_bound_original_rows() -> None:
    original = [
        {"label": "same_identity", "review_id": "r1"},
        {"label": "different_identity", "review_id": "r2"},
    ]
    private = [
        {
            "original_label": "same_identity",
            "original_review_id": "r1",
            "review_id": "rr1",
        }
    ]
    recheck = [{"label": "uncertain", "review_id": "rr1"}]
    final, provenance = apply_recheck_labels(original, private, recheck)
    assert final == [
        {"label": "uncertain", "review_id": "r1"},
        {"label": "different_identity", "review_id": "r2"},
    ]
    assert provenance == [
        {
            "original_label": "same_identity",
            "original_review_id": "r1",
            "recheck_label": "uncertain",
            "recheck_review_id": "rr1",
        }
    ]


def test_duplicate_original_recheck_id_is_rejected() -> None:
    original = [{"label": "same_identity", "review_id": "r1"}]
    private = [
        {
            "original_label": "same_identity",
            "original_review_id": "r1",
            "review_id": "rr1",
        },
        {
            "original_label": "same_identity",
            "original_review_id": "r1",
            "review_id": "rr2",
        },
    ]
    recheck = [
        {"label": "same_identity", "review_id": "rr1"},
        {"label": "same_identity", "review_id": "rr2"},
    ]
    try:
        apply_recheck_labels(original, private, recheck)
    except ValueError as exc:
        assert "duplicate" in str(exc)
    else:
        raise AssertionError("duplicate original recheck mapping was accepted")
