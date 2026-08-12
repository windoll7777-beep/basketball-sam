from finalize_occlusion_owner_review import finalize


def test_live_owner_review_is_complete_and_role_separated() -> None:
    from pathlib import Path
    package = Path("outputs/occlusion-reacquisition-owner-review-v1")
    rows, result = finalize(package)
    assert len(rows) == 65
    assert result["summary"]["labels"] == {
        "different_identity": 20, "same_identity": 25, "uncertain": 20
    }
    assert result["summary"]["development_evaluation_eligible"] == 45
    assert all(row["role_inference_allowed"] is False for row in rows)
