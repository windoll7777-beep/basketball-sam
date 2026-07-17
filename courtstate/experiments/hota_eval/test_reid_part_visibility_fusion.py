"""Unit tests for validation-only visibility-score fusion."""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from eval_reid_part_visibility_fusion import fuse_rows, select_alpha, validate_pair_contract


def rows(scores: list[tuple[str, str, float]], split: str) -> list[dict]:
    return [
        {"pair_id": pair_id, "label": label, "split": split, "score": score}
        for pair_id, label, score in scores
    ]


def t_fusion_uses_intersection_and_preserves_components() -> None:
    primary = rows([("a", "same", 0.9), ("b", "different", 0.2)], "validation")
    part = rows([("a", "same", 0.7)], "validation")
    fused = fuse_rows(primary, part, 0.75)
    assert len(fused) == 1
    assert abs(fused[0]["score"] - 0.85) < 1e-9
    assert fused[0]["primary_score"] == 0.9
    assert fused[0]["part_score"] == 0.7


def t_selection_ignores_test_scores() -> None:
    primary = rows([("vs", "same", 0.9), ("vd", "different", 0.8)], "validation")
    part = rows([("vs", "same", 0.6), ("vd", "different", 0.1)], "validation")
    primary += rows([("ts", "same", 0.0), ("td", "different", 1.0)], "test")
    part += rows([("ts", "same", 1.0), ("td", "different", 0.0)], "test")
    left = select_alpha(primary, part)
    for row in primary:
        if row["split"] == "test":
            row["score"] = 1.0 - row["score"]
    right = select_alpha(primary, part)
    assert left == right


def t_selection_prefers_primary_when_validation_ties() -> None:
    scores = rows([("same", "same", 0.9), ("different", "different", 0.1)], "validation")
    selected = select_alpha(scores, scores)
    assert selected["alpha"] == 1.0


def t_pair_contract_rejects_incomplete_benchmark() -> None:
    expected = {
        "a": {"pair_id": "a", "label": "same", "split": "validation"},
        "b": {"pair_id": "b", "label": "different", "split": "test"},
    }
    try:
        validate_pair_contract(rows([("a", "same", 0.9)], "validation"), expected, "test")
    except ValueError as error:
        assert "coverage mismatch" in str(error)
    else:
        raise AssertionError("incomplete benchmark was accepted")


def main() -> int:
    tests = [value for name, value in sorted(globals().items()) if name.startswith("t_") and callable(value)]
    for test in tests:
        try:
            test()
            print(f"[OK] {test.__name__}", flush=True)
        except AssertionError as error:
            print(f"[FAIL] {test.__name__}: {error}", flush=True)
            return 1
    print("all passed", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
