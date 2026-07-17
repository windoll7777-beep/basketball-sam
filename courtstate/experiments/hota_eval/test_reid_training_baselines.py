"""Tests for validation-only ReID baseline threshold selection."""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from eval_reid_training_baselines import eligible_evaluation_pairs, evaluate_model, select_validation_threshold


def row(pair_id: str, split: str, label: str, score: float, role: str = "evaluation") -> dict:
    return {
        "pair_id": pair_id,
        "split": split,
        "label": label,
        "score": score,
        "status": "eligible",
        "source_role": role,
    }


def t_identity_anchors_excluded() -> None:
    rows = [
        row("a__b", "validation", "same", 0.9),
        row("c__d", "validation", "same", 1.0, role="identity"),
    ]
    assert [item["pair_id"] for item in eligible_evaluation_pairs(rows)] == ["a__b"]


def t_requires_both_validation_classes() -> None:
    result = select_validation_threshold([row("a__b", "validation", "same", 0.9)])
    assert result["status"] == "insufficient"


def t_test_scores_do_not_select_threshold() -> None:
    rows = [
        row("v-same", "validation", "same", 0.90),
        row("v-diff-high", "validation", "different", 0.80),
        row("v-diff-low", "validation", "different", 0.20),
        row("t-same", "test", "same", 0.85),
        row("t-diff", "test", "different", 0.88),
    ]
    result, _ = evaluate_model("baseline", rows, {"type": "synthetic"})
    assert result["validation_selection"]["threshold"] == 0.90
    test = result["fixed_threshold_metrics"]["test"]
    assert test["true_negative"] == 1 and test["false_negative"] == 1
    assert test["false_positive"] == 0 and test["true_positive"] == 0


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
