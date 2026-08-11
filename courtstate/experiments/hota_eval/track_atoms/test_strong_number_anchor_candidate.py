"""Hermetic guards for the strong-number test11 evaluator."""

from __future__ import annotations

import pytest

from evaluate_strong_number_anchor_candidate import (
    StrongNumberBenchmarkError,
    _reject_test10,
)


def test_strong_number_benchmark_rejects_test10_paths() -> None:
    _reject_test10({"test10_opened": False, "path": "outputs/test11/votes.jsonl"})
    with pytest.raises(StrongNumberBenchmarkError, match="test10"):
        _reject_test10({"test10_opened": False, "path": "outputs/test10/votes.jsonl"})
