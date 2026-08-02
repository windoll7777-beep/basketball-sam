from __future__ import annotations

import pytest

from temporal_identity_metrics import (
    LABEL_DIFFERENT,
    LABEL_SAME,
    RULE_YOUDEN_FALLBACK,
    RULE_ZERO_MERGE_MAX_RECALL,
    MetricsError,
    confusion_at,
    freeze_threshold,
    metric_report,
    rank_auc,
)


def _pairs(spec: list[tuple[float, str]]) -> list[dict]:
    return [
        {"distance": distance, "label": label, "pair_id": f"p{idx}"}
        for idx, (distance, label) in enumerate(spec)
    ]


def test_rank_auc_perfect_separation() -> None:
    pairs = _pairs([(0.1, LABEL_SAME), (0.2, LABEL_SAME), (0.8, LABEL_DIFFERENT)])
    assert rank_auc(pairs) == 1.0


def test_rank_auc_reversed() -> None:
    pairs = _pairs([(0.9, LABEL_SAME), (0.1, LABEL_DIFFERENT)])
    assert rank_auc(pairs) == 0.0


def test_rank_auc_ties_count_half() -> None:
    pairs = _pairs([(0.5, LABEL_SAME), (0.5, LABEL_DIFFERENT)])
    assert rank_auc(pairs) == 0.5


def test_rank_auc_requires_both_classes() -> None:
    with pytest.raises(MetricsError):
        rank_auc(_pairs([(0.1, LABEL_SAME)]))
    with pytest.raises(MetricsError):
        rank_auc([])


def test_rank_auc_rejects_bad_label() -> None:
    with pytest.raises(MetricsError):
        rank_auc(_pairs([(0.1, LABEL_SAME), (0.2, "uncertain")]))


def test_confusion_counts() -> None:
    pairs = _pairs(
        [
            (0.10, LABEL_SAME),
            (0.40, LABEL_SAME),
            (0.45, LABEL_DIFFERENT),
            (0.90, LABEL_DIFFERENT),
        ]
    )
    report = confusion_at(pairs, 0.30)
    assert report["merge_errors"] == 0
    assert report["split_errors"] == 1
    assert report["same_total"] == 2
    assert report["different_total"] == 2
    assert report["same_recall"] == 0.5


def test_freeze_threshold_zero_merge_max_recall() -> None:
    pairs = _pairs(
        [
            (0.10, LABEL_SAME),
            (0.20, LABEL_SAME),
            (0.30, LABEL_SAME),
            (0.50, LABEL_DIFFERENT),
            (0.60, LABEL_DIFFERENT),
        ]
    )
    frozen = freeze_threshold(pairs)
    assert frozen["rule"] == RULE_ZERO_MERGE_MAX_RECALL
    # 召回并列最高(1.0)时取更大阈值:min(different)-eps,same 侧裕量最大。
    assert frozen["distance_threshold"] == pytest.approx(0.50 - 1e-6)
    assert frozen["merge_errors"] == 0
    assert frozen["split_errors"] == 0
    assert frozen["same_recall"] == 1.0


def test_freeze_threshold_overlap_still_zero_merge() -> None:
    # 有 same 超过最小 different:零点仍存在,召回打折。
    pairs = _pairs(
        [
            (0.10, LABEL_SAME),
            (0.55, LABEL_SAME),
            (0.40, LABEL_DIFFERENT),
            (0.60, LABEL_DIFFERENT),
        ]
    )
    frozen = freeze_threshold(pairs)
    assert frozen["rule"] == RULE_ZERO_MERGE_MAX_RECALL
    # 零点候选 t<0.4:召回 0.5 并列,取更大阈值 0.4-eps。
    assert frozen["distance_threshold"] == pytest.approx(0.40 - 1e-6)
    assert frozen["merge_errors"] == 0
    assert frozen["split_errors"] == 1


def test_freeze_threshold_youden_fallback_when_no_viable_zero() -> None:
    # 所有 same 都不小于最小 different → 零点召回为 0,回退 Youden。
    pairs = _pairs(
        [
            (0.50, LABEL_SAME),
            (0.60, LABEL_SAME),
            (0.40, LABEL_DIFFERENT),
            (0.70, LABEL_DIFFERENT),
        ]
    )
    frozen = freeze_threshold(pairs)
    assert frozen["rule"] == RULE_YOUDEN_FALLBACK
    # J 值:t=0.4-eps→0;t=0.4→-0.5;t=0.5→0;t=0.6→0.5(TPR=1,FPR=0.5);
    # t=0.7→0。唯一最优 t=0.6。
    assert frozen["distance_threshold"] == pytest.approx(0.60)
    assert frozen["same_recall"] == 1.0
    assert frozen["merge_errors"] == 1


def test_freeze_threshold_requires_classes() -> None:
    with pytest.raises(MetricsError):
        freeze_threshold(_pairs([(0.1, LABEL_SAME)]))
    with pytest.raises(MetricsError):
        freeze_threshold(_pairs([(0.1, LABEL_DIFFERENT)]))


def test_metric_report_structure() -> None:
    pairs = _pairs(
        [(0.1, LABEL_SAME), (0.2, LABEL_SAME), (0.7, LABEL_DIFFERENT)]
    )
    report = metric_report(pairs, 0.3)
    assert report["auc"] == 1.0
    assert report["threshold"] == 0.3
    assert report["confusion"]["merge_errors"] == 0
    assert len(report["pairs"]) == 3
    assert report["distance_distribution"]["same"] == [0.1, 0.2]
    assert report["distance_distribution"]["different"] == [0.7]
    verdict = report["pairs"][0]
    assert set(verdict) == {"distance", "label", "pair_id", "predicted", "correct"}
