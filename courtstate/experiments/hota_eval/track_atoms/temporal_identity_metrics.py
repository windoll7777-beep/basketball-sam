"""Pure-stdlib metrics for the temporal identity model (train/eval shared).

距离语义:distance 越小越像同一身份;判定规则 distance <= threshold → same。
本模块刻意不 import numpy/torch/cv2,保证 fail-closed 评估脚本与单元测试在
任何环境可跑;训练脚本与评估脚本共用同一份 AUC/阈值冻结/判定实现,避免
train/test 口径漂移。
"""

from __future__ import annotations

LABEL_SAME = "same_identity"
LABEL_DIFFERENT = "different_identity"
RULE_ZERO_MERGE_MAX_RECALL = "zero_merge_max_recall"
RULE_YOUDEN_FALLBACK = "youden_fallback"
REJECT_ALL_EPSILON = 1e-6


class MetricsError(Exception):
    """输入对集合非法(空、缺类别、字段缺失),失败关闭。"""


def _validate_pairs(pairs: list[dict]) -> None:
    if not pairs:
        raise MetricsError("pair set is empty")
    for pair in pairs:
        distance = pair.get("distance")
        label = pair.get("label")
        if not isinstance(distance, (int, float)) or isinstance(distance, bool):
            raise MetricsError(f"pair has invalid distance: {pair.get('pair_id')}")
        if label not in {LABEL_SAME, LABEL_DIFFERENT}:
            raise MetricsError(f"pair has invalid label: {pair.get('pair_id')}")


def rank_auc(pairs: list[dict]) -> float:
    """Mann-Whitney AUC:P(d_same < d_diff),平局计 0.5。两类都得有样本。"""

    _validate_pairs(pairs)
    same = [p["distance"] for p in pairs if p["label"] == LABEL_SAME]
    different = [p["distance"] for p in pairs if p["label"] == LABEL_DIFFERENT]
    if not same or not different:
        raise MetricsError("AUC requires both same and different pairs")
    wins = 0.0
    for s in same:
        for d in different:
            if s < d:
                wins += 1.0
            elif s == d:
                wins += 0.5
    return wins / (len(same) * len(different))


def confusion_at(pairs: list[dict], threshold: float) -> dict:
    """distance <= threshold 判 same;错并=different 判 same,错拆=same 判 different。"""

    _validate_pairs(pairs)
    merge_errors = 0
    split_errors = 0
    same_total = 0
    different_total = 0
    for pair in pairs:
        predicted_same = pair["distance"] <= threshold
        if pair["label"] == LABEL_SAME:
            same_total += 1
            if not predicted_same:
                split_errors += 1
        else:
            different_total += 1
            if predicted_same:
                merge_errors += 1
    return {
        "different_total": different_total,
        "merge_errors": merge_errors,
        "same_recall": (
            round((same_total - split_errors) / same_total, 6) if same_total else None
        ),
        "same_total": same_total,
        "split_errors": split_errors,
    }


def freeze_threshold(pairs: list[dict]) -> dict:
    """按开训前冻结的规则在 tune 上选阈值(只看 tune,不允许碰 test)。

    主规则 zero_merge_max_recall:在错并=0 的候选中取 same 召回最高者;
    并列取更大的阈值(same 侧裕量更大)。候选为全部观测距离,外加一个
    min(different)-eps 的"全拒"候选保证错并=0 集合非空。
    若错并=0 的最好候选 same 召回仍为 0(零点无可行解),回退 Youden's J
    并在返回的 rule 字段注明 youden_fallback。
    """

    _validate_pairs(pairs)
    distances = sorted({float(p["distance"]) for p in pairs})
    different = [p["distance"] for p in pairs if p["label"] == LABEL_DIFFERENT]
    if not different:
        raise MetricsError("threshold freeze requires at least one different pair")
    if not any(p["label"] == LABEL_SAME for p in pairs):
        raise MetricsError("threshold freeze requires at least one same pair")
    candidates = distances + [min(different) - REJECT_ALL_EPSILON]

    def score(threshold: float) -> dict:
        report = confusion_at(pairs, threshold)
        report["threshold"] = threshold
        return report

    scored = [score(t) for t in candidates]
    zero_merge = [row for row in scored if row["merge_errors"] == 0]
    best_zero = max(
        zero_merge,
        key=lambda row: (row["same_recall"] or 0.0, row["threshold"]),
    )
    if (best_zero["same_recall"] or 0.0) > 0.0:
        chosen = best_zero
        rule = RULE_ZERO_MERGE_MAX_RECALL
    else:
        # 无可行零点:Youden's J = TPR - FPR 最大;并列取更小阈值(更保守)。
        def youden(row: dict) -> float:
            tpr = row["same_recall"] or 0.0
            fpr = (
                row["merge_errors"] / row["different_total"]
                if row["different_total"]
                else 0.0
            )
            return tpr - fpr

        best_j = max(youden(row) for row in scored)
        chosen = min(
            (row for row in scored if youden(row) == best_j),
            key=lambda row: row["threshold"],
        )
        rule = RULE_YOUDEN_FALLBACK
    return {
        "distance_threshold": chosen["threshold"],
        "merge_errors": chosen["merge_errors"],
        "rule": rule,
        "same_recall": chosen["same_recall"],
        "split_errors": chosen["split_errors"],
    }


def pair_verdicts(pairs: list[dict], threshold: float) -> list[dict]:
    """逐对重算判定;输出不含 label 以外的任何私有字段。"""

    _validate_pairs(pairs)
    verdicts = []
    for pair in pairs:
        predicted = LABEL_SAME if pair["distance"] <= threshold else LABEL_DIFFERENT
        verdicts.append(
            {
                "distance": pair["distance"],
                "label": pair["label"],
                "pair_id": pair["pair_id"],
                "predicted": predicted,
                "correct": predicted == pair["label"],
            }
        )
    return verdicts


def metric_report(pairs: list[dict], threshold: float) -> dict:
    """同口径报告:AUC + 错并/错拆 + 逐对明细 + 距离分布。"""

    report = confusion_at(pairs, threshold)
    verdicts = pair_verdicts(pairs, threshold)
    same_distances = sorted(
        p["distance"] for p in pairs if p["label"] == LABEL_SAME
    )
    different_distances = sorted(
        p["distance"] for p in pairs if p["label"] == LABEL_DIFFERENT
    )
    return {
        "auc": round(rank_auc(pairs), 6),
        "confusion": report,
        "distance_distribution": {
            "different": [round(d, 6) for d in different_distances],
            "same": [round(d, 6) for d in same_distances],
        },
        "pairs": verdicts,
        "threshold": threshold,
    }
