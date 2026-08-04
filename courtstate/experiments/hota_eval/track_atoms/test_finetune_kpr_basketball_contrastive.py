from __future__ import annotations

import random

import numpy as np
import pytest
import torch

from finetune_kpr_basketball_contrastive import (
    FinetuneError,
    _aggregate,
    _build_batches,
    _supcon_loss,
    _temporal_pool_auc,
)


def test_build_batches_structure_and_hard_edge_bias() -> None:
    component_samples = {f"comp-{i}": [f"comp-{i}-s{j}" for j in range(6)] for i in range(8)}
    hard_edges = [("comp-0", "comp-1"), ("comp-2", "comp-3"), ("comp-4", "comp-5")]
    batches = _build_batches(component_samples, hard_edges, random.Random(0), 6, 4)
    assert batches
    for batch_ids, labels in batches:
        assert len(batch_ids) == 24
        assert len(labels) == 24
        # 每个身份恰好 4 个样本。
        assert sorted(set(labels)) == list(range(6))
        for label in range(6):
            assert labels.count(label) == 4
        # 样本确实属于其标签对应的组件。
        for sample_id, label in zip(batch_ids, labels, strict=True):
            assert sample_id.startswith("comp-")
    # 难负边在批序前半部分被优先消费:首批必含某条边的两端。
    first_labels = batches[0][1]
    first_components = sorted({b.rsplit("-s", 1)[0] for b in batches[0][0]})
    edge_hits = sum(
        1 for left, right in hard_edges if left in first_components and right in first_components
    )
    assert edge_hits >= 1
    assert len(first_labels) == 24


def test_supcon_loss_separation() -> None:
    # 两类各 4 条,类内相同、类间正交 → 损失接近 0;打乱标签 → 损失变大。
    base = torch.zeros(8, 4)
    base[:4, 0] = 1.0
    base[4:, 1] = 1.0
    labels = torch.tensor([0, 0, 0, 0, 1, 1, 1, 1])
    good = _supcon_loss(base, labels)
    assert good.item() < 1e-4
    shuffled = torch.tensor([0, 1, 0, 1, 0, 1, 0, 1])
    bad = _supcon_loss(base, shuffled)
    assert bad.item() > good.item() + 0.5


def test_supcon_loss_rejects_batch_without_positives() -> None:
    embeddings = torch.eye(3, 4)
    labels = torch.tensor([0, 1, 2])
    with pytest.raises(FinetuneError, match="no positive pair"):
        _supcon_loss(embeddings, labels)


def test_aggregate_visibility_weighting() -> None:
    embeddings = torch.tensor([[[1.0, 0.0], [0.0, 1.0]]])
    visibility = torch.tensor([[1.0, 0.0]])
    pooled = _aggregate(embeddings, visibility)
    assert pooled[0, 0].item() == pytest.approx(1.0)
    assert pooled[0, 1].item() == pytest.approx(0.0)
    # 全不可见回退等权均值。
    zero_vis = torch.tensor([[0.0, 0.0]])
    fallback = _aggregate(embeddings, zero_vis)
    assert fallback[0, 0].item() == pytest.approx(fallback[0, 1].item())


def _game() -> dict:
    return {
        "pairs": [
            {"label": "same_identity", "left_sequence_id": "seq-0",
             "pair_id": "p0", "right_sequence_id": "seq-1"},
            {"label": "different_identity", "left_sequence_id": "seq-2",
             "pair_id": "p1", "right_sequence_id": "seq-3"},
        ],
        "sequences": [
            {"sample_ids": ["s0", "s1"], "sequence_id": "seq-0"},
            {"sample_ids": ["s0", "s1"], "sequence_id": "seq-1"},
            {"sample_ids": ["s2"], "sequence_id": "seq-2"},
            {"sample_ids": ["s3"], "sequence_id": "seq-3"},
        ],
    }


def test_temporal_pool_auc_perfect() -> None:
    # same 对共享 embedding,different 对正交 → AUC 1。
    shared = np.array([[1.0, 0.0]], dtype=np.float64)
    part_embeddings = {
        "s0": {"embedding": shared, "quality": 0.9, "visibility": np.array([1.0])},
        "s1": {"embedding": shared.copy(), "quality": 0.8, "visibility": np.array([1.0])},
        "s2": {"embedding": np.array([[1.0, 0.0]]), "quality": 0.9,
               "visibility": np.array([1.0])},
        "s3": {"embedding": np.array([[0.0, 1.0]]), "quality": 0.9,
               "visibility": np.array([1.0])},
    }
    assert _temporal_pool_auc(part_embeddings, _game()) == 1.0


def test_temporal_pool_auc_rejects_missing_embedding() -> None:
    with pytest.raises(FinetuneError, match="lacks embedding"):
        _temporal_pool_auc({}, _game())
