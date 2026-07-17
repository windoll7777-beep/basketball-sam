"""Unit tests for the OSNet A0 triplet trainer primitives."""
from __future__ import annotations

import sys
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).parent))

from train_reid_osnet_triplet import (
    PKBatchSampler,
    batch_hard_triplet,
    load_pretrained,
    score_pairs,
    temporal_consistency_loss,
    training_outputs,
)


def t_batch_hard_triplet_separates_identities() -> None:
    features = torch.tensor([[1.0, 0.0], [0.99, 0.01], [0.0, 1.0], [0.01, 0.99]])
    labels = torch.tensor([0, 0, 1, 1])
    loss, accuracy = batch_hard_triplet(features, labels, margin=0.3)
    assert float(loss.item()) == 0.0
    assert accuracy == 1.0


def t_pk_sampler_is_deterministic_and_balanced() -> None:
    labels = [0, 0, 0, 1, 1, 2, 2, 2]
    left = PKBatchSampler(labels, identities_per_batch=2, instances_per_identity=2, seed=198)
    right = PKBatchSampler(labels, identities_per_batch=2, instances_per_identity=2, seed=198)
    left_batches, right_batches = list(left), list(right)
    assert left_batches == right_batches
    for batch in left_batches:
        batch_labels = [labels[index] for index in batch]
        assert len(set(batch_labels)) == 2
        assert all(batch_labels.count(label) == 2 for label in set(batch_labels))


def t_temporal_pk_sampler_is_deterministic_and_injects_adjacent_pair() -> None:
    labels = [0, 0, 0, 1, 1, 2, 2, 2]
    rows = [
        {"tracklet_key": "a", "frame_idx": 1},
        {"tracklet_key": "a", "frame_idx": 3},
        {"tracklet_key": "a", "frame_idx": 80},
        {"tracklet_key": "b", "frame_idx": 2},
        {"tracklet_key": "c", "frame_idx": 4},
        {"tracklet_key": "d", "frame_idx": 10},
        {"tracklet_key": "d", "frame_idx": 11},
        {"tracklet_key": "d", "frame_idx": 12},
    ]
    kwargs = {
        "identities_per_batch": 2,
        "instances_per_identity": 2,
        "seed": 198,
        "temporal_rows": rows,
        "temporal_max_gap": 5,
    }
    left = PKBatchSampler(labels, **kwargs)
    right = PKBatchSampler(labels, **kwargs)
    left_batches = list(left)
    assert left_batches == list(right)
    for batch in left_batches:
        batch_labels = [labels[index] for index in batch]
        assert len(batch) == len(set(batch))
        assert len(set(batch_labels)) == 2
        assert all(batch_labels.count(label) == 2 for label in set(batch_labels))
        assert any(
            labels[i] == labels[j]
            and rows[i]["tracklet_key"] == rows[j]["tracklet_key"]
            and 0 < abs(rows[i]["frame_idx"] - rows[j]["frame_idx"]) <= 5
            for offset, i in enumerate(batch)
            for j in batch[offset + 1 :]
        )


def t_temporal_loss_filters_tracklet_gap_and_direction() -> None:
    features = torch.tensor([[1.0, 0.0], [0.0, 1.0], [1.0, 0.0], [-1.0, 0.0]])
    tracklets = ["a", "a", "a", "b"]
    frames = torch.tensor([10, 12, 100, 11])
    loss, pair_count = temporal_consistency_loss(features, tracklets, frames, max_gap=5)
    assert pair_count == 1
    assert torch.isclose(loss, torch.tensor(1.0))


def t_temporal_loss_rejects_batch_without_eligible_pair() -> None:
    try:
        temporal_consistency_loss(
            torch.eye(2),
            ["a", "b"],
            torch.tensor([1, 2]),
            max_gap=5,
        )
    except ValueError as error:
        assert "no eligible" in str(error)
    else:
        raise AssertionError("expected missing temporal pair to fail")


def t_pretrained_loader_discards_mismatched_classifier(tmp_path: Path | None = None) -> None:
    root = Path("/tmp/reid-osnet-triplet-test") if tmp_path is None else tmp_path
    root.mkdir(parents=True, exist_ok=True)
    checkpoint = root / "weights.pt"
    model = nn.Sequential(nn.Linear(2, 2), nn.Linear(2, 1))
    payload = model.state_dict()
    payload["1.weight"] = torch.zeros((2, 2))
    torch.save(payload, checkpoint)
    result = load_pretrained(model, checkpoint)
    assert result["matched_layers"] == 3
    assert result["discarded_layers"] == ["1.weight"]


def t_score_pairs_averages_tracklet_embeddings() -> None:
    rows = [
        (torch.tensor([1.0, 0.0]), -1, "a"),
        (torch.tensor([0.9, 0.1]), -1, "a"),
        (torch.tensor([1.0, 0.0]), -1, "b"),
        (torch.tensor([0.0, 1.0]), -1, "c"),
    ]
    pairs = [
        {"left_tracklet_key": "a", "right_tracklet_key": "b", "label": "same", "split": "validation"},
        {"left_tracklet_key": "a", "right_tracklet_key": "c", "label": "different", "split": "validation"},
    ]
    scored = score_pairs(nn.Identity(), DataLoader(rows, batch_size=2), pairs, torch.device("cpu"), False)
    assert len(scored) == 2
    assert scored[0]["score"] > scored[1]["score"]


def t_training_outputs_preserve_logits_and_features() -> None:
    class PairModel(nn.Module):
        def forward(self, images: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
            return images + 1, images + 2

    logits, features = training_outputs(PairModel(), torch.zeros((2, 3)))
    assert logits is not None and torch.equal(logits, torch.ones((2, 3)))
    assert torch.equal(features, torch.full((2, 3), 2.0))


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
