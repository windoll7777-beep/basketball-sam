from __future__ import annotations

import json
from argparse import Namespace
from pathlib import Path

import numpy as np
import pytest
import torch

import train_temporal_identity_head as train_mod
from infer_temporal_identity_distances import infer
from train_temporal_identity_head import (
    TrainError,
    augment_mask,
    load_bound_inputs,
    select_checkpoint,
    sha256_file,
    train,
)

PARTS = train_mod.PARTS
DIM = train_mod.PART_DIM
WINDOW = train_mod.WINDOW


def _write_json(path: Path, payload: object) -> None:
    path.write_text(json.dumps(payload, sort_keys=True), encoding="utf-8")


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    path.write_text(
        "".join(json.dumps(row, sort_keys=True) + "\n" for row in rows),
        encoding="utf-8",
    )


def _sequence_features(rng: np.random.Generator, frames: int = 12) -> np.ndarray:
    features = np.zeros((WINDOW, PARTS, DIM), dtype=np.float32)
    features[:frames] = rng.normal(size=(frames, PARTS, DIM)).astype(np.float32)
    return features


def _build_fixture(root: Path) -> dict:
    rng = np.random.default_rng(7)
    # 8 条序列:same 对共享同一份特征,different 对各自独立随机。
    base = [_sequence_features(rng) for _ in range(4)]
    sequences = {
        "seq-t0": base[0],
        "seq-t1": base[0].copy(),
        "seq-t2": base[1],
        "seq-t3": _sequence_features(rng),
        "seq-u0": base[2],
        "seq-u1": base[2].copy(),
        "seq-u2": base[3],
        "seq-u3": _sequence_features(rng),
    }
    ids = sorted(sequences)
    features = np.stack([sequences[key] for key in ids])
    visibility = np.zeros((len(ids), WINDOW, PARTS), dtype=np.float32)
    mask = np.zeros((len(ids), WINDOW), dtype=np.float32)
    visibility[:, :12] = 1.0
    mask[:, :12] = 1.0
    quality = np.zeros((len(ids), WINDOW), dtype=np.float32)
    quality[:, :12] = rng.uniform(0.2, 0.9, size=(len(ids), 12)).astype(np.float32)

    cache = root / "cache"
    cache.mkdir()
    npz = cache / "sequence_features.npz"
    np.savez(
        npz,
        features=features,
        mask=mask,
        quality=quality,
        sequence_ids=np.asarray(ids),
        visibility=visibility,
    )

    dataset = root / "dataset"
    dataset.mkdir()
    pairs = [
        {"label": "same_identity", "left_sequence_id": "seq-t0",
         "pair_id": "train-p0", "right_sequence_id": "seq-t1", "split": "train"},
        {"label": "different_identity", "left_sequence_id": "seq-t2",
         "pair_id": "train-p1", "right_sequence_id": "seq-t3", "split": "train"},
        {"label": "same_identity", "left_sequence_id": "seq-u0",
         "pair_id": "tune-p0", "right_sequence_id": "seq-u1", "split": "tune"},
        {"label": "different_identity", "left_sequence_id": "seq-u2",
         "pair_id": "tune-p1", "right_sequence_id": "seq-u3", "split": "tune"},
    ]
    labels = dataset / "private_labels.jsonl"
    _write_jsonl(labels, pairs)
    _write_json(
        dataset / "manifest.json",
        {
            "mode": "training",
            "outputs": {"private_labels.jsonl": sha256_file(labels)},
            "training_allowed": True,
        },
    )
    _write_json(
        cache / "cache-manifest.json",
        {
            "cache_mode": "temporal_identity_embedding_cache",
            "inputs": {
                "adapter_manifest": {
                    "path": str(dataset / "manifest.json"),
                    "sha256": sha256_file(dataset / "manifest.json"),
                }
            },
            "outputs": {"sequence_features.npz": sha256_file(npz)},
        },
    )
    return {"cache": cache, "dataset": dataset, "output": root / "run"}


def _args(fixture: dict, epochs: int = 40) -> Namespace:
    return Namespace(
        cache=fixture["cache"],
        dataset=fixture["dataset"],
        output=fixture["output"],
        epochs=epochs,
        lr=1e-3,
        weight_decay=1e-4,
        seed=42,
        dim=32,
        heads=2,
        ff_dim=64,
        dropout=0.1,
        frame_dropout=0.1,
        min_frames=4,
        cpu_threads=1,
    )


def test_epoch_zero_matches_generic_baseline(tmp_path: Path) -> None:
    """gate=0 的未训练头必须与 generic KPR temporal-pool 基线逐点一致。"""

    fixture = _build_fixture(tmp_path)
    inputs = load_bound_inputs(fixture["cache"], fixture["dataset"])
    arrays = inputs["arrays"]
    seq_index = train_mod.sequence_index(arrays)
    torch.manual_seed(0)
    model = train_mod.TemporalIdentityHead()
    pairs = [row for row in inputs["labels"] if row["split"] == "tune"]
    scored = train_mod.compute_pair_distances(model, arrays, pairs, seq_index)

    def baseline_side(sequence_id: str) -> tuple[np.ndarray, np.ndarray]:
        idx = seq_index[sequence_id]
        weights = arrays["quality"][idx] * arrays["mask"][idx]
        weights = weights / weights.sum()
        parts = (arrays["features"][idx] * weights[:, None, None]).sum(axis=0)
        norms = np.linalg.norm(parts, axis=1, keepdims=True)
        parts = np.divide(parts, norms, out=np.zeros_like(parts), where=norms > 0)
        vis = (arrays["visibility"][idx] * weights[:, None]).sum(axis=0)
        return parts, vis

    for row in scored:
        pair = next(p for p in pairs if p["pair_id"] == row["pair_id"])
        left = baseline_side(pair["left_sequence_id"])
        right = baseline_side(pair["right_sequence_id"])
        weights = left[1] * right[1]
        similarity = float(
            np.sum((left[0] * right[0]).sum(axis=1) * weights) / weights.sum()
        )
        assert row["distance"] == pytest.approx(1.0 - similarity, abs=1e-5)


def test_train_end_to_end(tmp_path: Path) -> None:
    fixture = _build_fixture(tmp_path)
    manifest = train(_args(fixture))
    summary = manifest["summary"]
    assert summary["tune_auc"] == 1.0
    assert summary["tune_merge_errors"] == 0
    assert 0 <= summary["chosen_epoch"] <= 40
    assert summary["param_count"] < 400_000
    record = json.loads((fixture["output"] / "training-record.json").read_text())
    # curve 含 epoch 0(baseline 锚)+ 40 个训练 epoch。
    assert len(record["curve"]) == 41
    assert record["curve"][0]["epoch"] == 0
    assert record["curve"][0]["train_loss"] is None
    assert record["model"]["param_count"] == summary["param_count"]
    threshold = json.loads((fixture["output"] / "threshold.json").read_text())
    assert threshold["rule"] == "zero_merge_max_recall"
    assert isinstance(threshold["distance_threshold"], float)
    # manifest 绑定的产物 checksum 真实有效。
    for name, expected in manifest["outputs"].items():
        assert sha256_file(fixture["output"] / name) == expected


def test_train_refuses_existing_output(tmp_path: Path) -> None:
    fixture = _build_fixture(tmp_path)
    fixture["output"].mkdir()
    with pytest.raises(FileExistsError):
        train(_args(fixture))


def test_load_bound_inputs_rejects_tampered_npz(tmp_path: Path) -> None:
    fixture = _build_fixture(tmp_path)
    npz = fixture["cache"] / "sequence_features.npz"
    arrays = dict(np.load(npz))
    arrays["quality"] = arrays["quality"] + 1.0
    np.savez(npz, **arrays)
    with pytest.raises(TrainError, match="npz checksum mismatch"):
        load_bound_inputs(fixture["cache"], fixture["dataset"])


def test_select_checkpoint_rules() -> None:
    curve = [
        {"epoch": 1, "tune_auc": 0.90, "tune_merge_errors": 1, "tune_split_errors": 0},
        {"epoch": 2, "tune_auc": 0.95, "tune_merge_errors": 0, "tune_split_errors": 2},
        {"epoch": 3, "tune_auc": 0.95, "tune_merge_errors": 0, "tune_split_errors": 1},
        {"epoch": 4, "tune_auc": 0.95, "tune_merge_errors": 0, "tune_split_errors": 1},
    ]
    # AUC 并列取错拆少(epoch 3/4),再并列取早 epoch(3)。
    assert select_checkpoint(curve)["epoch"] == 3
    with pytest.raises(TrainError, match="no epoch satisfies"):
        select_checkpoint([curve[0]])


def test_augment_mask_invariants() -> None:
    mask = torch.zeros(3, WINDOW)
    mask[0, :16] = 1.0
    mask[1, :9] = 1.0
    mask[2, :8] = 1.0
    generator = torch.Generator().manual_seed(1)
    augmented = augment_mask(mask, generator, frame_dropout=0.5, min_frames=4)
    for idx, real in ((0, 16), (1, 9), (2, 8)):
        kept = augmented[idx]
        assert kept[real:].sum().item() == 0.0
        assert int(kept.sum().item()) >= 4
        assert int(kept.sum().item()) <= real
    # 同一 generator 种子结果可复现。
    again = augment_mask(mask, torch.Generator().manual_seed(1), 0.5, 4)
    assert torch.equal(augmented, again)


def test_infer_tune_distances(tmp_path: Path) -> None:
    fixture = _build_fixture(tmp_path)
    train(_args(fixture))
    infer_output = tmp_path / "infer-tune"
    manifest = infer(
        Namespace(
            cache=fixture["cache"],
            dataset=fixture["dataset"],
            training_manifest=fixture["output"] / "manifest.json",
            split="tune",
            output=infer_output,
        )
    )
    assert manifest["summary"] == {"pairs": 2}
    rows = [
        json.loads(line)
        for line in (infer_output / "distances.jsonl").read_text().splitlines()
        if line.strip()
    ]
    assert {row["pair_id"] for row in rows} == {"tune-p0", "tune-p1"}
    assert all("label" not in row for row in rows)
    distances = {row["pair_id"]: row["distance"] for row in rows}
    assert distances["tune-p0"] < distances["tune-p1"]


def test_infer_rejects_tampered_weights(tmp_path: Path) -> None:
    fixture = _build_fixture(tmp_path)
    train(_args(fixture))
    weights = fixture["output"] / "head-weights.pt"
    weights.write_bytes(weights.read_bytes() + b"tamper")
    with pytest.raises(TrainError, match="weights checksum mismatch"):
        infer(
            Namespace(
                cache=fixture["cache"],
                dataset=fixture["dataset"],
                training_manifest=fixture["output"] / "manifest.json",
                split="tune",
                output=tmp_path / "infer-x",
            )
        )
