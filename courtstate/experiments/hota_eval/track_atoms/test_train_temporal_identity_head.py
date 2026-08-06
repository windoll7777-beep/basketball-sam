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


def _observations(start_frame: int, start_x: float, step_x: float = 5.0) -> list[dict]:
    """12 帧线性运动轨迹(框 40x80)。"""
    return [
        {
            "bbox": [
                int(start_x + step_x * i),
                100,
                int(start_x + step_x * i) + 40,
                180,
            ],
            "frame_idx": start_frame + i,
            "frame_sha256": f"sha-{start_frame}-{i}",
        }
        for i in range(12)
    ]


def _build_fixture(root: Path) -> dict:
    rng = np.random.default_rng(7)
    # 8 条序列:same 对共享同一份特征且运动轨迹平滑衔接,
    # different 对各自独立随机且轨迹跳变。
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
    observations = {
        "seq-t0": _observations(0, 10.0),
        "seq-t1": _observations(12, 70.0),   # 衔接 seq-t0 的轨迹
        "seq-t2": _observations(0, 10.0),
        "seq-t3": _observations(12, 900.0),  # 远端跳变
        "seq-u0": _observations(0, 10.0),
        "seq-u1": _observations(12, 70.0),
        "seq-u2": _observations(0, 10.0),
        "seq-u3": _observations(12, 900.0),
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
        {"generic_kpr_distance": 0.2, "label": "same_identity",
         "left_sequence_id": "seq-t0",
         "pair_id": "train-p0", "right_sequence_id": "seq-t1", "split": "train"},
        {"generic_kpr_distance": 0.8, "label": "different_identity",
         "left_sequence_id": "seq-t2",
         "pair_id": "train-p1", "right_sequence_id": "seq-t3", "split": "train"},
        {"generic_kpr_distance": 0.2, "label": "same_identity",
         "left_sequence_id": "seq-u0",
         "pair_id": "tune-p0", "right_sequence_id": "seq-u1", "split": "tune"},
        {"generic_kpr_distance": 0.8, "label": "different_identity",
         "left_sequence_id": "seq-u2",
         "pair_id": "tune-p1", "right_sequence_id": "seq-u3", "split": "tune"},
    ]
    labels = dataset / "private_labels.jsonl"
    _write_jsonl(labels, pairs)
    public_sequences = [
        {
            "attention_mask": [1] * 12 + [0] * 4,
            "frame_count": 12,
            "game_id": "game-x",
            "observations": observations[sequence_id],
            "sequence_id": sequence_id,
            "split": "train" if sequence_id.startswith("seq-t") else "tune",
        }
        for sequence_id in ids
    ]
    sequences_path = dataset / "dataset_sequences.jsonl"
    _write_jsonl(sequences_path, public_sequences)
    _write_json(
        dataset / "manifest.json",
        {
            "mode": "training",
            "outputs": {
                "dataset_sequences.jsonl": sha256_file(sequences_path),
                "private_labels.jsonl": sha256_file(labels),
            },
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
        v1_tune_report=None,
        comparison_label="v1_kpr_only_head",
        self_label="v2_motion_head",
        delta_cache=None,
        package=None,
        number_assignments=None,
        pair_features=None,
    )


def test_sequence_motion_channels_linear_motion() -> None:
    # 匀速直线运动:v 恒定、a≈0、方向 (1,0);dt=2 时速度按 dt 折算。
    observations = [
        {"bbox": [10 * i, 100, 10 * i + 40, 180], "frame_idx": 2 * i}
        for i in range(8)
    ]
    channels = train_mod.sequence_motion_channels(observations)
    assert channels.shape == (WINDOW, 12)
    scale = float(np.hypot(40, 80))
    # 首帧速度/加速度为 0;次帧起速度恒为 (10/2)/scale。
    assert channels[0, 4:9].sum() == pytest.approx(0.0)
    assert channels[1, 4] == pytest.approx(5.0 / scale)
    assert channels[1, 5] == pytest.approx(0.0)
    assert channels[3, 4] == pytest.approx(channels[1, 4])
    assert channels[1, 6] == pytest.approx(5.0 / scale)  # 速率
    assert channels[2, 7:9].sum() == pytest.approx(0.0)  # 匀速 → 加速度 0
    assert channels[1, 10] == pytest.approx(1.0)  # 方向 (1,0)
    assert channels[1, 11] == pytest.approx(0.0)
    assert channels[8:].sum() == pytest.approx(0.0)  # 掩码帧全 0


def test_sequence_motion_channels_rejects_bad_input() -> None:
    with pytest.raises(TrainError):
        train_mod.sequence_motion_channels(
            [{"bbox": [0, 0, 10, 10], "frame_idx": 0}] * 17
        )
    with pytest.raises(TrainError, match="strictly increasing"):
        train_mod.sequence_motion_channels(
            [
                {"bbox": [0, 0, 10, 10], "frame_idx": 1},
                {"bbox": [0, 0, 10, 10], "frame_idx": 1},
            ]
        )


def test_pair_motion_features_smooth_vs_jump() -> None:
    left = _observations(0, 10.0)
    smooth_right = _observations(12, 70.0)  # 轨迹衔接
    jump_right = _observations(12, 900.0)   # 远端跳变
    smooth = train_mod.pair_motion_features(left, smooth_right)
    jump = train_mod.pair_motion_features(left, jump_right)
    assert smooth.shape == (11,) and jump.shape == (11,)
    # 连接外推误差:衔接轨迹 ≈ 0,跳变轨迹大。
    assert smooth[2] == pytest.approx(0.0, abs=1e-4)
    assert jump[2] > 1.0
    assert smooth[2] < jump[2]
    # gap=1 帧:sign*log1p(1)。
    assert smooth[1] == pytest.approx(np.log1p(1.0))
    # 同向匀速:方向余弦 = 1,速率差 = 0。
    assert smooth[4] == pytest.approx(1.0)
    assert smooth[3] == pytest.approx(0.0)


def test_pair_motion_features_simultaneous_gap() -> None:
    # 同帧难负(gap ≤ 0):外推误差退化为端点距离,gap 特征 ≤ 0。
    left = _observations(0, 10.0)
    right = _observations(5, 500.0)
    feats = train_mod.pair_motion_features(left, right)
    assert feats[1] <= 0.0
    assert feats[2] == pytest.approx(feats[0])


def test_epoch_zero_matches_generic_baseline(tmp_path: Path) -> None:
    """双 gate=0 的未训练头必须与 generic KPR temporal-pool 基线逐点一致。"""

    fixture = _build_fixture(tmp_path)
    inputs = load_bound_inputs(fixture["cache"], fixture["dataset"])
    arrays = inputs["arrays"]
    seq_index = train_mod.sequence_index(arrays)
    torch.manual_seed(0)
    model = train_mod.TemporalIdentityHead()
    pairs = [row for row in inputs["labels"] if row["split"] == "tune"]
    scored = train_mod.compute_pair_distances(
        model, arrays, pairs, seq_index, inputs["motion"]
    )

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
    comparison = json.loads((fixture["output"] / "tune-comparison.json").read_text())
    assert set(comparison["models"]) == {"generic_kpr_baseline", "v2_motion_head"}
    assert comparison["models"]["generic_kpr_baseline"]["auc"] == 1.0
    assert comparison["models"]["v2_motion_head"]["auc"] == summary["tune_auc"]
    assert record["next_evaluation_recommendation"]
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


def test_load_bound_inputs_rejects_motion_mask_mismatch(tmp_path: Path) -> None:
    fixture = _build_fixture(tmp_path)
    sequences_path = fixture["dataset"] / "dataset_sequences.jsonl"
    rows = [
        json.loads(line)
        for line in sequences_path.read_text().splitlines()
        if line.strip()
    ]
    # 砍掉一帧 observation 并刷新 adapter manifest 绑定 → mask 帧数不符。
    rows[0]["observations"] = rows[0]["observations"][:-1]
    rows[0]["frame_count"] = 11
    _write_jsonl(sequences_path, rows)
    manifest_path = fixture["dataset"] / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    manifest["outputs"]["dataset_sequences.jsonl"] = sha256_file(sequences_path)
    _write_json(manifest_path, manifest)
    cache_manifest_path = fixture["cache"] / "cache-manifest.json"
    cache_manifest = json.loads(cache_manifest_path.read_text())
    cache_manifest["inputs"]["adapter_manifest"]["sha256"] = sha256_file(manifest_path)
    _write_json(cache_manifest_path, cache_manifest)
    with pytest.raises(TrainError, match="frame count mismatch"):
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
            delta_cache=None,
            package=None,
            number_assignments=None,
            unbound_cache=False,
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
                delta_cache=None,
                package=None,
                number_assignments=None,
                unbound_cache=False,
            )
        )


def test_sequence_number_rules() -> None:
    assert train_mod.sequence_number([None, None]) is None
    assert train_mod.sequence_number([7, 7, None]) == 7
    assert train_mod.sequence_number([7, 9]) is None  # 冲突不采信
    assert train_mod.sequence_number([-1, -1]) is None
    assert train_mod.pair_number_flags(None, 7) == (0.0, 0.0, 0.0)
    assert train_mod.pair_number_flags(7, 7) == (1.0, 1.0, 0.0)
    assert train_mod.pair_number_flags(7, 9) == (1.0, 0.0, 1.0)


def _mini_package(root: Path, adapter_manifest: dict) -> tuple[Path, Path]:
    package = root / "mini-package"
    package.mkdir()
    _write_jsonl(
        package / "samples.jsonl",
        [
            {"dataset_sample_id": "ds-0", "source_sample_id": "src-0"},
            {"dataset_sample_id": "ds-1", "source_sample_id": "src-1"},
        ],
    )
    _write_jsonl(
        package / "sequences.jsonl",
        [{"sample_ids": ["ds-0", "ds-1"], "sequence_id": "seq-0"}],
    )
    _write_json(
        package / "manifest.json",
        {
            "outputs": {
                "samples.jsonl": sha256_file(package / "samples.jsonl"),
                "sequences.jsonl": sha256_file(package / "sequences.jsonl"),
            }
        },
    )
    adapter = dict(adapter_manifest)
    adapter["inputs"] = {
        "package": {"manifest_sha256": sha256_file(package / "manifest.json")}
    }
    return package, adapter


def test_load_number_map_happy(tmp_path: Path) -> None:
    package, adapter_inputs = _mini_package(tmp_path, {})
    assignments = tmp_path / "assignments.json"
    _write_json(assignments, {"src-0": {"number": 7}, "src-1": {"number": 7}})
    numbers = train_mod.load_number_map(package, assignments, adapter_inputs)
    assert numbers == {"seq-0": 7}


def test_load_number_map_rejects_unbound_package(tmp_path: Path) -> None:
    package, adapter_inputs = _mini_package(tmp_path, {})
    adapter_inputs["inputs"]["package"]["manifest_sha256"] = "0" * 64
    assignments = tmp_path / "assignments.json"
    _write_json(assignments, {})
    with pytest.raises(TrainError, match="adapter-bound seed"):
        train_mod.load_number_map(package, assignments, adapter_inputs)


def _delta_cache(fixture: dict, root: Path, scale: float = 2.0) -> Path:
    src = fixture["cache"] / "sequence_features.npz"
    arrays = dict(np.load(src))
    arrays["features"] = arrays["features"] * scale
    delta = root / "delta-cache"
    delta.mkdir()
    np.savez(delta / "sequence_features.npz", **arrays)
    manifest = json.loads((fixture["cache"] / "cache-manifest.json").read_text())
    manifest["outputs"]["sequence_features.npz"] = sha256_file(
        delta / "sequence_features.npz"
    )
    _write_json(delta / "cache-manifest.json", manifest)
    return delta


def test_train_with_delta_cache(tmp_path: Path) -> None:
    fixture = _build_fixture(tmp_path)
    delta = _delta_cache(fixture, tmp_path)
    args = _args(fixture)
    args.delta_cache = delta
    args.output = tmp_path / "run-delta"
    manifest = train(args)
    record = json.loads((args.output / "training-record.json").read_text())
    assert record["bindings"]["delta_cache_manifest_sha256"] is not None
    assert "delta_cache_manifest" in manifest["inputs"]
    # epoch 0 仍 ≡ generic 基线(base 路径吃冻结特征)。
    assert record["curve"][0]["tune_auc"] == 1.0


def test_delta_cache_rejects_sequence_mismatch(tmp_path: Path) -> None:
    fixture = _build_fixture(tmp_path)
    delta = _delta_cache(fixture, tmp_path)
    arrays = dict(np.load(delta / "sequence_features.npz"))
    arrays["sequence_ids"] = np.asarray(["zzz"] * len(arrays["sequence_ids"]))
    np.savez(delta / "sequence_features.npz", **arrays)
    manifest = json.loads((delta / "cache-manifest.json").read_text())
    manifest["outputs"]["sequence_features.npz"] = sha256_file(
        delta / "sequence_features.npz"
    )
    _write_json(delta / "cache-manifest.json", manifest)
    with pytest.raises(TrainError, match="sequence_ids do not match"):
        load_bound_inputs(fixture["cache"], fixture["dataset"], delta_cache_dir=delta)


def test_infer_unbound_cache_override(tmp_path: Path) -> None:
    fixture = _build_fixture(tmp_path)
    train(_args(fixture))
    # 另一个合法但不等于训练绑定的 cache:默认拒绝,显式 --unbound-cache 放行。
    other = _delta_cache(fixture, tmp_path, scale=3.0)

    def ns(unbound: bool, out: Path) -> Namespace:
        return Namespace(
            cache=other,
            dataset=fixture["dataset"],
            training_manifest=fixture["output"] / "manifest.json",
            split="tune",
            output=out,
            delta_cache=None,
            package=None,
            number_assignments=None,
            unbound_cache=unbound,
        )

    with pytest.raises(TrainError, match="unbound-cache"):
        infer(ns(False, tmp_path / "infer-bound"))
    manifest = infer(ns(True, tmp_path / "infer-unbound"))
    assert manifest["cache_binding"] == "unbound_override(cross-seed development preview)"


def _pair_features_sidecar(
    path: Path, pair_ids: list[str], names: tuple[str, ...] = ("d_shoe", "d_face")
) -> Path:
    payload = {
        "feature_mode": "handcrafted_pair_distances",
        "features": list(names),
        "pairs": {
            pair_id: {name: 0.5 + 0.1 * j for j, name in enumerate(names)}
            for pair_id in pair_ids
        },
        "schema_version": 1,
    }
    _write_json(path, payload)
    return path


def test_fused_epoch_zero_matches_generic_baseline(tmp_path: Path) -> None:
    """pair MLP 扩维 + 手工特征支路下,gate=0 的未训练头仍须逐点等于基线。"""

    fixture = _build_fixture(tmp_path)
    inputs = load_bound_inputs(fixture["cache"], fixture["dataset"])
    arrays = inputs["arrays"]
    seq_index = train_mod.sequence_index(arrays)
    torch.manual_seed(0)
    model = train_mod.TemporalIdentityHead(pair_features=train_mod.PAIR_FEATURES + 2)
    pairs = [row for row in inputs["labels"] if row["split"] == "tune"]
    extras = {pair["pair_id"]: [3.0, 7.0] for pair in pairs}
    scored = train_mod.compute_pair_distances(
        model, arrays, pairs, seq_index, inputs["motion"], extras=extras
    )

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


def test_load_handcrafted_pair_features_rules(tmp_path: Path) -> None:
    sidecar = _pair_features_sidecar(tmp_path / "pf.json", ["p0"])
    names, raw = train_mod.load_handcrafted_pair_features(sidecar)
    assert names == ["d_shoe", "d_face"]
    assert raw["p0"] == [0.5, 0.6]

    bad = tmp_path / "bad.json"
    _write_json(bad, {"feature_mode": "something_else", "features": ["x"], "pairs": {}})
    with pytest.raises(TrainError, match="not a handcrafted pair distances"):
        train_mod.load_handcrafted_pair_features(bad)

    mismatch = tmp_path / "mismatch.json"
    _write_json(
        mismatch,
        {
            "feature_mode": "handcrafted_pair_distances",
            "features": ["d_shoe", "d_face"],
            "pairs": {"p0": {"d_shoe": 1.0}},
        },
    )
    with pytest.raises(TrainError, match="malformed for pair"):
        train_mod.load_handcrafted_pair_features(mismatch)


def test_impute_handcrafted_features_uses_train_median() -> None:
    names = ["d_shoe", "d_face"]
    raw = {
        "train-a": [10.0, 1.0],
        "train-b": [30.0, None],
        "tune-a": [None, 9.0],
    }
    train_pairs = [{"pair_id": "train-a"}, {"pair_id": "train-b"}]
    required = train_pairs + [{"pair_id": "tune-a"}]
    extras, medians = train_mod.impute_handcrafted_features(
        names, raw, train_pairs, required
    )
    # train 中位数:d_shoe=20(train-a/b),d_face=1.0(仅 train-a 非空)。
    assert medians == [20.0, 1.0]
    assert extras["train-b"] == [30.0, 1.0]  # train 缺值同样用 train 中位数
    assert extras["tune-a"] == [20.0, 9.0]  # tune 缺值不许用 tune 统计

    with pytest.raises(TrainError, match="lack pairs"):
        train_mod.impute_handcrafted_features(names, raw, train_pairs, [
            {"pair_id": "train-a"}, {"pair_id": "ghost"}
        ])
    with pytest.raises(TrainError, match="entirely missing on train"):
        train_mod.impute_handcrafted_features(
            names,
            {"train-a": [None, 1.0], "tune-a": [5.0, 9.0]},
            [{"pair_id": "train-a"}],
            [{"pair_id": "train-a"}, {"pair_id": "tune-a"}],
        )


def test_train_fused_end_to_end(tmp_path: Path) -> None:
    fixture = _build_fixture(tmp_path)
    pair_ids = ["train-p0", "train-p1", "tune-p0", "tune-p1"]
    sidecar = _pair_features_sidecar(tmp_path / "pf.json", pair_ids)
    args = _args(fixture)
    args.pair_features = sidecar
    manifest = train(args)
    summary = manifest["summary"]
    record = json.loads((fixture["output"] / "training-record.json").read_text())
    assert record["config"]["pair_features"] == train_mod.PAIR_FEATURES + 2
    assert record["bindings"]["pair_features_sha256"] == sha256_file(sidecar)
    assert record["model"]["pair_features"][-2:] == ["d_shoe", "d_face"]
    assert len(record["model"]["pair_features_handcrafted_medians_train"]) == 2
    base_model = train_mod.TemporalIdentityHead(dim=32, heads=2, ff_dim=64)
    base_params = sum(p.numel() for p in base_model.parameters())
    assert summary["param_count"] == base_params + 2 * train_mod.MOTION_PROJ_DIM
    assert manifest["inputs"]["pair_features"]["sha256"] == sha256_file(sidecar)

    # 融合权重可经 infer 复算(维度从 record config 恢复,sidecar 绑定校验)。
    infer_output = tmp_path / "infer-tune-fused"
    infer_manifest = infer(
        Namespace(
            cache=fixture["cache"],
            dataset=fixture["dataset"],
            training_manifest=fixture["output"] / "manifest.json",
            split="tune",
            output=infer_output,
            delta_cache=None,
            package=None,
            number_assignments=None,
            pair_features=sidecar,
            unbound_cache=False,
        )
    )
    assert infer_manifest["summary"] == {"pairs": 2}

    # 融合模型缺 sidecar 必须拒绝。
    with pytest.raises(TrainError, match="--pair-features is required"):
        infer(
            Namespace(
                cache=fixture["cache"],
                dataset=fixture["dataset"],
                training_manifest=fixture["output"] / "manifest.json",
                split="tune",
                output=tmp_path / "infer-missing",
                delta_cache=None,
                package=None,
                number_assignments=None,
                pair_features=None,
                unbound_cache=False,
            )
        )


def test_train_fused_rejects_incomplete_sidecar(tmp_path: Path) -> None:
    fixture = _build_fixture(tmp_path)
    sidecar = _pair_features_sidecar(tmp_path / "pf.json", ["train-p0", "tune-p0"])
    args = _args(fixture)
    args.pair_features = sidecar
    with pytest.raises(TrainError, match="lack pairs"):
        train(args)
