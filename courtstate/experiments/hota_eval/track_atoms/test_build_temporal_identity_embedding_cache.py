from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

import build_temporal_identity_embedding_cache as cache_mod
from build_temporal_identity_embedding_cache import (
    CacheError,
    build_cache,
    sha256_file,
)

GAMES = ("game-a", "game-b", "game-c")
PARTS = 2
DIM = 4


def _write_json(path: Path, payload: object) -> None:
    path.write_text(json.dumps(payload, sort_keys=True), encoding="utf-8")


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    path.write_text(
        "".join(json.dumps(row, sort_keys=True) + "\n" for row in rows),
        encoding="utf-8",
    )


def _embedding(parts: int = PARTS, dim: int = DIM) -> list[list[float]]:
    return [[float(p * dim + d) / 100.0 for d in range(dim)] for p in range(parts)]


def _build_package(root: Path) -> Path:
    package = root / "package"
    package.mkdir()
    samples = []
    sequences = []
    pairs = []
    for game in GAMES:
        for seq in range(2):
            sequence_id = f"{game}-seq-{seq}"
            sample_ids = []
            for frame in (10, 11):
                sample_id = f"{game}::component-sample-{seq}{frame}"
                frame_sha = f"sha-{game}-{seq}-{frame}"
                samples.append(
                    {
                        "bbox": [1, 2, 30, 40],
                        "dataset_sample_id": f"ds-{sample_id}",
                        "frame_idx": frame,
                        "frame_sha256": frame_sha,
                        "game_id": game,
                        "source_sample_id": sample_id,
                    }
                )
                sample_ids.append(f"ds-{sample_id}")
            sequences.append(
                {
                    "game_id": game,
                    "sample_ids": sample_ids,
                    "sequence_id": sequence_id,
                    "split": "train",
                }
            )
        pairs.append(
            {
                "label": "same_identity",
                "left_sequence_id": f"{game}-seq-0",
                "pair_id": f"pair-{game}",
                "right_sequence_id": f"{game}-seq-1",
                "split": "train",
            }
        )
    _write_jsonl(package / "samples.jsonl", samples)
    _write_jsonl(package / "sequences.jsonl", sequences)
    _write_jsonl(package / "private_pairs.jsonl", pairs)
    _write_json(
        package / "manifest.json",
        {
            "competition": "CBA",
            "outputs": {
                name: sha256_file(package / name)
                for name in (
                    "private_pairs.jsonl",
                    "samples.jsonl",
                    "sequences.jsonl",
                )
            },
        },
    )
    return package


def _build_dataset(root: Path, package: Path) -> Path:
    dataset = root / "dataset"
    dataset.mkdir()
    samples = [
        json.loads(line)
        for line in (package / "samples.jsonl").read_text().splitlines()
        if line.strip()
    ]
    sequences = [
        json.loads(line)
        for line in (package / "sequences.jsonl").read_text().splitlines()
        if line.strip()
    ]
    by_id = {row["dataset_sample_id"]: row for row in samples}
    public = []
    for sequence in sequences:
        observations = [
            {
                "bbox": by_id[sample_id]["bbox"],
                "frame_idx": by_id[sample_id]["frame_idx"],
                "frame_sha256": by_id[sample_id]["frame_sha256"],
            }
            for sample_id in sequence["sample_ids"]
        ]
        public.append(
            {
                "attention_mask": [1] * len(observations)
                + [0] * (16 - len(observations)),
                "frame_count": len(observations),
                "game_id": sequence["game_id"],
                "observations": observations,
                "sequence_id": sequence["sequence_id"],
                "split": sequence["split"],
            }
        )
    labels = [
        json.loads(line)
        for line in (package / "private_pairs.jsonl").read_text().splitlines()
        if line.strip()
    ]
    _write_jsonl(dataset / "dataset_sequences.jsonl", public)
    _write_jsonl(dataset / "private_labels.jsonl", labels)
    _write_json(
        dataset / "manifest.json",
        {
            "inputs": {
                "package": {
                    "manifest_sha256": sha256_file(package / "manifest.json"),
                    "path": str(package),
                }
            },
            "mode": "training",
            "outputs": {
                "dataset_sequences.jsonl": sha256_file(
                    dataset / "dataset_sequences.jsonl"
                ),
                "private_labels.jsonl": sha256_file(dataset / "private_labels.jsonl"),
            },
            "training_allowed": True,
        },
    )
    return dataset


def _build_game(root: Path, package: Path, game: str) -> Path:
    artifacts = root / f"artifacts-{game}"
    artifacts.mkdir()
    checkpoint = artifacts / "checkpoint.pth.tar"
    checkpoint.write_bytes(b"frozen-kpr-shared")
    samples_file = artifacts / "kpr-samples.jsonl"
    samples_file.write_text("{}\n", encoding="utf-8")
    rows = []
    package_samples = [
        json.loads(line)
        for line in (package / "samples.jsonl").read_text().splitlines()
        if line.strip()
    ]
    for sample in package_samples:
        if sample["game_id"] != game:
            continue
        rows.append(
            {
                "embedding": _embedding(),
                "frame_idx": sample["frame_idx"],
                "quality_score": 0.5,
                "sample_id": sample["source_sample_id"],
                "visibility_scores": [1.0, 0.0],
            }
        )
    embeddings = artifacts / "embeddings.jsonl"
    _write_jsonl(embeddings, rows)
    manifest = artifacts / "kpr-manifest.json"
    _write_json(
        manifest,
        {
            "inputs": {
                "checkpoint": {
                    "path": str(checkpoint),
                    "sha256": sha256_file(checkpoint),
                },
                "samples": {
                    "path": str(samples_file),
                    "sha256": sha256_file(samples_file),
                },
            },
            "output": {"path": str(embeddings), "sha256": sha256_file(embeddings)},
        },
    )
    return manifest


@pytest.fixture()
def fixture(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> dict:
    package = _build_package(tmp_path)
    dataset = _build_dataset(tmp_path, package)
    manifests = [_build_game(tmp_path, package, game) for game in GAMES]
    checkpoint = tmp_path / f"artifacts-{GAMES[0]}" / "checkpoint.pth.tar"
    monkeypatch.setattr(
        cache_mod, "REQUIRED_CHECKPOINT_SHA256", sha256_file(checkpoint)
    )
    monkeypatch.setattr(cache_mod, "EXPECTED_PARTS", PARTS)
    monkeypatch.setattr(cache_mod, "EXPECTED_DIM", DIM)
    return {
        "dataset": dataset,
        "manifests": manifests,
        "output": tmp_path / "cache",
        "package": package,
        "root": tmp_path,
    }


def test_build_cache_happy_path(fixture: dict) -> None:
    manifest = build_cache(
        fixture["dataset"],
        fixture["package"],
        fixture["manifests"],
        fixture["output"],
    )
    summary = manifest["summary"]
    assert summary["sequences"] == 6
    assert summary["frames"] == 12
    assert summary["games"] == 3
    arrays = np.load(fixture["output"] / "sequence_features.npz")
    assert arrays["features"].shape == (6, 16, PARTS, DIM)
    assert arrays["visibility"].shape == (6, 16, PARTS)
    assert arrays["mask"][0].tolist() == [1.0, 1.0] + [0.0] * 14
    # 特征值与 fixture embedding 一致;mask 外为 0。
    assert np.allclose(arrays["features"][0, 0], np.asarray(_embedding()))
    assert arrays["features"][0, 2].sum() == 0.0
    ids = arrays["sequence_ids"].tolist()
    assert ids == sorted(ids)
    assert (fixture["output"] / "cache-manifest.json").is_file()


def test_build_cache_refuses_existing_output(fixture: dict) -> None:
    fixture["output"].mkdir()
    with pytest.raises(FileExistsError):
        build_cache(
            fixture["dataset"],
            fixture["package"],
            fixture["manifests"],
            fixture["output"],
        )


def test_build_cache_rejects_wrong_checkpoint(
    fixture: dict, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(cache_mod, "REQUIRED_CHECKPOINT_SHA256", "0" * 64)
    with pytest.raises(CacheError, match="checkpoint"):
        build_cache(
            fixture["dataset"],
            fixture["package"],
            fixture["manifests"],
            fixture["output"],
        )


def test_build_cache_rejects_missing_embedding(fixture: dict) -> None:
    embeddings = fixture["root"] / f"artifacts-{GAMES[0]}" / "embeddings.jsonl"
    rows = [
        json.loads(line)
        for line in embeddings.read_text().splitlines()
        if line.strip()
    ]
    _write_jsonl(embeddings, rows[1:])
    manifest_path = fixture["root"] / f"artifacts-{GAMES[0]}" / "kpr-manifest.json"
    manifest = json.loads(manifest_path.read_text())
    manifest["output"]["sha256"] = sha256_file(embeddings)
    _write_json(manifest_path, manifest)
    with pytest.raises(CacheError, match="no embedding"):
        build_cache(
            fixture["dataset"],
            fixture["package"],
            fixture["manifests"],
            fixture["output"],
        )


def test_build_cache_rejects_tampered_embeddings(fixture: dict) -> None:
    embeddings = fixture["root"] / f"artifacts-{GAMES[0]}" / "embeddings.jsonl"
    embeddings.write_text(embeddings.read_text() + " ", encoding="utf-8")
    with pytest.raises(CacheError, match="embeddings checksum mismatch"):
        build_cache(
            fixture["dataset"],
            fixture["package"],
            fixture["manifests"],
            fixture["output"],
        )


def test_build_cache_rejects_adapter_binding_mismatch(fixture: dict) -> None:
    manifest_path = fixture["dataset"] / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    manifest["inputs"]["package"]["manifest_sha256"] = "f" * 64
    _write_json(manifest_path, manifest)
    with pytest.raises(CacheError, match="does not bind this package"):
        build_cache(
            fixture["dataset"],
            fixture["package"],
            fixture["manifests"],
            fixture["output"],
        )


def test_build_cache_rejects_missing_game(fixture: dict) -> None:
    with pytest.raises(CacheError, match="cover exactly"):
        build_cache(
            fixture["dataset"],
            fixture["package"],
            fixture["manifests"][:2],
            fixture["output"],
        )


def test_build_cache_rejects_game_outside_package(fixture: dict) -> None:
    # 游戏集合从 package 派生:多给一场 package 没有的 game 必须拒绝。
    artifacts = fixture["root"] / "artifacts-game-d"
    artifacts.mkdir()
    checkpoint = fixture["root"] / f"artifacts-{GAMES[0]}" / "checkpoint.pth.tar"
    samples_file = artifacts / "kpr-samples.jsonl"
    samples_file.write_text("{}\n", encoding="utf-8")
    embeddings = artifacts / "embeddings.jsonl"
    _write_jsonl(
        embeddings,
        [
            {
                "embedding": _embedding(),
                "frame_idx": 1,
                "quality_score": 0.5,
                "sample_id": "game-d::component-sample-x",
                "visibility_scores": [1.0, 0.0],
            }
        ],
    )
    manifest = artifacts / "kpr-manifest.json"
    _write_json(
        manifest,
        {
            "inputs": {
                "checkpoint": {
                    "path": str(checkpoint),
                    "sha256": sha256_file(checkpoint),
                },
                "samples": {
                    "path": str(samples_file),
                    "sha256": sha256_file(samples_file),
                },
            },
            "output": {"path": str(embeddings), "sha256": sha256_file(embeddings)},
        },
    )
    with pytest.raises(CacheError, match="cover exactly"):
        build_cache(
            fixture["dataset"],
            fixture["package"],
            fixture["manifests"] + [manifest],
            fixture["output"],
        )


def test_build_cache_rejects_unknown_observation(fixture: dict) -> None:
    sequences_path = fixture["dataset"] / "dataset_sequences.jsonl"
    rows = [
        json.loads(line)
        for line in sequences_path.read_text().splitlines()
        if line.strip()
    ]
    rows[0]["observations"][0]["frame_sha256"] = "tampered"
    _write_jsonl(sequences_path, rows)
    manifest_path = fixture["dataset"] / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    manifest["outputs"]["dataset_sequences.jsonl"] = sha256_file(sequences_path)
    _write_json(manifest_path, manifest)
    with pytest.raises(CacheError, match="not found in package samples"):
        build_cache(
            fixture["dataset"],
            fixture["package"],
            fixture["manifests"],
            fixture["output"],
        )


def test_build_cache_excludes_sealed_game(fixture: dict) -> None:
    # 显式排除 package 内一场(封存 test):其序列不进缓存,manifest 只绑其余场次。
    manifest = build_cache(
        fixture["dataset"],
        fixture["package"],
        fixture["manifests"][:2],
        fixture["output"],
        exclude_games=[GAMES[2]],
    )
    summary = manifest["summary"]
    assert summary["games"] == 2
    assert summary["sequences"] == 4
    assert summary["frames"] == 8
    assert manifest["excluded_games"] == [GAMES[2]]
    arrays = np.load(fixture["output"] / "sequence_features.npz")
    ids = [str(sequence_id) for sequence_id in arrays["sequence_ids"].tolist()]
    assert ids == sorted(ids)
    assert all(not sequence_id.startswith(GAMES[2]) for sequence_id in ids)


def test_build_cache_rejects_unknown_excluded_game(fixture: dict) -> None:
    with pytest.raises(CacheError, match="excluded games not in package"):
        build_cache(
            fixture["dataset"],
            fixture["package"],
            fixture["manifests"],
            fixture["output"],
            exclude_games=["game-zzz"],
        )


def test_build_cache_rejects_excluded_game_manifest_still_given(
    fixture: dict,
) -> None:
    # 排除了 game-c 却仍给它的 kpr manifest:覆盖集合不符,fail-closed。
    with pytest.raises(CacheError, match="cover exactly"):
        build_cache(
            fixture["dataset"],
            fixture["package"],
            fixture["manifests"],
            fixture["output"],
            exclude_games=[GAMES[2]],
        )
