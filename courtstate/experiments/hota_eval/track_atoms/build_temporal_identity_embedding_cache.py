"""Build the frozen-KPR embedding cache for temporal identity training.

把 adapter(training 模式)数据集视图与三场 game 的既有 KPR embedding 产物
绑定成训练缓存:逐 observation 经 seed package samples 解析到
source_sample_id,再对应到 embeddings.jsonl 的逐帧 9x512 part embedding。
全链 checksum 验证(adapter manifest → package manifest → kpr manifest →
embeddings / checkpoint),任何一环不符即失败关闭,不降级、不补造。

与 adapter 一样,本脚本刻意不 import 同目录模块(它们顶层依赖 cv2),
sha256/jsonl 助手在本文件内自实现。numpy 仅用于写出 npz 特征块。
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

REQUIRED_CHECKPOINT_SHA256 = (
    "9bea1e6dd887fb7af8c2f154912cce846c8c809c4c2357df4b89282889b31a20"
)
EXPECTED_PARTS = 9
EXPECTED_DIM = 512
TARGET_WINDOW_MAX = 16


class CacheError(Exception):
    """绑定不符、覆盖缺失、checksum 不符或格式非法,失败关闭。"""


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_json(path: Path, payload: object) -> None:
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def _load_json(path: Path, description: str) -> dict:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise CacheError(f"{description} is unreadable: {exc}") from exc
    if not isinstance(payload, dict):
        raise CacheError(f"{description} root must be a JSON object")
    return payload


def _load_rows(path: Path, description: str) -> list[dict]:
    try:
        text = path.read_text(encoding="utf-8")
    except OSError as exc:
        raise CacheError(f"{description} is unreadable: {exc}") from exc
    rows = []
    for line in text.splitlines():
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError as exc:
            raise CacheError(f"{description} has an invalid JSON line") from exc
        if not isinstance(row, dict):
            raise CacheError(f"{description} rows must be JSON objects")
        rows.append(row)
    return rows


def _load_bound_package(package_dir: Path) -> dict:
    """重算 seed package manifest outputs checksum;不信任自报值。"""

    manifest_path = package_dir / "manifest.json"
    if not package_dir.is_dir() or not manifest_path.is_file():
        raise CacheError(f"package is incomplete: {package_dir}")
    manifest = _load_json(manifest_path, "package manifest")
    outputs = manifest.get("outputs")
    if not isinstance(outputs, dict):
        raise CacheError("package manifest has no output bindings")
    for name in ("private_pairs.jsonl", "samples.jsonl", "sequences.jsonl"):
        expected = outputs.get(name)
        file = package_dir / name
        if not isinstance(expected, str) or not file.is_file():
            raise CacheError(f"package manifest does not bind {name}")
        if sha256_file(file) != expected:
            raise CacheError(f"package output checksum mismatch: {name}")
    return {
        "manifest": manifest,
        "manifest_sha256": sha256_file(manifest_path),
        "samples": _load_rows(package_dir / "samples.jsonl", "package samples"),
    }


def _load_bound_dataset(dataset_dir: Path, package_manifest_sha256: str) -> dict:
    """核对 adapter 输出确为 training 模式且绑定本 package。"""

    manifest_path = dataset_dir / "manifest.json"
    sequences_path = dataset_dir / "dataset_sequences.jsonl"
    labels_path = dataset_dir / "private_labels.jsonl"
    for path in (manifest_path, sequences_path, labels_path):
        if not path.is_file():
            raise CacheError(f"adapter output is missing: {path}")
    manifest = _load_json(manifest_path, "adapter manifest")
    if manifest.get("mode") != "training" or manifest.get("training_allowed") is not True:
        raise CacheError("adapter output is not a training-mode dataset view")
    bound = (manifest.get("inputs") or {}).get("package") or {}
    if bound.get("manifest_sha256") != package_manifest_sha256:
        raise CacheError("adapter manifest does not bind this package")
    outputs = manifest.get("outputs") or {}
    if outputs.get("dataset_sequences.jsonl") != sha256_file(sequences_path):
        raise CacheError("adapter dataset_sequences checksum mismatch")
    if outputs.get("private_labels.jsonl") != sha256_file(labels_path):
        raise CacheError("adapter private_labels checksum mismatch")
    return {
        "manifest": manifest,
        "manifest_sha256": sha256_file(manifest_path),
        "sequences": _load_rows(sequences_path, "adapter sequences"),
    }


def _load_bound_game(kpr_manifest_path: Path, checkpoint_sha256: str) -> dict:
    """核对单场 kpr manifest:checkpoint 哈希、embeddings/samples 绑定。"""

    kpr_manifest = _load_json(kpr_manifest_path, "kpr manifest")
    inputs = kpr_manifest.get("inputs") or {}
    checkpoint = inputs.get("checkpoint") or {}
    if checkpoint.get("sha256") != checkpoint_sha256:
        raise CacheError(
            f"kpr manifest binds an unexpected checkpoint: {kpr_manifest_path}"
        )
    checkpoint_path = Path(str(checkpoint.get("path", "")))
    if not checkpoint_path.is_file() or sha256_file(checkpoint_path) != checkpoint_sha256:
        raise CacheError(f"KPR checkpoint file mismatch: {checkpoint_path}")
    output = kpr_manifest.get("output") or {}
    embeddings_path = Path(str(output.get("path", "")))
    if not embeddings_path.is_file() or sha256_file(embeddings_path) != output.get("sha256"):
        raise CacheError(f"embeddings checksum mismatch: {embeddings_path}")
    samples = inputs.get("samples") or {}
    samples_path = Path(str(samples.get("path", "")))
    if not samples_path.is_file() or sha256_file(samples_path) != samples.get("sha256"):
        raise CacheError(f"KPR input samples checksum mismatch: {samples_path}")
    rows = _load_rows(embeddings_path, "embeddings")
    games = set()
    indexed = {}
    for row in rows:
        sample_id = row.get("sample_id")
        if not isinstance(sample_id, str) or "::" not in sample_id:
            raise CacheError("embeddings row has invalid sample_id")
        if sample_id in indexed:
            raise CacheError(f"duplicate embeddings sample: {sample_id}")
        embedding = row.get("embedding")
        visibility = row.get("visibility_scores")
        if (
            not isinstance(embedding, list)
            or len(embedding) != EXPECTED_PARTS
            or any(
                not isinstance(part, list) or len(part) != EXPECTED_DIM
                for part in embedding
            )
            or not isinstance(visibility, list)
            or len(visibility) != EXPECTED_PARTS
        ):
            raise CacheError(f"embeddings row has invalid shape: {sample_id}")
        games.add(sample_id.split("::", 1)[0])
        indexed[sample_id] = row
    if len(games) != 1:
        raise CacheError(f"embeddings file mixes games: {sorted(games)}")
    return {
        "checkpoint": checkpoint,
        "embeddings_path": embeddings_path,
        "embeddings_sha256": output.get("sha256"),
        "game_id": games.pop(),
        "kpr_manifest_path": kpr_manifest_path,
        "kpr_manifest_sha256": sha256_file(kpr_manifest_path),
        "rows": indexed,
        "samples": samples,
    }


def _resolve_sample_index(samples: list[dict]) -> dict[tuple, dict]:
    """package samples 按 (game_id, frame_idx, frame_sha256, bbox) 建索引。"""

    index: dict[tuple, dict] = {}
    for row in samples:
        key = (
            row.get("game_id"),
            row.get("frame_idx"),
            row.get("frame_sha256"),
            json.dumps(row.get("bbox"), sort_keys=True),
        )
        if key in index:
            raise CacheError(f"package samples have duplicate observation: {key}")
        index[key] = row
    return index


def build_cache(
    dataset_dir: Path,
    package_dir: Path,
    kpr_manifest_paths: list[Path],
    output: Path,
    checkpoint_sha256: str | None = None,
    exclude_games: list[str] | None = None,
) -> dict:
    if output.exists():
        raise FileExistsError(f"output already exists: {output}")
    if checkpoint_sha256 is None:
        checkpoint_sha256 = REQUIRED_CHECKPOINT_SHA256
    package = _load_bound_package(package_dir)
    dataset = _load_bound_dataset(dataset_dir, package["manifest_sha256"])
    # 期望游戏集合从 seed package samples 派生(v3=3 场,v4=4 场),不再硬编码。
    expected_games = {row.get("game_id") for row in package["samples"]}
    if not expected_games or any(not isinstance(g, str) for g in expected_games):
        raise CacheError("package samples have invalid game_id set")
    # 封存场次(如已考过作废的 test split)可显式排除:其序列不进缓存,
    # 全程无任何进程读取其 embedding;排除不在 package 里的场次 fail-closed。
    excluded = set(exclude_games or [])
    unknown_excluded = excluded - expected_games
    if unknown_excluded:
        raise CacheError(
            f"excluded games not in package samples: {sorted(unknown_excluded)}"
        )
    required_games = expected_games - excluded
    games = {}
    for path in kpr_manifest_paths:
        game = _load_bound_game(path, checkpoint_sha256)
        if game["game_id"] in games:
            raise CacheError(f"duplicate kpr manifest for game: {game['game_id']}")
        games[game["game_id"]] = game
    if set(games) != required_games:
        raise CacheError(
            f"kpr manifests must cover exactly {sorted(required_games)};"
            f" got {sorted(games)}"
        )

    sample_index = _resolve_sample_index(package["samples"])
    sequences = sorted(
        (
            row
            for row in dataset["sequences"]
            if row.get("game_id") not in excluded
        ),
        key=lambda row: row["sequence_id"],
    )
    sequence_ids: list[str] = []
    features = np.zeros(
        (len(sequences), TARGET_WINDOW_MAX, EXPECTED_PARTS, EXPECTED_DIM),
        dtype=np.float32,
    )
    visibility = np.zeros(
        (len(sequences), TARGET_WINDOW_MAX, EXPECTED_PARTS), dtype=np.float32
    )
    quality = np.zeros((len(sequences), TARGET_WINDOW_MAX), dtype=np.float32)
    mask = np.zeros((len(sequences), TARGET_WINDOW_MAX), dtype=np.float32)
    frame_total = 0
    for seq_idx, sequence in enumerate(sequences):
        sequence_ids.append(sequence["sequence_id"])
        observations = sequence.get("observations")
        attention = sequence.get("attention_mask")
        if not isinstance(observations, list) or not isinstance(attention, list):
            raise CacheError(f"adapter sequence malformed: {sequence['sequence_id']}")
        if len(observations) > TARGET_WINDOW_MAX or len(attention) != TARGET_WINDOW_MAX:
            raise CacheError(
                f"adapter sequence violates window contract: {sequence['sequence_id']}"
            )
        expected_attention = [1] * len(observations) + [0] * (
            TARGET_WINDOW_MAX - len(observations)
        )
        if [int(flag) for flag in attention] != expected_attention:
            raise CacheError(
                f"adapter attention_mask inconsistent: {sequence['sequence_id']}"
            )
        game = games.get(sequence.get("game_id"))
        if game is None:
            raise CacheError(
                f"adapter sequence has unexpected game: {sequence['sequence_id']}"
            )
        mask[seq_idx] = np.asarray(attention, dtype=np.float32)
        for obs_idx, observation in enumerate(observations):
            key = (
                sequence.get("game_id"),
                observation.get("frame_idx"),
                observation.get("frame_sha256"),
                json.dumps(observation.get("bbox"), sort_keys=True),
            )
            sample = sample_index.get(key)
            if sample is None:
                raise CacheError(f"observation not found in package samples: {key}")
            source_id = sample.get("source_sample_id")
            row = game["rows"].get(source_id)
            if row is None:
                raise CacheError(f"no embedding for package sample: {source_id}")
            if int(row["frame_idx"]) != int(observation["frame_idx"]):
                raise CacheError(f"embedding frame_idx mismatch: {source_id}")
            features[seq_idx, obs_idx] = np.asarray(
                row["embedding"], dtype=np.float32
            )
            visibility[seq_idx, obs_idx] = np.asarray(
                row["visibility_scores"], dtype=np.float32
            )
            quality[seq_idx, obs_idx] = float(row.get("quality_score") or 0.0)
            frame_total += 1
        if int(sequence.get("frame_count")) != len(observations):
            raise CacheError(
                f"adapter frame_count mismatch: {sequence['sequence_id']}"
            )

    output.mkdir(parents=True)
    npz_path = output / "sequence_features.npz"
    np.savez(
        npz_path,
        features=features,
        mask=mask,
        quality=quality,
        sequence_ids=np.asarray(sequence_ids),
        visibility=visibility,
    )
    manifest = {
        "cache_mode": "temporal_identity_embedding_cache",
        "checkpoint_sha256": checkpoint_sha256,
        "competition": "CBA",
        "excluded_games": sorted(excluded),
        "games": {
            game_id: {
                "checkpoint": game["checkpoint"],
                "embeddings": {
                    "path": str(game["embeddings_path"]),
                    "sha256": game["embeddings_sha256"],
                },
                "kpr_manifest": {
                    "path": str(game["kpr_manifest_path"]),
                    "sha256": game["kpr_manifest_sha256"],
                },
                "samples": game["samples"],
            }
            for game_id, game in sorted(games.items())
        },
        "gold_eligible": False,
        "inputs": {
            "adapter_manifest": {
                "path": str(dataset_dir / "manifest.json"),
                "sha256": dataset["manifest_sha256"],
            },
            "package_manifest": {
                "path": str(package_dir / "manifest.json"),
                "sha256": package["manifest_sha256"],
            },
        },
        "outputs": {"sequence_features.npz": sha256_file(npz_path)},
        "schema_version": 1,
        "summary": {
            "embedding_dim": EXPECTED_DIM,
            "frames": frame_total,
            "games": len(games),
            "parts": EXPECTED_PARTS,
            "sequences": len(sequences),
            "window": TARGET_WINDOW_MAX,
        },
        "training_allowed": True,
    }
    write_json(output / "cache-manifest.json", manifest)
    return manifest


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True, type=Path)
    parser.add_argument("--package", required=True, type=Path)
    parser.add_argument(
        "--kpr-manifest", required=True, type=Path, action="append", dest="kpr_manifests"
    )
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument(
        "--checkpoint-sha256",
        default=None,
        help="期望的 backbone checkpoint sha256(缺省=冻结 KPR;微调产物须显式传入微调权重 sha)",
    )
    parser.add_argument(
        "--exclude-game",
        action="append",
        default=None,
        dest="exclude_games",
        help="显式排除的封存场次(可重复):其序列不进缓存、embedding 不被读取;"
        "排除 package 之外的场次会 fail-closed",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        manifest = build_cache(
            args.dataset,
            args.package,
            args.kpr_manifests,
            args.output,
            args.checkpoint_sha256,
            args.exclude_games,
        )
    except (
        CacheError,
        FileExistsError,
        FileNotFoundError,
        ValueError,
        json.JSONDecodeError,
    ) as exc:
        print(str(exc), file=sys.stderr)
        return 2
    print(json.dumps(manifest["summary"], sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
