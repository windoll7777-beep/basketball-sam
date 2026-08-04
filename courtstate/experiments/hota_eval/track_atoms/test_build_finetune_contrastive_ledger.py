from __future__ import annotations

import json
from pathlib import Path

import pytest

import build_finetune_contrastive_ledger as ledger_mod
from build_finetune_contrastive_ledger import (
    LedgerError,
    build_component_index,
    build_ledger,
    sha256_file,
    swin_freeze_rule,
)


def _write_json(path: Path, payload: object) -> None:
    path.write_text(json.dumps(payload, sort_keys=True), encoding="utf-8")


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    path.write_text(
        "".join(json.dumps(row, sort_keys=True) + "\n" for row in rows),
        encoding="utf-8",
    )


def _package(root: Path, game: str, pairs: list[dict], n_frames: int = 3) -> Path:
    package = root / f"pkg-{game}"
    package.mkdir()
    samples = []
    sequences = []
    sequence_ids = sorted(
        {pair["left_sequence_id"] for pair in pairs}
        | {pair["right_sequence_id"] for pair in pairs}
    )
    for sequence_id in sequence_ids:
        sample_ids = []
        for frame in range(n_frames):
            sample_id = f"{game}::{sequence_id}-s{frame}"
            samples.append(
                {
                    "bbox": [0, 0, 10, 20],
                    "frame_idx": frame,
                    "frame_path": f"frames/f{frame}.jpg",
                    "game_id": game,
                    "sample_id": sample_id,
                    "source_tracklet_id": 7,
                }
            )
            sample_ids.append(sample_id)
        sequences.append(
            {
                "game_id": game,
                "sample_ids": sample_ids,
                "sequence_id": sequence_id,
                "split": "train",
            }
        )
    _write_jsonl(package / "samples.jsonl", samples)
    _write_jsonl(package / "sequences.jsonl", sequences)
    _write_jsonl(package / "private_pairs.jsonl", pairs)
    _write_json(
        package / "manifest.json",
        {
            "outputs": {
                name: sha256_file(package / name)
                for name in ("private_pairs.jsonl", "samples.jsonl", "sequences.jsonl")
            }
        },
    )
    return package


def _pairs() -> list[dict]:
    return [
        {
            "hard_negative": False,
            "label": "same_identity",
            "left_component_id": "comp-a",
            "left_sequence_id": "seq-0",
            "pair_id": "p0",
            "right_component_id": "comp-a",
            "right_sequence_id": "seq-1",
        },
        {
            "hard_negative": True,
            "label": "different_identity",
            "left_component_id": "comp-a",
            "left_sequence_id": "seq-1",
            "pair_id": "p1",
            "right_component_id": "comp-b",
            "right_sequence_id": "seq-2",
        },
    ]


def test_build_component_index_happy() -> None:
    pairs = _pairs()
    sequences = [
        {"sample_ids": ["s1"], "sequence_id": "seq-0"},
        {"sample_ids": ["s2"], "sequence_id": "seq-1"},
        {"sample_ids": ["s3"], "sequence_id": "seq-2"},
    ]
    samples = [{"sample_id": "s1"}, {"sample_id": "s2"}, {"sample_id": "s3"}]
    sequence_component, component_samples, hard_edges = build_component_index(
        pairs, sequences, samples
    )
    assert sequence_component == {"seq-0": "comp-a", "seq-1": "comp-a", "seq-2": "comp-b"}
    assert component_samples == {"comp-a": ["s1", "s2"], "comp-b": ["s3"]}
    assert hard_edges == [("comp-a", "comp-b")]


def test_build_component_index_rejects_conflicting_component() -> None:
    pairs = _pairs() + [
        {
            "hard_negative": False,
            "label": "same_identity",
            "left_component_id": "comp-c",
            "left_sequence_id": "seq-0",
            "pair_id": "p2",
            "right_component_id": "comp-c",
            "right_sequence_id": "seq-1",
        }
    ]
    sequences = [{"sample_ids": ["s1"], "sequence_id": "seq-0"}]
    with pytest.raises(LedgerError, match="two components"):
        build_component_index(pairs, sequences, [{"sample_id": "s1"}])


def test_build_component_index_rejects_orphan_sequence() -> None:
    with pytest.raises(LedgerError, match="no component binding"):
        build_component_index(
            _pairs(),
            [{"sample_ids": ["s9"], "sequence_id": "seq-9"}],
            [{"sample_id": "s9"}],
        )


def test_swin_freeze_rule() -> None:
    prefix = "backbone_appearance_feature_extractor.model.layers"
    assert swin_freeze_rule(f"{prefix}.0.blocks.0.attn.qkv.weight", 4) is True
    assert swin_freeze_rule(f"{prefix}.2.blocks.5.mlp.fc1.weight", 4) is True
    assert swin_freeze_rule(f"{prefix}.3.blocks.1.mlp.fc1.weight", 4) is False
    assert swin_freeze_rule(
        "backbone_appearance_feature_extractor.patch_embed.proj.weight", 4
    ) is True
    assert swin_freeze_rule("msf.fuse.weight", 4) is False
    assert swin_freeze_rule("parts_after_pooling_dim_reduce.weight", 4) is False


def test_build_ledger_end_to_end(tmp_path: Path) -> None:
    package = _package(tmp_path, "game-a", _pairs())
    pose = tmp_path / "pose.jsonl"
    pose.write_text("{}\n", encoding="utf-8")
    manifest = build_ledger([package], [pose], tmp_path / "ledger")
    assert manifest["summary"] == {
        "components": 2,
        "games": 1,
        "hard_negative_edges": 1,
        "samples": 9,
    }
    rows = [
        json.loads(line)
        for line in (tmp_path / "ledger" / "contrastive-ledger.jsonl")
        .read_text()
        .splitlines()
        if line.strip()
    ]
    assert len(rows) == 9
    assert {row["component_id"] for row in rows} == {"comp-a", "comp-b"}
    assert all("label" not in row for row in rows)


def test_build_ledger_rejects_tampered_package(tmp_path: Path) -> None:
    package = _package(tmp_path, "game-a", _pairs())
    samples_path = package / "samples.jsonl"
    samples_path.write_text(samples_path.read_text() + " ", encoding="utf-8")
    pose = tmp_path / "pose.jsonl"
    pose.write_text("{}\n", encoding="utf-8")
    with pytest.raises(LedgerError, match="checksum mismatch"):
        build_ledger([package], [pose], tmp_path / "ledger")


def test_build_ledger_rejects_missing_pose(tmp_path: Path) -> None:
    package = _package(tmp_path, "game-a", _pairs())
    with pytest.raises(LedgerError, match="pose file is missing"):
        build_ledger([package], [tmp_path / "nope.jsonl"], tmp_path / "ledger")


def test_build_component_index_dedupes_shared_window_samples() -> None:
    # 同一样本出现在同组件的两个窗口序列 → 去重通过;跨组件才算冲突。
    pairs = _pairs()
    sequences = [
        {"sample_ids": ["s1", "sx"], "sequence_id": "seq-0"},
        {"sample_ids": ["s2", "sx"], "sequence_id": "seq-1"},
        {"sample_ids": ["s3"], "sequence_id": "seq-2"},
    ]
    samples = [{"sample_id": sid} for sid in ("s1", "s2", "s3", "sx")]
    _, component_samples, _ = build_component_index(pairs, sequences, samples)
    assert component_samples["comp-a"] == ["s1", "s2", "sx"]


def test_build_component_index_rejects_cross_component_sample() -> None:
    pairs = _pairs() + [
        {
            "hard_negative": False,
            "label": "same_identity",
            "left_component_id": "comp-b",
            "left_sequence_id": "seq-3",
            "pair_id": "p3",
            "right_component_id": "comp-b",
            "right_sequence_id": "seq-3",
        }
    ]
    sequences = [
        {"sample_ids": ["s1"], "sequence_id": "seq-0"},
        {"sample_ids": ["s2"], "sequence_id": "seq-1"},
        {"sample_ids": ["s2"], "sequence_id": "seq-3"},
    ]
    with pytest.raises(LedgerError, match="two components"):
        build_component_index(
            pairs, sequences, [{"sample_id": s} for s in ("s1", "s2", "s3")]
        )
