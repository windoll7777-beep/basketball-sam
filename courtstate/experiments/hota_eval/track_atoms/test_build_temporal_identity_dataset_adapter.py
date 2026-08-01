from __future__ import annotations

import json
import shutil
import tempfile
from pathlib import Path

from audit_temporal_identity_training_readiness import (
    audit_packages,
    sha256_file,
    write_report,
)
from build_temporal_identity_dataset_adapter import build_dataset, main
from test_audit_temporal_identity_training_readiness import (
    game_rows,
    make_package,
    make_source,
    ready_package,
    write_json,
    write_jsonl,
)


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line]


def with_observation_fields(samples: list[dict]) -> list[dict]:
    """adapter 的 observation 视图需要 bbox/score/frame checksum 字段。"""

    return [
        {
            **sample,
            "bbox": [1, 2, 11, 22],
            "detection_score": 0.9,
            "frame_sha256": f"sha-{sample['dataset_sample_id']}",
        }
        for sample in samples
    ]


def dev_package(root: Path, *, frames: int = 5, name: str = "package") -> Path:
    games = (("game-a", "development_audit"), ("game-b", "development_audit"))
    sources = [make_source(root, game, split) for game, split in games]
    samples: list[dict] = []
    sequences: list[dict] = []
    pairs: list[dict] = []
    for game, split in games:
        s, q, p = game_rows(
            game,
            split,
            frames=frames,
            tier="owner_adjudicated_development",
            training=False,
        )
        samples += with_observation_fields(s)
        sequences += q
        pairs += p
    return make_package(
        root, name, sources, samples=samples, sequences=sequences, pairs=pairs
    )


def write_audit(root: Path, package: Path, name: str = "audit") -> Path:
    report = audit_packages([package])
    audit_dir = root / name
    write_report(report, audit_dir)
    return audit_dir / "readiness_report.json"


def run_main(*args: str) -> int:
    return main(list(args))


def cli(package: Path, report: Path, mode: str, output: Path) -> int:
    return run_main(
        "--package",
        str(package),
        "--readiness-report",
        str(report),
        "--mode",
        mode,
        "--output",
        str(output),
    )


def test_audit_mode_loads_not_ready_package(tmp_path: Path) -> None:
    package = dev_package(tmp_path)
    report = write_audit(tmp_path, package)
    output = tmp_path / "out"
    assert cli(package, report, "audit", output) == 0
    manifest = json.loads((output / "manifest.json").read_text())
    assert manifest["mode"] == "audit"
    assert manifest["training_allowed"] is False
    assert manifest["gold_eligible"] is False
    assert manifest["pseudo_labels"] is False
    assert manifest["readiness"]["ready"] is False
    assert manifest["summary"]["sequences"] == 4
    assert manifest["summary"]["below_target_window"] == 4
    assert manifest["summary"]["truncated_to_target_window"] == 0
    assert manifest["inputs"]["package"]["manifest_sha256"]
    labels = read_jsonl(output / "private_labels.jsonl")
    assert all(row["training_allowed"] is False for row in labels)
    assert {row["label"] for row in labels} == {
        "same_identity",
        "different_identity",
    }


def test_training_mode_rejects_not_ready(tmp_path: Path) -> None:
    package = dev_package(tmp_path)
    report = write_audit(tmp_path, package)
    output = tmp_path / "out"
    assert cli(package, report, "training", output) == 2
    assert not output.exists()
    try:
        build_dataset(package, report, "training", output)
    except Exception as exc:
        assert "not_ready" in str(exc)
    else:
        raise AssertionError("training mode loaded a not_ready package")


def test_training_mode_ready_package_is_the_only_allowed_path(
    tmp_path: Path,
) -> None:
    package = ready_package(tmp_path)
    # ready fixture 的 samples 缺 observation 字段,补齐后重写 package 并重绑 checksum
    samples = with_observation_fields(read_jsonl(package / "samples.jsonl"))
    write_jsonl(package / "samples.jsonl", samples)
    manifest_path = package / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    manifest["outputs"]["samples.jsonl"] = sha256_file(package / "samples.jsonl")
    write_json(manifest_path, manifest)
    report = write_audit(tmp_path, package)
    assert json.loads(report.read_text())["ready"] is True
    output = tmp_path / "out"
    assert cli(package, report, "training", output) == 0
    manifest = json.loads((output / "manifest.json").read_text())
    assert manifest["mode"] == "training"
    assert manifest["training_allowed"] is True
    assert manifest["summary"]["below_target_window"] == 0
    labels = read_jsonl(output / "private_labels.jsonl")
    assert all(row["training_allowed"] is True for row in labels)
    # 公开 feature ledger 不得出现 label/pair/component 字段
    forbidden = {
        "generic_kpr_distance",
        "gold_eligible",
        "hard_negative",
        "hard_negative_reason",
        "identity_component_id",
        "label",
        "left_sequence_id",
        "pair_id",
        "review_tier",
        "right_sequence_id",
        "source_case_id",
    }
    public_rows = read_jsonl(output / "dataset_sequences.jsonl")
    for row in public_rows:
        assert not (forbidden & set(row))
        for observation in row["observations"]:
            assert not (forbidden & set(observation))
    public_text = (output / "dataset_sequences.jsonl").read_text()
    assert "same_identity" not in public_text
    assert "pair-" not in public_text


def test_missing_readiness_report_fails_closed(tmp_path: Path) -> None:
    package = dev_package(tmp_path)
    assert cli(package, tmp_path / "no-report.json", "audit", tmp_path / "o1") == 2
    # report 存在但同目录缺 audit manifest
    report = write_audit(tmp_path, package)
    lonely = tmp_path / "lonely"
    lonely.mkdir()
    shutil.copyfile(report, lonely / "readiness_report.json")
    assert cli(package, lonely / "readiness_report.json", "audit", tmp_path / "o2") == 2
    assert not (tmp_path / "o2").exists()


def test_report_not_binding_this_package_fails_closed(tmp_path: Path) -> None:
    package_a = dev_package(tmp_path, name="package-a")
    other = tmp_path / "other"
    other.mkdir()
    package_b = dev_package(other, name="package-b")
    report_b = write_audit(other, package_b)
    output = tmp_path / "out"
    assert cli(package_a, report_b, "audit", output) == 2
    assert not output.exists()


def test_readiness_report_checksum_tamper_fails_closed(tmp_path: Path) -> None:
    package = dev_package(tmp_path)
    report = write_audit(tmp_path, package)
    with report.open("a", encoding="utf-8") as handle:
        handle.write(" ")
    output = tmp_path / "out"
    assert cli(package, report, "audit", output) == 2
    assert not output.exists()


def test_package_checksum_tamper_fails_closed(tmp_path: Path) -> None:
    package = dev_package(tmp_path)
    report = write_audit(tmp_path, package)
    with (package / "samples.jsonl").open("a", encoding="utf-8") as handle:
        handle.write("{}\n")
    output = tmp_path / "out"
    assert cli(package, report, "audit", output) == 2
    assert not output.exists()


def test_short_sequences_are_masked_not_padded(tmp_path: Path) -> None:
    package = dev_package(tmp_path, frames=5)
    report = write_audit(tmp_path, package)
    output = tmp_path / "out"
    assert cli(package, report, "audit", output) == 0
    rows = read_jsonl(output / "dataset_sequences.jsonl")
    assert len(rows) == 4
    for row in rows:
        assert row["frame_count"] == 5
        assert row["below_target_window"] is True
        assert len(row["observations"]) == 5
        assert row["attention_mask"] == [1] * 5 + [0] * 11
        frame_ids = [obs["frame_idx"] for obs in row["observations"]]
        assert len(set(frame_ids)) == 5  # 没有 padded 复制帧


def test_truncation_keeps_anchor_near_side(tmp_path: Path) -> None:
    package = dev_package(tmp_path, frames=18)
    report = write_audit(tmp_path, package)
    output = tmp_path / "out"
    assert cli(package, report, "audit", output) == 0
    manifest = json.loads((output / "manifest.json").read_text())
    assert manifest["summary"]["truncated_to_target_window"] == 4
    assert manifest["summary"]["below_target_window"] == 0
    rows = {row["sequence_id"]: row for row in read_jsonl(output / "dataset_sequences.jsonl")}
    left = rows["seq-game-a-left"]
    right = rows["seq-game-a-right"]
    # seed 合同:左侧保留最靠近边界的末 16 帧,右侧保留最靠近边界的前 16 帧
    assert [obs["frame_idx"] for obs in left["observations"]] == list(range(2, 18))
    assert [obs["frame_idx"] for obs in right["observations"]] == list(range(16))
    assert left["attention_mask"] == [1] * 16
    assert left["truncated_to_target_window"] is True


def test_double_run_byte_identical_and_no_overwrite(tmp_path: Path) -> None:
    package = dev_package(tmp_path)
    report = write_audit(tmp_path, package)
    first = tmp_path / "out-v1"
    second = tmp_path / "out-v2"
    assert cli(package, report, "audit", first) == 0
    assert cli(package, report, "audit", second) == 0
    for name in ("dataset_sequences.jsonl", "private_labels.jsonl", "manifest.json"):
        assert (first / name).read_bytes() == (second / name).read_bytes()
    # 已存在输出目录拒绝覆盖
    marker = first / "keep.txt"
    marker.write_text("do not overwrite", encoding="utf-8")
    assert cli(package, report, "audit", first) == 2
    assert marker.read_text(encoding="utf-8") == "do not overwrite"


def main_test() -> None:
    tests = (
        test_audit_mode_loads_not_ready_package,
        test_training_mode_rejects_not_ready,
        test_training_mode_ready_package_is_the_only_allowed_path,
        test_missing_readiness_report_fails_closed,
        test_report_not_binding_this_package_fails_closed,
        test_readiness_report_checksum_tamper_fails_closed,
        test_package_checksum_tamper_fails_closed,
        test_short_sequences_are_masked_not_padded,
        test_truncation_keeps_anchor_near_side,
        test_double_run_byte_identical_and_no_overwrite,
    )
    for test in tests:
        with tempfile.TemporaryDirectory() as tmp:
            test(Path(tmp))
    print(f"OK: {len(tests)} temporal identity dataset adapter tests passed")


if __name__ == "__main__":
    main_test()
