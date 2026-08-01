from __future__ import annotations

import json
import shutil
import tempfile
from pathlib import Path

from audit_temporal_identity_training_readiness import (
    AuditError,
    audit_packages,
    main,
    sha256_file,
)


def write_json(path: Path, payload: object) -> None:
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.write_text(
        "".join(json.dumps(row, sort_keys=True) + "\n" for row in rows),
        encoding="utf-8",
    )


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line]


def _binding(path: Path) -> dict:
    return {"path": str(path), "sha256": sha256_file(path)}


def make_source(
    root: Path,
    game_id: str,
    split: str,
    *,
    competition: str | None = "CBA",
    training_allowed: bool = False,
    gold: bool = False,
    provisional: bool = False,
) -> dict:
    source = root / f"source-{game_id}-{split}"
    source.mkdir(parents=True)
    samples_path = source / "samples.jsonl"
    cases_path = source / "private_cases.jsonl"
    evaluation_path = source / "evaluation.json"
    write_jsonl(samples_path, [{"sample_id": f"{game_id}-s0"}])
    write_jsonl(cases_path, [])
    manifest = {
        "advisory_only": True,
        "gold_eligible": gold,
        "outputs": {
            "private_cases.jsonl": sha256_file(cases_path),
            "samples.jsonl": sha256_file(samples_path),
        },
        "production_change_allowed": False,
        "provisional_single_review": provisional,
        "schema_version": 1,
        "training_allowed": training_allowed,
    }
    if competition is not None:
        manifest["competition"] = competition
    write_json(source / "manifest.json", manifest)
    evaluation = {
        "advisory_only": True,
        "cases": [],
        "gold_eligible": gold,
        "production_change_allowed": False,
        "provisional_single_review": provisional,
        "training_allowed": training_allowed,
    }
    if competition is not None:
        evaluation["competition"] = competition
    write_json(evaluation_path, evaluation)
    return {
        "evaluation": _binding(evaluation_path),
        "game_id": game_id,
        "manifest": _binding(source / "manifest.json"),
        "private_cases": _binding(cases_path),
        "samples": _binding(samples_path),
        "split": split,
    }


def game_rows(
    game: str,
    split: str,
    *,
    frames: int = 8,
    tier: str = "independent_dual_review",
    hard_negative: bool = True,
    training: bool = True,
    frame_start: int = 0,
    id_offset: int = 0,
) -> tuple[list[dict], list[dict], list[dict]]:
    left_ids = [
        f"{game}::{game}-left-f{index + id_offset:06d}" for index in range(frames)
    ]
    right_ids = [
        f"{game}::{game}-right-f{index + id_offset:06d}" for index in range(frames)
    ]
    samples = [
        {
            "dataset_sample_id": sample_id,
            "frame_idx": frame_start + index,
            "game_id": game,
            "source_sample_id": sample_id.split("::", 1)[1],
        }
        for ids in (left_ids, right_ids)
        for index, sample_id in enumerate(ids)
    ]
    sequences = [
        {
            "frame_count": frames,
            "game_id": game,
            "sample_ids": ids,
            "sequence_id": f"seq-{game}-{side}",
            "split": split,
        }
        for ids, side in ((left_ids, "left"), (right_ids, "right"))
    ]
    pairs = [
        {
            "game_id": game,
            "hard_negative": False,
            "hard_negative_reason": None,
            "label": "same_identity",
            "left_sequence_id": f"seq-{game}-left",
            "pair_id": f"pair-{game}-same",
            "review_tier": tier,
            "right_sequence_id": f"seq-{game}-right",
            "source_case_id": f"case-{game}-same",
            "split": split,
            "training_allowed": training,
        }
    ]
    if hard_negative:
        pairs.append(
            {
                "game_id": game,
                "hard_negative": True,
                "hard_negative_reason": "generic_kpr_overlap_different",
                "label": "different_identity",
                "left_sequence_id": f"seq-{game}-left",
                "pair_id": f"pair-{game}-hn",
                "review_tier": tier,
                "right_sequence_id": f"seq-{game}-right",
                "source_case_id": f"case-{game}-hn",
                "split": split,
                "training_allowed": training,
            }
        )
    return samples, sequences, pairs


def make_package(
    root: Path,
    name: str,
    sources: list[dict],
    *,
    samples: list[dict],
    sequences: list[dict],
    pairs: list[dict],
    competition: str | None = "CBA",
    config_competition: str | None = "CBA",
    training_allowed: bool = False,
) -> Path:
    package = root / name
    package.mkdir(parents=True)
    write_jsonl(package / "samples.jsonl", samples)
    write_jsonl(package / "sequences.jsonl", sequences)
    write_jsonl(package / "private_pairs.jsonl", pairs)
    write_jsonl(package / "private_exclusions.jsonl", [])
    config_path = root / f"{name}-config.json"
    config = {
        "schema_version": 1,
        "sources": [
            {"game_id": s["game_id"], "package": str(package), "split": s["split"]}
            for s in sources
        ],
    }
    if config_competition is not None:
        config["competition"] = config_competition
    write_json(config_path, config)
    manifest = {
        "advisory_only": True,
        "gold_eligible": False,
        "inputs": {"config": _binding(config_path), "sources": sources},
        "outputs": {
            "private_exclusions.jsonl": sha256_file(
                package / "private_exclusions.jsonl"
            ),
            "private_pairs.jsonl": sha256_file(package / "private_pairs.jsonl"),
            "samples.jsonl": sha256_file(package / "samples.jsonl"),
            "sequences.jsonl": sha256_file(package / "sequences.jsonl"),
        },
        "production_change_allowed": False,
        "schema_version": 1,
        "training_allowed": training_allowed,
    }
    if competition is not None:
        manifest["competition"] = competition
    write_json(package / "manifest.json", manifest)
    return package


GAMES = (("game-a", "train"), ("game-b", "tune"), ("game-c", "test"))


def ready_package(
    root: Path,
    *,
    name: str = "package",
    training_allowed: bool = True,
    frames: int = 8,
) -> Path:
    sources = [
        make_source(
            root, game, split, training_allowed=training_allowed, gold=True
        )
        for game, split in GAMES
    ]
    samples: list[dict] = []
    sequences: list[dict] = []
    pairs: list[dict] = []
    for game, split in GAMES:
        s, q, p = game_rows(
            game, split, frames=frames, training=training_allowed
        )
        samples += s
        sequences += q
        pairs += p
    return make_package(
        root,
        name,
        sources,
        samples=samples,
        sequences=sequences,
        pairs=pairs,
        training_allowed=training_allowed,
    )


def run_main(package: Path, output: Path, *extra: str) -> int:
    return main(["--package", str(package), "--output", str(output), *extra])


def gate(report: dict, name: str) -> dict:
    return report["gates"][name]


def test_ready_package_passes_all_gates(tmp_path: Path) -> None:
    package = ready_package(tmp_path)
    output = tmp_path / "out"
    assert run_main(package, output) == 0
    report = json.loads((output / "readiness_report.json").read_text())
    assert report["ready"] is True
    assert all(item["passed"] for item in report["gates"].values())
    # 报告自身绝不打开任何权限
    assert report["training_allowed"] is False
    assert report["gold_eligible"] is False
    assert report["production_change_allowed"] is False
    assert report["advisory_only"] is True
    manifest = json.loads((output / "manifest.json").read_text())
    assert manifest["training_allowed"] is False
    assert manifest["outputs"]["readiness_report.json"] == sha256_file(
        output / "readiness_report.json"
    )


def test_non_cba_package_fails_gate(tmp_path: Path) -> None:
    package = ready_package(tmp_path)
    manifest_path = package / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    manifest["competition"] = "FIBA"
    write_json(manifest_path, manifest)
    output = tmp_path / "out"
    assert run_main(package, output) == 1
    report = json.loads((output / "readiness_report.json").read_text())
    assert report["ready"] is False
    assert gate(report, "cba_scope_and_checksum_closure")["passed"] is False


def test_missing_competition_fails_gate(tmp_path: Path) -> None:
    sources = [
        make_source(tmp_path, game, split, training_allowed=True, gold=True)
        for game, split in GAMES
    ]
    samples: list[dict] = []
    sequences: list[dict] = []
    pairs: list[dict] = []
    for game, split in GAMES:
        s, q, p = game_rows(game, split)
        samples += s
        sequences += q
        pairs += p
    package = make_package(
        tmp_path,
        "package",
        sources,
        samples=samples,
        sequences=sequences,
        pairs=pairs,
        config_competition=None,
        training_allowed=True,
    )
    report = audit_packages([package])
    assert report["ready"] is False
    reasons = gate(report, "cba_scope_and_checksum_closure")["reasons"]
    assert any("config lacks explicit competition=CBA" in r for r in reasons)


def test_package_output_checksum_tamper_fails_closed(tmp_path: Path) -> None:
    package = ready_package(tmp_path)
    with (package / "samples.jsonl").open("a", encoding="utf-8") as handle:
        handle.write("{}\n")
    output = tmp_path / "out"
    assert run_main(package, output) == 2
    assert not output.exists()
    try:
        audit_packages([package])
    except AuditError as exc:
        assert "checksum mismatch" in str(exc)
    else:
        raise AssertionError("tampered package output must fail closed")


def test_manifest_binding_tamper_fails_closed(tmp_path: Path) -> None:
    package = ready_package(tmp_path)
    manifest_path = package / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    manifest["outputs"]["sequences.jsonl"] = "0" * 64
    write_json(manifest_path, manifest)
    try:
        audit_packages([package])
    except AuditError as exc:
        assert "checksum mismatch" in str(exc)
    else:
        raise AssertionError("tampered manifest binding must fail closed")


def test_source_checksum_tamper_fails_closed(tmp_path: Path) -> None:
    package = ready_package(tmp_path)
    manifest = json.loads((package / "manifest.json").read_text())
    source_samples = Path(manifest["inputs"]["sources"][0]["samples"]["path"])
    with source_samples.open("a", encoding="utf-8") as handle:
        handle.write("{}\n")
    assert run_main(package, tmp_path / "out") == 2
    source_dir = source_samples.parent
    (source_dir / "manifest.json").write_text("not-json", encoding="utf-8")
    try:
        audit_packages([package])
    except AuditError as exc:
        assert "checksum mismatch" in str(exc) or "unreadable" in str(exc)
    else:
        raise AssertionError("tampered source manifest must fail closed")


def test_two_games_fail_gate(tmp_path: Path) -> None:
    games = (("game-a", "train"), ("game-b", "tune"))
    sources = [
        make_source(tmp_path, game, split, training_allowed=True, gold=True)
        for game, split in games
    ]
    samples: list[dict] = []
    sequences: list[dict] = []
    pairs: list[dict] = []
    for game, split in games:
        s, q, p = game_rows(game, split)
        samples += s
        sequences += q
        pairs += p
    package = make_package(
        tmp_path,
        "package",
        sources,
        samples=samples,
        sequences=sequences,
        pairs=pairs,
        training_allowed=True,
    )
    report = audit_packages([package])
    assert report["ready"] is False
    reasons = gate(report, "game_separated_splits")["reasons"]
    assert any("only 2 game-separated games" in r for r in reasons)
    assert any("split test has no game assigned" in r for r in reasons)


def test_development_audit_only_package_is_not_ready(tmp_path: Path) -> None:
    games = (("cba-test1", "owner_adjudicated_development"), ("cba-test3", "provisional_single_review"))
    sources = []
    samples: list[dict] = []
    sequences: list[dict] = []
    pairs: list[dict] = []
    for game, tier in games:
        sources.append(
            make_source(
                tmp_path,
                game,
                "development_audit",
                training_allowed=False,
                gold=False,
                provisional=(tier == "provisional_single_review"),
            )
        )
        s, q, p = game_rows(
            game,
            "development_audit",
            frames=4,
            tier=tier,
            hard_negative=False,
            training=False,
        )
        samples += s
        sequences += q
        pairs += p
    package = make_package(
        tmp_path,
        "package",
        sources,
        samples=samples,
        sequences=sequences,
        pairs=pairs,
        training_allowed=False,
    )
    report = audit_packages([package])
    assert report["ready"] is False
    assert gate(report, "cba_scope_and_checksum_closure")["passed"] is True
    assert gate(report, "cross_split_leakage")["passed"] is True
    assert gate(report, "game_separated_splits")["passed"] is False
    assert gate(report, "gold_review_tier")["passed"] is False
    assert gate(report, "tune_test_class_composition")["passed"] is False
    assert gate(report, "sequence_frame_readiness")["passed"] is False
    assert gate(report, "training_allowed_closure")["passed"] is False
    assert report["summary"]["frame_readiness"]["audit_only_4_7"] == 4


def test_source_training_flag_false_keeps_not_ready(tmp_path: Path) -> None:
    package = ready_package(tmp_path, training_allowed=False)
    report = audit_packages([package])
    assert report["ready"] is False
    assert gate(report, "training_allowed_closure")["passed"] is False
    for name, item in report["gates"].items():
        if name == "training_allowed_closure":
            continue
        assert item["passed"] is True, name
    # 汇总器不得反向打开权限:报告仍固定 training_allowed=false
    assert report["training_allowed"] is False


def test_game_spanning_splits_fails_leakage(tmp_path: Path) -> None:
    sources = [
        make_source(tmp_path, game, split, training_allowed=True, gold=True)
        for game, split in GAMES
    ]
    sources.append(
        make_source(tmp_path, "game-a", "tune", training_allowed=True, gold=True)
    )
    samples: list[dict] = []
    sequences: list[dict] = []
    pairs: list[dict] = []
    for game, split in GAMES:
        s, q, p = game_rows(game, split)
        samples += s
        sequences += q
        pairs += p
    package = make_package(
        tmp_path,
        "package",
        sources,
        samples=samples,
        sequences=sequences,
        pairs=pairs,
        training_allowed=True,
    )
    report = audit_packages([package])
    assert report["ready"] is False
    reasons = gate(report, "cross_split_leakage")["reasons"]
    assert any("game-a spans multiple splits" in r for r in reasons)
    assert gate(report, "game_separated_splits")["passed"] is False


def _rows_for_games(games) -> tuple[list[dict], list[dict], list[dict]]:
    samples: list[dict] = []
    sequences: list[dict] = []
    pairs: list[dict] = []
    for game, split in games:
        s, q, p = game_rows(game, split)
        samples += s
        sequences += q
        pairs += p
    return samples, sequences, pairs


def _sources_for_games(root: Path, games) -> list[dict]:
    return [
        make_source(root, game, split, training_allowed=True, gold=True)
        for game, split in games
    ]


def test_sample_cross_split_leakage(tmp_path: Path) -> None:
    sources = _sources_for_games(tmp_path, GAMES)
    samples, sequences, pairs = _rows_for_games(GAMES)
    # tune 的 sequence 引用了 train 的 sample
    tune_left = next(s for s in sequences if s["sequence_id"] == "seq-game-b-left")
    tune_left["sample_ids"].append("game-a::game-a-left-f000000")
    package = make_package(
        tmp_path,
        "package",
        sources,
        samples=samples,
        sequences=sequences,
        pairs=pairs,
        training_allowed=True,
    )
    report = audit_packages([package])
    reasons = gate(report, "cross_split_leakage")["reasons"]
    assert any(
        "sample game-a::game-a-left-f000000 leaks across splits" in r for r in reasons
    )


def test_adjacent_frames_cross_split_leakage(tmp_path: Path) -> None:
    games = (("game-a", "train"), ("game-a", "tune"), ("game-c", "test"))
    sources = _sources_for_games(tmp_path, games)
    samples: list[dict] = []
    sequences: list[dict] = []
    pairs: list[dict] = []
    # 同一 game-a 同一 tracklet:train 用帧 0-7,tune 用相邻的 8-15
    for index, (game, split) in enumerate(games):
        s, q, p = game_rows(game, split, frame_start=8 * index, id_offset=8 * index)
        for row in q:
            row["sequence_id"] = f"seq-{game}-{split}-{row['sequence_id'].rsplit('-', 1)[-1]}"
        for row in p:
            row["left_sequence_id"] = f"seq-{game}-{split}-left"
            row["right_sequence_id"] = f"seq-{game}-{split}-right"
            row["pair_id"] = f"pair-{game}-{split}-{row['pair_id'].rsplit('-', 1)[-1]}"
            row["source_case_id"] = f"case-{game}-{split}-{row['source_case_id'].rsplit('-', 1)[-1]}"
        samples += s
        sequences += q
        pairs += p
    package = make_package(
        tmp_path,
        "package",
        sources,
        samples=samples,
        sequences=sequences,
        pairs=pairs,
        training_allowed=True,
    )
    report = audit_packages([package])
    reasons = gate(report, "cross_split_leakage")["reasons"]
    assert any("adjacent or overlap across splits" in r for r in reasons)


def test_provenance_case_cross_split_leakage(tmp_path: Path) -> None:
    sources = _sources_for_games(tmp_path, GAMES)
    samples, sequences, pairs = _rows_for_games(GAMES)
    tune_pair = next(p for p in pairs if p["pair_id"] == "pair-game-b-hn")
    tune_pair["source_case_id"] = "case-game-a-hn"
    package = make_package(
        tmp_path,
        "package",
        sources,
        samples=samples,
        sequences=sequences,
        pairs=pairs,
        training_allowed=True,
    )
    report = audit_packages([package])
    reasons = gate(report, "cross_split_leakage")["reasons"]
    assert any("provenance case case-game-a-hn leaks across splits" in r for r in reasons)


def test_pair_crossing_sequence_split_leakage(tmp_path: Path) -> None:
    sources = _sources_for_games(tmp_path, GAMES)
    samples, sequences, pairs = _rows_for_games(GAMES)
    tune_pair = next(p for p in pairs if p["pair_id"] == "pair-game-b-same")
    tune_pair["left_sequence_id"] = "seq-game-a-left"
    package = make_package(
        tmp_path,
        "package",
        sources,
        samples=samples,
        sequences=sequences,
        pairs=pairs,
        training_allowed=True,
    )
    report = audit_packages([package])
    reasons = gate(report, "cross_split_leakage")["reasons"]
    assert any("crosses sequence seq-game-a-left split train" in r for r in reasons)
    # same_identity pair 把 train 与 tune 连成同一身份组件
    assert any("identity component" in r for r in reasons)


def test_tune_test_missing_same_or_hard_negative(tmp_path: Path) -> None:
    sources = _sources_for_games(tmp_path, GAMES)
    samples, sequences, pairs = _rows_for_games(GAMES)
    # tune 缺同队 hard-negative
    kept = [p for p in pairs if p["pair_id"] != "pair-game-b-hn"]
    package = make_package(
        tmp_path,
        "package",
        sources,
        samples=samples,
        sequences=sequences,
        pairs=kept,
        training_allowed=True,
    )
    report = audit_packages([package])
    reasons = gate(report, "tune_test_class_composition")["reasons"]
    assert any("split tune has no same-team hard-negative pair" in r for r in reasons)

    # test 缺 same
    sources2 = _sources_for_games(tmp_path / "b", GAMES)
    (tmp_path / "b").mkdir(exist_ok=True)
    samples, sequences, pairs = _rows_for_games(GAMES)
    kept = [
        p
        for p in pairs
        if not (p["split"] == "test" and p["label"] == "same_identity")
    ]
    package2 = make_package(
        tmp_path / "b",
        "package",
        sources2,
        samples=samples,
        sequences=sequences,
        pairs=kept,
        training_allowed=True,
    )
    report2 = audit_packages([package2])
    reasons2 = gate(report2, "tune_test_class_composition")["reasons"]
    assert any("split test has no same_identity pair" in r for r in reasons2)


def test_audit_only_frame_lengths_fail_readiness(tmp_path: Path) -> None:
    package = ready_package(tmp_path, frames=5)
    report = audit_packages([package])
    item = gate(report, "sequence_frame_readiness")
    assert item["passed"] is False
    assert item["detail"]["audit_only_4_7"] == 6
    assert any("audit-only" in r for r in item["reasons"])
    # 其余 Gate 仍通过:4-7 帧只阻塞"目标模型数据就绪",不阻塞审计
    assert gate(report, "game_separated_splits")["passed"] is True

    package_long = ready_package(tmp_path / "b", frames=17)
    (tmp_path / "b").mkdir(exist_ok=True)
    report_long = audit_packages([package_long])
    item_long = gate(report_long, "sequence_frame_readiness")
    assert item_long["passed"] is False
    assert item_long["detail"]["too_long"] == 6


def test_cli_refuses_existing_output(tmp_path: Path) -> None:
    package = ready_package(tmp_path)
    output = tmp_path / "out"
    output.mkdir()
    marker = output / "keep.txt"
    marker.write_text("do not overwrite", encoding="utf-8")
    assert run_main(package, output) == 2
    assert marker.read_text(encoding="utf-8") == "do not overwrite"
    assert not (output / "readiness_report.json").exists()


def test_cli_exit_codes(tmp_path: Path) -> None:
    package = ready_package(tmp_path)
    assert run_main(package, tmp_path / "ready") == 0
    dev = tmp_path / "dev"
    dev.mkdir()
    sources = [
        make_source(dev, "game-a", "development_audit"),
        make_source(dev, "game-b", "development_audit"),
    ]
    samples, sequences, pairs = _rows_for_games(
        (("game-a", "development_audit"), ("game-b", "development_audit"))
    )
    dev_package = make_package(
        dev, "package", sources, samples=samples, sequences=sequences, pairs=pairs
    )
    assert run_main(dev_package, tmp_path / "not-ready") == 1
    assert run_main(tmp_path / "missing-package", tmp_path / "bad") == 2
    assert not (tmp_path / "bad").exists()


def test_double_run_byte_identical(tmp_path: Path) -> None:
    package = ready_package(tmp_path)
    first = tmp_path / "out-v1"
    second = tmp_path / "out-v2"
    assert run_main(package, first) == 0
    assert run_main(package, second) == 0
    for name in ("readiness_report.json", "manifest.json"):
        assert (first / name).read_bytes() == (second / name).read_bytes()


def test_artifact_root_maps_frozen_paths(tmp_path: Path) -> None:
    package = ready_package(tmp_path)
    frozen_prefix = "/frozen-artifacts"
    artifact_root = tmp_path / "copy-root"
    manifest_path = package / "manifest.json"
    manifest = json.loads(manifest_path.read_text())

    def remap(binding: dict) -> dict:
        original = Path(binding["path"])
        recorded = frozen_prefix + str(original)
        target = artifact_root / recorded.lstrip("/")
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(original, target)
        return {"path": recorded, "sha256": binding["sha256"]}

    manifest["inputs"]["config"] = remap(manifest["inputs"]["config"])
    for source in manifest["inputs"]["sources"]:
        for key in ("evaluation", "manifest", "private_cases", "samples"):
            source[key] = remap(source[key])
    write_json(manifest_path, manifest)
    output = tmp_path / "out"
    code = main(
        [
            "--package",
            str(package),
            "--artifact-root",
            str(artifact_root),
            "--output",
            str(output),
        ]
    )
    assert code == 0
    # 副本被篡改同样失败关闭
    copied = artifact_root / manifest["inputs"]["sources"][0]["samples"]["path"].lstrip("/")
    with copied.open("a", encoding="utf-8") as handle:
        handle.write("{}\n")
    code = main(
        [
            "--package",
            str(package),
            "--artifact-root",
            str(artifact_root),
            "--output",
            str(tmp_path / "out-2"),
        ]
    )
    assert code == 2
    assert not (tmp_path / "out-2").exists()


def main_test() -> None:
    tests = (
        test_ready_package_passes_all_gates,
        test_non_cba_package_fails_gate,
        test_missing_competition_fails_gate,
        test_package_output_checksum_tamper_fails_closed,
        test_manifest_binding_tamper_fails_closed,
        test_source_checksum_tamper_fails_closed,
        test_two_games_fail_gate,
        test_development_audit_only_package_is_not_ready,
        test_source_training_flag_false_keeps_not_ready,
        test_game_spanning_splits_fails_leakage,
        test_sample_cross_split_leakage,
        test_adjacent_frames_cross_split_leakage,
        test_provenance_case_cross_split_leakage,
        test_pair_crossing_sequence_split_leakage,
        test_tune_test_missing_same_or_hard_negative,
        test_audit_only_frame_lengths_fail_readiness,
        test_cli_refuses_existing_output,
        test_cli_exit_codes,
        test_double_run_byte_identical,
        test_artifact_root_maps_frozen_paths,
    )
    for test in tests:
        with tempfile.TemporaryDirectory() as tmp:
            test(Path(tmp))
    print(f"OK: {len(tests)} training readiness audit tests passed")


if __name__ == "__main__":
    main_test()
