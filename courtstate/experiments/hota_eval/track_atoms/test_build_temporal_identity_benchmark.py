from __future__ import annotations

import json
import tempfile
from pathlib import Path

from build_temporal_identity_benchmark import build_benchmark, main
from detect_track_atom_boundaries import sha256_file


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


def make_source(
    root: Path,
    name: str,
    cases: list[dict],
    *,
    provisional: bool,
) -> tuple[Path, Path]:
    package = root / name
    frames = package / "frames"
    frames.mkdir(parents=True)
    sample_ids = sorted(
        {
            sample_id
            for case in cases
            for side in ("left_sample_ids", "right_sample_ids")
            for sample_id in case.get(side, [])
        }
    )
    samples = []
    for index, sample_id in enumerate(sample_ids, 1):
        frame = frames / f"f{index:06d}.jpg"
        frame.write_bytes(f"frame-{name}-{index}".encode())
        samples.append(
            {
                "bbox": [1, 2, 11, 22],
                "detection_score": 0.9,
                "frame_idx": index,
                "frame_path": f"frames/{frame.name}",
                "frame_sha256": sha256_file(frame),
                "frame_size": [32, 24],
                "sample_id": sample_id,
                "tracklet_key": f"track-{name}",
            }
        )
    samples_path = package / "samples.jsonl"
    cases_path = package / "private_cases.jsonl"
    write_jsonl(samples_path, samples)
    write_jsonl(cases_path, cases)
    manifest = {
        "advisory_only": True,
        "production_change_allowed": False,
        "provisional_single_review": provisional,
        "training_allowed": False,
        "outputs": {
            "private_cases.jsonl": sha256_file(cases_path),
            "samples.jsonl": sha256_file(samples_path),
        },
    }
    write_json(package / "manifest.json", manifest)
    evaluation_cases = []
    for index, case in enumerate(cases, 1):
        distance_key = (
            "temporal_pool_distance" if provisional else "identity_change_distance"
        )
        evaluation_cases.append(
            {
                "case_id": case["case_id"],
                "label": case["label"],
                distance_key: 0.1 * index,
            }
        )
    evaluation = {
        "advisory_only": True,
        "production_change_allowed": False,
        "training_allowed": False,
        "cases": evaluation_cases,
        "inputs": {
            "private_cases": {"sha256": sha256_file(cases_path)},
            "samples": {"sha256": sha256_file(samples_path)},
        },
    }
    evaluation_path = root / f"{name}-evaluation.json"
    write_json(evaluation_path, evaluation)
    return package, evaluation_path


def case(
    case_id: str,
    label: str,
    prefix: str,
    *,
    eligible_key: str,
    count: int = 4,
) -> dict:
    return {
        "case_id": case_id,
        eligible_key: label != "uncertain",
        "label": label,
        "left_sample_ids": [f"{prefix}-l-{index}" for index in range(count)],
        "right_sample_ids": [f"{prefix}-r-{index}" for index in range(count)],
    }


def write_config(path: Path, sources: list[dict]) -> None:
    write_json(path, {"schema_version": 1, "sources": sources})


def test_builds_label_isolated_cross_game_seed(root: Path) -> None:
    window_cases = [
        case("w-same", "same_identity", "ws", eligible_key="gold_eligible"),
        case("w-diff", "different_identity", "wd", eligible_key="gold_eligible"),
    ]
    window_package, window_evaluation = make_source(
        root, "window", window_cases, provisional=False
    )
    evaluation = json.loads(window_evaluation.read_text())
    evaluation["cases"][0]["identity_change_distance"] = 0.3
    evaluation["cases"][1]["identity_change_distance"] = 0.1
    write_json(window_evaluation, evaluation)
    component_cases = [
        case(
            "c-same",
            "same_identity",
            "cs",
            eligible_key="provisional_metric_eligible",
        )
    ]
    component_package, component_evaluation = make_source(
        root, "component", component_cases, provisional=True
    )
    config = root / "config.json"
    write_config(
        config,
        [
            {
                "evaluation": str(window_evaluation),
                "game_id": "cba-test1",
                "package": str(window_package),
                "split": "development_audit",
            },
            {
                "evaluation": str(component_evaluation),
                "game_id": "cba-test3",
                "package": str(component_package),
                "split": "development_audit",
            },
        ],
    )
    manifest = build_benchmark(config, root / "output")
    assert manifest["summary"]["pairs"] == 3
    assert manifest["summary"]["hard_negative_pairs"] == 1
    assert manifest["summary"]["hard_negative_candidates_before_length_gate"] == 1
    assert manifest["summary"]["labels"] == {
        "different_identity": 1,
        "same_identity": 2,
    }
    assert manifest["training_allowed"] is False
    public_text = (root / "output" / "samples.jsonl").read_text() + (
        root / "output" / "sequences.jsonl"
    ).read_text()
    assert "same_identity" not in public_text
    assert "different_identity" not in public_text
    assert "case_id" not in public_text
    pairs = read_jsonl(root / "output" / "private_pairs.jsonl")
    assert sum(row["hard_negative"] for row in pairs) == 1
    assert {row["review_tier"] for row in pairs} == {
        "owner_adjudicated_development",
        "provisional_single_review",
    }


def test_excludes_uncertain_and_short_sequences(root: Path) -> None:
    cases = [
        case("uncertain", "uncertain", "u", eligible_key="gold_eligible"),
        case(
            "short",
            "different_identity",
            "s",
            eligible_key="gold_eligible",
            count=3,
        ),
        case("same", "same_identity", "ok", eligible_key="gold_eligible"),
    ]
    package, evaluation = make_source(root, "source", cases, provisional=False)
    config = root / "config.json"
    write_config(
        config,
        [
            {
                "evaluation": str(evaluation),
                "game_id": "game",
                "package": str(package),
                "split": "development_audit",
            }
        ],
    )
    manifest = build_benchmark(config, root / "output")
    assert manifest["summary"]["pairs"] == 1
    assert manifest["summary"]["hard_negative_candidates_before_length_gate"] == 1
    assert manifest["summary"]["hard_negative_pairs"] == 0
    assert manifest["summary"]["exclusion_reasons"] == {
        "not_metric_eligible": 1,
        "sequence_shorter_than_4": 1,
    }
    exclusions = read_jsonl(root / "output" / "private_exclusions.jsonl")
    short = next(row for row in exclusions if row["source_case_id"] == "short")
    assert short["hard_negative"] is True
    assert short["left_frame_count"] == 3
    assert short["right_frame_count"] == 3


def test_rejects_duplicate_game_and_checksum_tamper(root: Path) -> None:
    cases = [case("same", "same_identity", "x", eligible_key="gold_eligible")]
    package, evaluation = make_source(root, "source", cases, provisional=False)
    source = {
        "evaluation": str(evaluation),
        "game_id": "game",
        "package": str(package),
        "split": "development_audit",
    }
    config = root / "duplicate.json"
    write_config(config, [source, source])
    try:
        build_benchmark(config, root / "duplicate-output")
    except ValueError as exc:
        assert "only once" in str(exc)
    else:
        raise AssertionError("duplicate game must fail")
    duplicate_source = {**source, "game_id": "other-game"}
    write_config(root / "duplicate-source.json", [source, duplicate_source])
    try:
        build_benchmark(root / "duplicate-source.json", root / "source-output")
    except ValueError as exc:
        assert "same source ledgers" in str(exc)
    else:
        raise AssertionError("duplicate source must fail")
    train_source = {**source, "split": "train"}
    write_config(root / "unsafe-train.json", [train_source])
    try:
        build_benchmark(root / "unsafe-train.json", root / "train-output")
    except ValueError as exc:
        assert "development_audit" in str(exc)
    else:
        raise AssertionError("non-Gold source must not enter training")
    with (package / "samples.jsonl").open("a", encoding="utf-8") as handle:
        handle.write("{}\n")
    write_config(root / "tampered.json", [source])
    try:
        build_benchmark(root / "tampered.json", root / "tampered-output")
    except ValueError as exc:
        assert "checksum mismatch" in str(exc)
    else:
        raise AssertionError("tampered samples must fail")


def test_cli_entrypoint(root: Path) -> None:
    cases = [case("same", "same_identity", "x", eligible_key="gold_eligible")]
    package, evaluation = make_source(root, "source", cases, provisional=False)
    config = root / "config.json"
    output = root / "output"
    write_config(
        config,
        [
            {
                "evaluation": str(evaluation),
                "game_id": "game",
                "package": str(package),
                "split": "development_audit",
            }
        ],
    )
    assert main(["--config", str(config), "--output", str(output)]) == 0
    assert (output / "manifest.json").is_file()


def main_test() -> None:
    tests = (
        test_builds_label_isolated_cross_game_seed,
        test_excludes_uncertain_and_short_sequences,
        test_rejects_duplicate_game_and_checksum_tamper,
        test_cli_entrypoint,
    )
    for test in tests:
        with tempfile.TemporaryDirectory() as tmp:
            test(Path(tmp))
    print("OK: 4 temporal identity benchmark tests passed")


if __name__ == "__main__":
    main_test()
