from __future__ import annotations

import json
from pathlib import Path

import torch
from PIL import Image

from audit_automatic_identity_benchmark_readiness import sha256_file
from build_gta_official_feature_cache import main as build_cache_main
from evaluate_cross_track_connector_baselines import main as baseline_main
from evaluate_gta_official_connector_candidate import main as evaluate_gta_main
from test_evaluate_cross_track_connector_baselines import (
    bind,
    make_fixture,
    write_json,
    write_jsonl,
)


def prepare_gta_fixture(root: Path) -> tuple[Path, Path]:
    base_config = make_fixture(root)
    private_path = root / "source" / "private_manifest.jsonl"
    private_rows = [json.loads(line) for line in private_path.read_text().splitlines()]
    by_game: dict[str, list[dict]] = {}
    required_frames = []
    for row in private_rows:
        evidence = []
        for side in ("left", "right"):
            sample_id = f"{row['review_id']}-{side}"
            frame_idx = len(by_game.setdefault(row["game"], [])) + 1
            package = root / f"sim-{row['game']}"
            frames = package / "frames"
            frames.mkdir(parents=True, exist_ok=True)
            frame_path = frames / f"f{frame_idx:06d}.jpg"
            color = (40 + frame_idx * 3, 80 + frame_idx * 2, 120 + frame_idx)
            Image.new("RGB", (16, 16), color).save(frame_path)
            frame_sha = sha256_file(frame_path)
            by_game[row["game"]].append(
                {
                    "bbox": [0, 0, 12, 14],
                    "frame_idx": frame_idx,
                    "frame_path": f"frames/{frame_path.name}",
                    "frame_sha256": frame_sha,
                    "sample_id": sample_id,
                }
            )
            required_frames.append(
                {"game": row["game"], "sample_id": sample_id, "sha256": frame_sha}
            )
            evidence.append(
                {
                    "sample_id": sample_id,
                    "side": side,
                    "source_frame_idx": frame_idx,
                    "source_frame_sha256": frame_sha,
                }
            )
        row["evidence"] = evidence
    write_jsonl(private_path, private_rows)

    game_bindings = []
    for game, samples in sorted(by_game.items()):
        package = root / f"sim-{game}"
        samples_path = package / "samples.jsonl"
        write_jsonl(samples_path, samples)
        manifest = {"outputs": {"samples.jsonl": sha256_file(samples_path)}}
        manifest_path = package / "manifest.json"
        write_json(manifest_path, manifest)
        game_bindings.append(
            {
                "game": game,
                "simultaneous_manifest": bind(manifest_path),
                "simultaneous_outputs": {"samples.jsonl": bind(samples_path)},
            }
        )
    input_binding = root / "source" / "input_binding.json"
    write_json(
        input_binding,
        {
            "bindings": {"games": game_bindings},
            "required_frames": required_frames,
            "schema_version": 1,
            "test10_opened": False,
        },
    )

    source_path = root / "source" / "manifest.json"
    source = json.loads(source_path.read_text())
    source["outputs"]["input_binding.json"] = sha256_file(input_binding)
    source["outputs"]["private_manifest.jsonl"] = sha256_file(private_path)
    write_json(source_path, source)
    gold_path = root / "gold" / "manifest.json"
    gold = json.loads(gold_path.read_text())
    gold["inputs"]["source_manifest"] = bind(source_path)
    write_json(gold_path, gold)
    court_path = root / "court" / "manifest.json"
    court = json.loads(court_path.read_text())
    court["inputs"]["owner_gold_manifest"] = bind(gold_path)
    write_json(court_path, court)
    base = json.loads(base_config.read_text())
    base["source_candidate_manifest"] = bind(source_path)
    base["owner_gold_manifest"] = bind(gold_path)
    base["court_pair_diagnostics_manifest"] = bind(court_path)
    write_json(base_config, base)

    official = root / "official"
    official.mkdir()
    osnet_source = official / "osnet.py"
    osnet_source.write_text(
        """
import torch
from torch import nn

class TinyOSNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.scale = nn.Parameter(torch.ones(()))
    def forward(self, x):
        pooled = x.mean(dim=(2, 3)) * self.scale
        return pooled.repeat(1, 171)[:, :512]

def osnet_x1_0(num_classes=1, pretrained=False, loss='softmax', use_gpu=False):
    return TinyOSNet()
""".lstrip(),
        encoding="utf-8",
    )
    generate_source = official / "generate_tracklets.py"
    generate_source.write_text("# frozen official preprocessing fixture\n")
    refine_source = official / "refine_tracklets.py"
    refine_source.write_text("# frozen official distance fixture\n")
    weight = official / "sports.pth"
    torch.save(
        {"epoch": 1, "rank1": 1.0, "state_dict": {"scale": torch.ones(())}},
        weight,
    )
    cache_config = root / "gta-cache-config.json"
    write_json(
        cache_config,
        {
            "base_connector_config": bind(base_config),
            "competition": "CBA",
            "expected_feature_dimension": 512,
            "official_generate_tracklets_source": bind(generate_source),
            "official_osnet_source": bind(osnet_source),
            "official_refine_tracklets_source": bind(refine_source),
            "official_repository": {
                "commit": "a" * 40,
                "url": "https://github.com/sjc042/gta-link.git",
            },
            "official_sportsmot_weight": bind(weight),
            "preprocessing": {
                "image_size_height_width": [16, 8],
                "l2_normalize_output": True,
                "pixel_mean": [0.485, 0.456, 0.406],
                "pixel_std": [0.229, 0.224, 0.225],
                "source": "official_generate_tracklets.py",
            },
            "runtime": {"batch_size": 4, "device": "cpu", "torch_num_threads": 1},
            "schema_version": 1,
            "test10_opened": False,
        },
    )
    return base_config, cache_config


def test_gta_feature_cache_and_connector_benchmark_are_fail_closed(
    tmp_path: Path,
) -> None:
    base_config, cache_config = prepare_gta_fixture(tmp_path)
    baseline_output = tmp_path / "baseline"
    assert baseline_main(
        [
            "--config",
            str(base_config),
            "--repo-root",
            str(tmp_path),
            "--output",
            str(baseline_output),
        ]
    ) == 0
    cache_output = tmp_path / "cache"
    assert build_cache_main(
        [
            "--config",
            str(cache_config),
            "--repo-root",
            str(tmp_path),
            "--output",
            str(cache_output),
        ]
    ) == 0
    cache_report = json.loads((cache_output / "feature_cache_report.json").read_text())
    assert cache_report["scope"]["components"] == 12
    assert cache_report["scope"]["samples"] == 12
    assert cache_report["test10_opened"] is False

    gta_config = tmp_path / "gta-eval-config.json"
    write_json(
        gta_config,
        {
            "base_connector_config": bind(base_config),
            "competition": "CBA",
            "feature_cache_manifest": bind(cache_output / "manifest.json"),
            "frozen_baseline_manifest": bind(baseline_output / "manifest.json"),
            "official_default_merge_distance_threshold": 0.4,
            "schema_version": 1,
            "test10_opened": False,
        },
    )
    evaluation_output = tmp_path / "gta-eval"
    assert evaluate_gta_main(
        [
            "--config",
            str(gta_config),
            "--repo-root",
            str(tmp_path),
            "--output",
            str(evaluation_output),
        ]
    ) == 0
    report = json.loads((evaluation_output / "gta_connector_evaluation.json").read_text())
    assert report["production_change_allowed"] is False
    assert report["unseen_claim"] is False
    assert report["test10_opened"] is False
    assert {row["method"] for row in report["methods"]} == {
        "development_candidate_cross_cue_union",
        "gta_official_sportsmot_default_pairwise",
        "loo_gta_official_distance_pairwise",
        "loo_gta_official_distance_constraint_graph",
    }
    assert report["promotion_assessment"]["test10_release_allowed"] is False


def test_tampered_official_weight_fails_before_output(tmp_path: Path) -> None:
    _, cache_config = prepare_gta_fixture(tmp_path)
    weight = tmp_path / "official" / "sports.pth"
    weight.write_bytes(weight.read_bytes() + b"tamper")
    output = tmp_path / "cache"
    assert build_cache_main(
        [
            "--config",
            str(cache_config),
            "--repo-root",
            str(tmp_path),
            "--output",
            str(output),
        ]
    ) == 2
    assert not output.exists()


def test_gta_paths_reject_test10(tmp_path: Path) -> None:
    _, cache_config = prepare_gta_fixture(tmp_path)
    output = tmp_path / "test10-cache"
    assert build_cache_main(
        [
            "--config",
            str(cache_config),
            "--repo-root",
            str(tmp_path),
            "--output",
            str(output),
        ]
    ) == 2
    assert not output.exists()
