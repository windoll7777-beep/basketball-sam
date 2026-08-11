"""Build a checksum-bound GTA SportsMOT OSNet cache for connector Gold crops.

The official GTA repository is consumed as immutable source/weight artifacts;
it is not installed into the project environment.  This adapter loads the
official OSNet architecture file directly, applies the preprocessing shown in
official ``generate_tracklets.py``, and crops checksum-bound original frames
instead of the review page's annotated images.  The cache remains private,
development-only, and never reads test10.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import math
import random
import sys
from pathlib import Path

from audit_automatic_identity_benchmark_readiness import (
    ReadinessError,
    _read_json,
    _read_jsonl,
    _reject_test10,
    _verify_file,
    _write_json,
    sha256_file,
)
from evaluate_cross_track_connector_baselines import (
    ConnectorBenchmarkError,
    _load_dataset,
    _manifest_output,
)


DEFAULT_CONFIG = Path(__file__).with_name("gta_official_feature_cache_config.json")


class GTAFeatureCacheError(ConnectorBenchmarkError):
    """The official GTA cache inputs or extraction contract are invalid."""


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    path.write_text(
        "".join(
            json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in rows
        ),
        encoding="utf-8",
    )


def _finite_list(value: object, size: int, description: str) -> list[float]:
    if not isinstance(value, list) or len(value) != size:
        raise GTAFeatureCacheError(f"{description} must contain {size} values")
    result = []
    for item in value:
        if isinstance(item, bool) or not isinstance(item, (int, float)):
            raise GTAFeatureCacheError(f"{description} must be numeric")
        number = float(item)
        if not math.isfinite(number):
            raise GTAFeatureCacheError(f"{description} must be finite")
        result.append(number)
    return result


def _load_config(config_path: Path, repo_root: Path) -> tuple[dict, dict]:
    _reject_test10(config_path, "GTA feature cache config")
    config = _read_json(config_path, "GTA feature cache config")
    if (
        config.get("schema_version") != 1
        or config.get("competition") != "CBA"
        or config.get("test10_opened") is not False
    ):
        raise GTAFeatureCacheError(
            "GTA cache config must be schema v1 CBA with test10_opened=false"
        )
    base_path, base_sha = _verify_file(
        repo_root, config.get("base_connector_config"), "base connector config"
    )
    base_data = _load_dataset(base_path, repo_root)
    official_bindings = {}
    for key, description in (
        ("official_generate_tracklets_source", "official GTA feature source"),
        ("official_osnet_source", "official GTA OSNet source"),
        ("official_refine_tracklets_source", "official GTA connector source"),
        ("official_sportsmot_weight", "official GTA SportsMOT weight"),
    ):
        path, checksum = _verify_file(repo_root, config.get(key), description)
        official_bindings[key] = {"path": str(path), "sha256": checksum}
    repository = config.get("official_repository")
    if (
        not isinstance(repository, dict)
        or repository.get("url") != "https://github.com/sjc042/gta-link.git"
        or not isinstance(repository.get("commit"), str)
        or len(repository["commit"]) != 40
    ):
        raise GTAFeatureCacheError("official GTA repository provenance is invalid")
    dimension = config.get("expected_feature_dimension")
    if isinstance(dimension, bool) or not isinstance(dimension, int) or dimension <= 0:
        raise GTAFeatureCacheError("expected GTA feature dimension is invalid")
    preprocessing = config.get("preprocessing")
    if not isinstance(preprocessing, dict):
        raise GTAFeatureCacheError("GTA preprocessing config is missing")
    image_size = preprocessing.get("image_size_height_width")
    if (
        not isinstance(image_size, list)
        or len(image_size) != 2
        or not all(isinstance(value, int) and value > 0 for value in image_size)
        or preprocessing.get("source") != "official_generate_tracklets.py"
        or preprocessing.get("l2_normalize_output") is not True
    ):
        raise GTAFeatureCacheError("GTA image preprocessing contract mismatch")
    _finite_list(preprocessing.get("pixel_mean"), 3, "pixel_mean")
    pixel_std = _finite_list(preprocessing.get("pixel_std"), 3, "pixel_std")
    if any(value <= 0 for value in pixel_std):
        raise GTAFeatureCacheError("pixel_std values must be positive")
    runtime = config.get("runtime")
    if (
        not isinstance(runtime, dict)
        or runtime.get("device") != "cpu"
        or not isinstance(runtime.get("batch_size"), int)
        or runtime["batch_size"] <= 0
        or not isinstance(runtime.get("torch_num_threads"), int)
        or runtime["torch_num_threads"] <= 0
    ):
        raise GTAFeatureCacheError("GTA runtime must explicitly freeze positive CPU settings")
    return config, {
        **base_data,
        "bindings": {
            **base_data["bindings"],
            "base_connector_config": {"path": str(base_path), "sha256": base_sha},
            **official_bindings,
        },
    }


def _evidence_samples(rows: list[dict]) -> dict[str, dict]:
    selected: dict[str, dict] = {}
    for row in rows:
        evidence = row.get("evidence")
        if not isinstance(evidence, list) or not evidence:
            raise GTAFeatureCacheError(
                f"candidate has no review evidence: {row.get('review_id')}"
            )
        for item in evidence:
            if not isinstance(item, dict) or item.get("side") not in {"left", "right"}:
                raise GTAFeatureCacheError("candidate evidence row is invalid")
            side = item["side"]
            component = row[f"{side}_component_id"]
            sample_id = item.get("sample_id")
            frame = item.get("source_frame_idx")
            frame_sha = item.get("source_frame_sha256")
            if (
                not isinstance(sample_id, str)
                or not sample_id
                or isinstance(frame, bool)
                or not isinstance(frame, int)
                or not isinstance(frame_sha, str)
                or len(frame_sha) != 64
            ):
                raise GTAFeatureCacheError("candidate evidence lacks sample/frame binding")
            expected = {
                "component_id": component,
                "frame_idx": frame,
                "frame_sha256": frame_sha,
                "game": row["game"],
                "sample_id": sample_id,
            }
            previous = selected.setdefault(sample_id, expected)
            if previous != expected:
                raise GTAFeatureCacheError(
                    f"sample has conflicting candidate provenance: {sample_id}"
                )
    return selected


def _load_selected_samples(
    repo_root: Path, data: dict, selected: dict[str, dict]
) -> tuple[list[dict], dict]:
    source_path = Path(data["bindings"]["source_candidate_manifest"]["path"])
    source_manifest = _read_json(source_path, "source candidate manifest")
    input_binding_path, input_binding_sha = _manifest_output(
        source_path, source_manifest, "input_binding.json", "source candidates"
    )
    input_binding = _read_json(input_binding_path, "source candidate input binding")
    if input_binding.get("schema_version") != 1 or input_binding.get(
        "test10_opened"
    ) is not False:
        raise GTAFeatureCacheError("source input binding safety flags mismatch")
    required_frames = input_binding.get("required_frames")
    if not isinstance(required_frames, list):
        raise GTAFeatureCacheError("source input binding lacks required_frames")
    required = {}
    for row in required_frames:
        if not isinstance(row, dict):
            raise GTAFeatureCacheError("required frame row is invalid")
        sample_id = row.get("sample_id")
        signature = (row.get("game"), row.get("sha256"))
        if not isinstance(sample_id, str) or sample_id in required:
            raise GTAFeatureCacheError("required frame sample IDs are invalid")
        required[sample_id] = signature
    for sample_id, expected in selected.items():
        if required.get(sample_id) != (expected["game"], expected["frame_sha256"]):
            raise GTAFeatureCacheError(
                f"selected sample is not bound by required_frames: {sample_id}"
            )

    games = input_binding.get("bindings", {}).get("games")
    if not isinstance(games, list):
        raise GTAFeatureCacheError("source input binding has no games")
    game_bindings = {}
    selected_rows = []
    found = set()
    for game_entry in games:
        if not isinstance(game_entry, dict) or not isinstance(game_entry.get("game"), str):
            raise GTAFeatureCacheError("source input game binding is invalid")
        game = game_entry["game"]
        samples_path, samples_sha = _verify_file(
            repo_root,
            game_entry.get("simultaneous_outputs", {}).get("samples.jsonl"),
            f"{game} simultaneous samples",
        )
        manifest_path, manifest_sha = _verify_file(
            repo_root,
            game_entry.get("simultaneous_manifest"),
            f"{game} simultaneous manifest",
        )
        manifest = _read_json(manifest_path, f"{game} simultaneous manifest")
        outputs = manifest.get("outputs")
        if not isinstance(outputs, dict) or outputs.get("samples.jsonl") != samples_sha:
            raise GTAFeatureCacheError(f"{game} simultaneous manifest/sample mismatch")
        game_bindings[game] = {
            "manifest": {"path": str(manifest_path), "sha256": manifest_sha},
            "samples": {"path": str(samples_path), "sha256": samples_sha},
        }
        for sample in _read_jsonl(samples_path, f"{game} simultaneous samples"):
            sample_id = sample.get("sample_id")
            expected = selected.get(sample_id)
            if expected is None:
                continue
            if sample_id in found:
                raise GTAFeatureCacheError(f"selected sample is duplicated: {sample_id}")
            if (
                expected["game"] != game
                or sample.get("frame_idx") != expected["frame_idx"]
                or sample.get("frame_sha256") != expected["frame_sha256"]
            ):
                raise GTAFeatureCacheError(f"selected sample metadata mismatch: {sample_id}")
            bbox = sample.get("bbox")
            if not isinstance(bbox, list) or len(bbox) != 4:
                raise GTAFeatureCacheError(f"selected sample lacks bbox: {sample_id}")
            x1, y1, x2, y2 = _finite_list(bbox, 4, f"{sample_id} bbox")
            if not (x1 < x2 and y1 < y2):
                raise GTAFeatureCacheError(f"selected sample bbox is empty: {sample_id}")
            frame_path = sample.get("frame_path")
            if not isinstance(frame_path, str) or not frame_path:
                raise GTAFeatureCacheError(f"selected sample lacks frame path: {sample_id}")
            _reject_test10(frame_path, "selected GTA source frame")
            resolved_frame = (manifest_path.parent / frame_path).resolve()
            if not resolved_frame.is_file() or sha256_file(resolved_frame) != expected[
                "frame_sha256"
            ]:
                raise GTAFeatureCacheError(
                    f"selected source frame checksum mismatch: {sample_id}"
                )
            selected_rows.append(
                {
                    **expected,
                    "bbox_xyxy": [x1, y1, x2, y2],
                    "frame_path": str(resolved_frame),
                }
            )
            found.add(sample_id)
    if found != set(selected):
        missing = sorted(set(selected) - found)
        raise GTAFeatureCacheError(f"selected samples missing from ledgers: {missing[:3]}")
    selected_rows.sort(
        key=lambda row: (
            row["game"],
            row["component_id"],
            row["frame_idx"],
            row["sample_id"],
        )
    )
    return selected_rows, {
        "source_candidate_input_binding": {
            "path": str(input_binding_path),
            "sha256": input_binding_sha,
        },
        "simultaneous_packages": game_bindings,
    }


def _load_official_model(config: dict, data: dict):
    try:
        import torch
    except ImportError as exc:  # pragma: no cover - environment contract
        raise GTAFeatureCacheError("PyTorch is required for GTA feature extraction") from exc
    source = Path(data["bindings"]["official_osnet_source"]["path"])
    spec = importlib.util.spec_from_file_location("gta_official_osnet_bound", source)
    if spec is None or spec.loader is None:
        raise GTAFeatureCacheError("cannot load checksum-bound official OSNet source")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    if not hasattr(module, "osnet_x1_0"):
        raise GTAFeatureCacheError("official OSNet source lacks osnet_x1_0")
    model = module.osnet_x1_0(
        num_classes=1, pretrained=False, loss="softmax", use_gpu=False
    )
    weight_path = Path(data["bindings"]["official_sportsmot_weight"]["path"])
    checkpoint = torch.load(weight_path, map_location="cpu", weights_only=False)
    if not isinstance(checkpoint, dict) or not isinstance(
        checkpoint.get("state_dict"), dict
    ):
        raise GTAFeatureCacheError("official SportsMOT checkpoint lacks state_dict")
    model_state = model.state_dict()
    matched = {}
    discarded = []
    for key, value in checkpoint["state_dict"].items():
        normalized = key[7:] if key.startswith("module.") else key
        if normalized in model_state and model_state[normalized].size() == value.size():
            matched[normalized] = value
        else:
            discarded.append(normalized)
    if not matched:
        raise GTAFeatureCacheError("no official SportsMOT layers match OSNet")
    model_state.update(matched)
    model.load_state_dict(model_state)
    model.eval()
    checkpoint_rank1 = checkpoint.get("rank1")
    if checkpoint_rank1 is not None:
        try:
            checkpoint_rank1 = float(checkpoint_rank1)
        except (TypeError, ValueError) as exc:
            raise GTAFeatureCacheError("checkpoint rank1 is not scalar") from exc
        if not math.isfinite(checkpoint_rank1):
            raise GTAFeatureCacheError("checkpoint rank1 is not finite")
    return model, {
        "checkpoint_epoch": checkpoint.get("epoch"),
        "checkpoint_rank1": checkpoint_rank1,
        "discarded_layers": sorted(discarded),
        "matched_layers": len(matched),
        "model_parameters": sum(parameter.numel() for parameter in model.parameters()),
        "state_dict_layers": len(checkpoint["state_dict"]),
    }


def _extract_features(config: dict, data: dict, samples: list[dict]) -> tuple[list[dict], dict]:
    try:
        import numpy as np
        import torch
        import torchvision.transforms as transforms
        from PIL import Image
    except ImportError as exc:  # pragma: no cover - environment contract
        raise GTAFeatureCacheError(
            "numpy, Pillow, torch, and torchvision are required"
        ) from exc
    runtime = config["runtime"]
    torch.set_num_threads(runtime["torch_num_threads"])
    torch.manual_seed(0)
    random.seed(0)
    np.random.seed(0)
    torch.use_deterministic_algorithms(True)
    model, model_info = _load_official_model(config, data)
    model.to(torch.device("cpu"))
    preprocessing = config["preprocessing"]
    transform = transforms.Compose(
        [
            transforms.Resize(preprocessing["image_size_height_width"]),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=preprocessing["pixel_mean"], std=preprocessing["pixel_std"]
            ),
        ]
    )
    feature_rows = []
    expected_dimension = config["expected_feature_dimension"]
    batch_size = runtime["batch_size"]
    for start in range(0, len(samples), batch_size):
        batch_rows = samples[start : start + batch_size]
        images = []
        for sample in batch_rows:
            with Image.open(sample["frame_path"]) as image:
                rgb = image.convert("RGB")
                crop = rgb.crop(tuple(sample["bbox_xyxy"]))
                images.append(transform(crop))
        tensor = torch.stack(images, dim=0)
        with torch.inference_mode():
            features = model(tensor).detach().cpu()
        if features.ndim != 2 or features.shape != (
            len(batch_rows),
            expected_dimension,
        ):
            raise GTAFeatureCacheError(
                f"official OSNet output shape mismatch: {tuple(features.shape)}"
            )
        norms = torch.linalg.vector_norm(features, ord=2, dim=1, keepdim=True)
        if not torch.isfinite(features).all() or not torch.all(norms > 0):
            raise GTAFeatureCacheError("official OSNet emitted invalid features")
        features = features / norms
        for sample, feature, original_norm in zip(
            batch_rows, features.tolist(), norms[:, 0].tolist()
        ):
            feature_rows.append(
                {
                    "bbox_xyxy": sample["bbox_xyxy"],
                    "component_id": sample["component_id"],
                    "feature": [float(value) for value in feature],
                    "feature_dimension": expected_dimension,
                    "frame_idx": sample["frame_idx"],
                    "frame_sha256": sample["frame_sha256"],
                    "game": sample["game"],
                    "l2_normalized": True,
                    "pre_normalization_l2_norm": float(original_norm),
                    "sample_id": sample["sample_id"],
                }
            )
    return feature_rows, model_info


def build_gta_feature_cache(config_path: Path, repo_root: Path) -> dict:
    config, data = _load_config(config_path, repo_root)
    selected = _evidence_samples(data["eligible_rows"])
    samples, sample_bindings = _load_selected_samples(repo_root, data, selected)
    feature_rows, model_info = _extract_features(config, data, samples)
    # Component IDs are only game-local provenance; qualify them by game in
    # every aggregate to avoid cross-game hash/name collisions.
    components = sorted({(row["game"], row["component_id"]) for row in feature_rows})
    per_game = {}
    for game in data["games"]:
        game_rows = [row for row in feature_rows if row["game"] == game]
        per_game[game] = {
            "components": len({row["component_id"] for row in game_rows}),
            "samples": len(game_rows),
            "unique_frames": len(
                {(row["frame_idx"], row["frame_sha256"]) for row in game_rows}
            ),
        }
    report = {
        "advisory_only": True,
        "competition": "CBA",
        "device": "cpu",
        "feature_dimension": config["expected_feature_dimension"],
        "inputs": {
            **data["bindings"],
            **sample_bindings,
            "config": {"path": str(config_path), "sha256": sha256_file(config_path)},
        },
        "model": model_info,
        "official_source_artifacts_unmodified": True,
        "official_repository": config["official_repository"],
        "preprocessing": config["preprocessing"],
        "production_change_allowed": False,
        "runtime": config["runtime"],
        "schema_version": 1,
        "scope": {
            "components": len(components),
            "eligible_reviewed_pairs": len(data["eligible_rows"]),
            "per_game": per_game,
            "samples": len(feature_rows),
            "unique_source_frames": len(
                {(row["game"], row["frame_idx"], row["frame_sha256"]) for row in feature_rows}
            ),
        },
        "test10_opened": False,
        "training_allowed": False,
        "unseen_claim": False,
    }
    return {"feature_rows": feature_rows, "report": report}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--repo-root", type=Path, default=Path.cwd())
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        _reject_test10(args.output, "GTA feature cache output")
        if args.output.exists():
            raise GTAFeatureCacheError(f"output already exists: {args.output}")
        built = build_gta_feature_cache(args.config.resolve(), args.repo_root.resolve())
        # Validate serialization before creating the output directory so a
        # malformed runtime value cannot leave a half-written cache.
        json.dumps(built["report"], ensure_ascii=False, sort_keys=True)
        for row in built["feature_rows"]:
            json.dumps(row, ensure_ascii=False, sort_keys=True)
        args.output.mkdir(parents=True)
        features_path = args.output / "gta_official_features.jsonl"
        report_path = args.output / "feature_cache_report.json"
        _write_jsonl(features_path, built["feature_rows"])
        _write_json(report_path, built["report"])
        manifest = {
            "advisory_only": True,
            "inputs": built["report"]["inputs"],
            "official_repository": built["report"]["official_repository"],
            "outputs": {
                features_path.name: sha256_file(features_path),
                report_path.name: sha256_file(report_path),
            },
            "production_change_allowed": False,
            "schema_version": 1,
            "test10_opened": False,
            "training_allowed": False,
            "unseen_claim": False,
        }
        _write_json(args.output / "manifest.json", manifest)
        scope = built["report"]["scope"]
        print(
            "GTA official feature cache: "
            f"components={scope['components']} samples={scope['samples']} "
            "device=cpu production_change_allowed=false",
            flush=True,
        )
        return 0
    except (
        ConnectorBenchmarkError,
        GTAFeatureCacheError,
        ReadinessError,
        OSError,
        RuntimeError,
        TypeError,
        ValueError,
    ) as exc:
        print(f"GTA feature cache failed closed: {exc}", file=sys.stderr, flush=True)
        return 2


if __name__ == "__main__":
    sys.exit(main())
