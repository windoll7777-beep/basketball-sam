"""Extract full-track SportsMOT OSNet features for the GTA splitter bakeoff.

The adapter consumes all checksum-bound observations in the seven CBA purity
Gold packages.  Gold identity fields are never passed to the feature model.
Frame bytes are checked against the frozen materialization manifests before a
crop is used.  The intended production run is isolated on ``bb198`` CUDA; no
project dependency is installed or changed.
"""

from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import random
import shutil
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
from build_gta_official_feature_cache import (
    GTAFeatureCacheError,
    _load_official_model,
)


DEFAULT_CONFIG = Path(__file__).with_name(
    "gta_official_splitter_benchmark_config.json"
)
OFFICIAL_KEYS = (
    "official_generate_tracklets_source",
    "official_osnet_source",
    "official_refine_tracklets_source",
    "official_sportsmot_weight",
)


class GTASplitterCacheError(GTAFeatureCacheError):
    """The full-track feature-cache contract is invalid."""


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    path.write_text(
        "".join(
            json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n"
            for row in rows
        ),
        encoding="utf-8",
    )


def _sample_id(game: str, raw_track: str, frame_idx: int, bbox: list[float]) -> str:
    payload = json.dumps(
        [game, raw_track, frame_idx, bbox],
        ensure_ascii=False,
        separators=(",", ":"),
    )
    digest = hashlib.sha256(payload.encode("utf-8")).hexdigest()[:20]
    return f"gta-splitter-sample-{digest}"


def _load_official_bindings(
    repo_root: Path, binding: dict
) -> tuple[dict, dict]:
    path, checksum = _verify_file(
        repo_root, binding, "official GTA feature config"
    )
    config = _read_json(path, "official GTA feature config")
    if (
        config.get("schema_version") != 1
        or config.get("competition") != "CBA"
        or config.get("test10_opened") is not False
    ):
        raise GTASplitterCacheError("official feature config safety mismatch")
    bindings = {
        "official_feature_config": {"path": str(path), "sha256": checksum}
    }
    for key in OFFICIAL_KEYS:
        source, source_sha = _verify_file(repo_root, config.get(key), key)
        bindings[key] = {"path": str(source), "sha256": source_sha}
    return config, bindings


def _load_gold_games(repo_root: Path, binding: dict) -> tuple[dict, dict]:
    path, checksum = _verify_file(repo_root, binding, "splitter Gold config")
    config = _read_json(path, "splitter Gold config")
    if config.get("schema_version") != 1 or config.get("test10_opened") is not False:
        raise GTASplitterCacheError("Gold config safety mismatch")
    games = {}
    bindings = {"gold_config": {"path": str(path), "sha256": checksum}}
    for entry in config.get("gold_games", []):
        game = entry.get("game")
        package = repo_root / str(entry.get("package"))
        _reject_test10(package, "splitter Gold package")
        manifest = package / "manifest.json"
        if not manifest.is_file() or sha256_file(manifest) != entry.get(
            "manifest_sha256"
        ):
            raise GTASplitterCacheError(f"{game} Gold manifest checksum mismatch")
        manifest_data = _read_json(manifest, f"{game} Gold manifest")
        rows_path = package / "component_tracklets.jsonl"
        expected_rows_sha = manifest_data.get("outputs", {}).get(
            "component_tracklets.jsonl"
        )
        if not rows_path.is_file() or sha256_file(rows_path) != expected_rows_sha:
            raise GTASplitterCacheError(f"{game} Gold rows checksum mismatch")
        rows = _read_jsonl(rows_path, f"{game} Gold rows")
        games[game] = rows
        bindings[game] = {
            "component_tracklets": {
                "path": str(rows_path),
                "sha256": expected_rows_sha,
            },
            "manifest": {
                "path": str(manifest),
                "sha256": entry["manifest_sha256"],
            },
        }
    return games, bindings


def _frame_hashes(manifest: dict, game: str) -> dict[int, str]:
    rows = manifest.get("output", {}).get("frames")
    if not isinstance(rows, list) or not rows:
        raise GTASplitterCacheError(f"{game} materialization has no frames")
    result = {}
    for row in rows:
        frame_idx = row.get("frame_idx")
        checksum = row.get("sha256")
        if (
            isinstance(frame_idx, bool)
            or not isinstance(frame_idx, int)
            or not isinstance(checksum, str)
            or len(checksum) != 64
            or frame_idx in result
        ):
            raise GTASplitterCacheError(f"{game} materialization frame is invalid")
        result[frame_idx] = checksum
    return result


def _load_samples(config_path: Path, repo_root: Path) -> tuple[dict, list[dict], dict]:
    _reject_test10(config_path, "GTA splitter config")
    config = _read_json(config_path, "GTA splitter config")
    if (
        config.get("schema_version") != 1
        or config.get("competition") != "CBA"
        or config.get("test10_opened") is not False
    ):
        raise GTASplitterCacheError("splitter config safety mismatch")
    official, official_bindings = _load_official_bindings(
        repo_root, config.get("official_feature_config")
    )
    gold, gold_bindings = _load_gold_games(repo_root, config.get("gold_config"))
    game_entries = config.get("games")
    if not isinstance(game_entries, list) or len(game_entries) != len(gold):
        raise GTASplitterCacheError("splitter game materializations are incomplete")
    samples = []
    materialization_bindings = {}
    seen = set()
    for entry in game_entries:
        game = entry.get("game")
        if game not in gold or game in materialization_bindings:
            raise GTASplitterCacheError(f"invalid or duplicate splitter game: {game}")
        manifest_path, manifest_sha = _verify_file(
            repo_root,
            entry.get("materialization_manifest"),
            f"{game} materialization manifest",
        )
        hashes = _frame_hashes(
            _read_json(manifest_path, f"{game} materialization manifest"), game
        )
        frame_root = Path(str(entry.get("frame_root")))
        _reject_test10(frame_root, f"{game} frame root")
        materialization_bindings[game] = {
            "frame_root": str(frame_root),
            "manifest": {"path": str(manifest_path), "sha256": manifest_sha},
        }
        for row in gold[game]:
            raw_track = row.get("source_tracklet_key") or row.get(
                "raw_tracklet_key"
            )
            frame_idx = row.get("frame_idx")
            bbox = [row.get(key) for key in ("x1", "y1", "x2", "y2")]
            if (
                not isinstance(raw_track, str)
                or isinstance(frame_idx, bool)
                or not isinstance(frame_idx, int)
                or not all(isinstance(value, (int, float)) for value in bbox)
                or not (bbox[0] < bbox[2] and bbox[1] < bbox[3])
                or frame_idx not in hashes
            ):
                raise GTASplitterCacheError(f"invalid {game} Gold observation")
            key = (game, raw_track, frame_idx)
            if key in seen:
                raise GTASplitterCacheError(f"duplicate raw observation: {key}")
            seen.add(key)
            samples.append(
                {
                    "bbox_xyxy": [float(value) for value in bbox],
                    "frame_idx": frame_idx,
                    "frame_root": str(frame_root),
                    "frame_sha256": hashes[frame_idx],
                    "game": game,
                    "raw_tracklet_key": raw_track,
                }
            )
    samples.sort(
        key=lambda row: (
            row["game"],
            row["frame_idx"],
            row["raw_tracklet_key"],
            row["bbox_xyxy"],
        )
    )
    for index, row in enumerate(samples):
        row["feature_index"] = index
        row["sample_id"] = _sample_id(
            row["game"],
            row["raw_tracklet_key"],
            row["frame_idx"],
            row["bbox_xyxy"],
        )
    bindings = {
        **official_bindings,
        **gold_bindings,
        "materializations": materialization_bindings,
    }
    return {**config, "official": official}, samples, bindings


def _extract(config: dict, samples: list[dict], bindings: dict):
    try:
        import numpy as np
        import torch
        import torchvision.transforms as transforms
        from PIL import Image
    except ImportError as exc:  # pragma: no cover - environment contract
        raise GTASplitterCacheError("splitter extraction dependencies are missing") from exc
    runtime = config.get("feature_runtime", {})
    device_name = runtime.get("device")
    if device_name not in {"cpu", "cuda"}:
        raise GTASplitterCacheError("feature device must be cpu or cuda")
    if device_name == "cuda" and not torch.cuda.is_available():
        raise GTASplitterCacheError("configured CUDA is unavailable")
    batch_size = runtime.get("batch_size")
    threads = runtime.get("torch_num_threads")
    if not isinstance(batch_size, int) or batch_size <= 0:
        raise GTASplitterCacheError("feature batch size must be positive")
    if not isinstance(threads, int) or threads <= 0:
        raise GTASplitterCacheError("torch thread count must be positive")
    torch.set_num_threads(threads)
    torch.manual_seed(0)
    random.seed(0)
    np.random.seed(0)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    official = config["official"]
    model, model_info = _load_official_model(
        official, {"bindings": bindings}
    )
    device = torch.device(device_name)
    model.to(device).eval()
    prep = official["preprocessing"]
    transform = transforms.Compose(
        [
            transforms.Resize(prep["image_size_height_width"]),
            transforms.ToTensor(),
            transforms.Normalize(mean=prep["pixel_mean"], std=prep["pixel_std"]),
        ]
    )
    dimension = official["expected_feature_dimension"]
    features = np.empty((len(samples), dimension), dtype=np.float32)
    norms = np.empty(len(samples), dtype=np.float32)
    pending_images = []
    pending_indices = []

    def flush() -> None:
        if not pending_images:
            return
        tensor = torch.stack(pending_images).to(device)
        with torch.inference_mode():
            raw = model(tensor)
        if raw.ndim != 2 or raw.shape[1] != dimension:
            raise GTASplitterCacheError(f"unexpected OSNet shape: {tuple(raw.shape)}")
        raw_norms = torch.linalg.vector_norm(raw, ord=2, dim=1, keepdim=True)
        if not torch.isfinite(raw).all() or not torch.all(raw_norms > 0):
            raise GTASplitterCacheError("OSNet emitted invalid features")
        normalized = (raw / raw_norms).detach().cpu().numpy().astype(np.float32)
        for offset, feature_index in enumerate(pending_indices):
            features[feature_index] = normalized[offset]
            norms[feature_index] = float(raw_norms[offset, 0].item())
        pending_images.clear()
        pending_indices.clear()

    key_fn = lambda row: (row["game"], row["frame_idx"])
    verified_frames = 0
    for (_, frame_idx), group in itertools.groupby(samples, key=key_fn):
        rows = list(group)
        frame_path = Path(rows[0]["frame_root"]) / f"f{frame_idx:06d}.jpg"
        if not frame_path.is_file() or sha256_file(frame_path) != rows[0][
            "frame_sha256"
        ]:
            raise GTASplitterCacheError(f"source frame checksum mismatch: {frame_path}")
        verified_frames += 1
        with Image.open(frame_path) as image:
            rgb = image.convert("RGB")
            for row in rows:
                pending_images.append(transform(rgb.crop(tuple(row["bbox_xyxy"]))))
                pending_indices.append(row["feature_index"])
                if len(pending_images) >= batch_size:
                    flush()
    flush()
    if not np.isfinite(features).all():
        raise GTASplitterCacheError("feature matrix is incomplete")
    return features, norms, model_info, verified_frames


def build_cache(config_path: Path, repo_root: Path) -> dict:
    config, samples, bindings = _load_samples(config_path, repo_root)
    expected = config.get("expected", {})
    if len(samples) != expected.get("observations"):
        raise GTASplitterCacheError("full-track observation count mismatch")
    raw_tracks = {(row["game"], row["raw_tracklet_key"]) for row in samples}
    if len(raw_tracks) != expected.get("raw_tracks"):
        raise GTASplitterCacheError("full-track raw-track count mismatch")
    features, norms, model_info, verified_frames = _extract(
        config, samples, bindings
    )
    public_samples = [
        {key: value for key, value in row.items() if key != "frame_root"}
        for row in samples
    ]
    report = {
        "advisory_only": True,
        "competition": "CBA",
        "device": config["feature_runtime"]["device"],
        "feature_dimension": int(features.shape[1]),
        "inputs": {
            **bindings,
            "config": {
                "path": str(config_path),
                "sha256": sha256_file(config_path),
            },
        },
        "labels_used_for_feature_extraction": False,
        "model": model_info,
        "official_repository": config["official"]["official_repository"],
        "preprocessing": config["official"]["preprocessing"],
        "production_change_allowed": False,
        "runtime": config["feature_runtime"],
        "schema_version": 1,
        "scope": {
            "games": len({row["game"] for row in samples}),
            "observations": len(samples),
            "raw_tracks": len(raw_tracks),
            "unique_source_frames": verified_frames,
        },
        "test10_opened": False,
        "training_allowed": False,
        "unseen_claim": False,
    }
    return {
        "features": features,
        "norms": norms,
        "report": report,
        "samples": public_samples,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--repo-root", type=Path, default=Path.cwd())
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        import numpy as np

        output = args.output.resolve()
        _reject_test10(output, "GTA splitter feature output")
        if output.exists():
            raise GTASplitterCacheError(f"output already exists: {output}")
        built = build_cache(args.config.resolve(), args.repo_root.resolve())
        temp = output.with_name(f".{output.name}.tmp")
        if temp.exists():
            shutil.rmtree(temp)
        temp.mkdir(parents=True)
        samples_path = temp / "samples.jsonl"
        features_path = temp / "features.npy"
        norms_path = temp / "pre_normalization_norms.npy"
        report_path = temp / "feature_cache_report.json"
        _write_jsonl(samples_path, built["samples"])
        np.save(features_path, built["features"], allow_pickle=False)
        np.save(norms_path, built["norms"], allow_pickle=False)
        _write_json(report_path, built["report"])
        manifest = {
            "advisory_only": True,
            "inputs": built["report"]["inputs"],
            "official_repository": built["report"]["official_repository"],
            "outputs": {
                path.name: sha256_file(path)
                for path in (samples_path, features_path, norms_path, report_path)
            },
            "production_change_allowed": False,
            "schema_version": 1,
            "test10_opened": False,
            "training_allowed": False,
            "unseen_claim": False,
        }
        _write_json(temp / "manifest.json", manifest)
        temp.rename(output)
        scope = built["report"]["scope"]
        print(
            "GTA splitter feature cache: "
            f"observations={scope['observations']} raw_tracks={scope['raw_tracks']} "
            f"frames={scope['unique_source_frames']} "
            f"device={built['report']['device']}",
            flush=True,
        )
        return 0
    except (GTASplitterCacheError, ReadinessError, OSError, ValueError) as exc:
        print(f"ERROR: {exc}", flush=True)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
