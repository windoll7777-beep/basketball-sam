"""Extract KPR embeddings for frozen, label-free boundary endpoint samples.

This runner is CUDA-only.  It fails closed when CUDA is unavailable and never
falls back to CPU inference.  CPU work is limited to small-batch image decode
and crop preparation.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

from detect_track_atom_boundaries import sha256_file

HOTA_EVAL_DIR = Path(__file__).resolve().parent.parent
if str(HOTA_EVAL_DIR) not in sys.path:
    sys.path.insert(0, str(HOTA_EVAL_DIR))
from extract_kpr_embeddings import shifted_keypoints  # noqa: E402


FORBIDDEN_SAMPLE_KEYS = {
    "case_id",
    "gold_eligible",
    "hard_negative",
    "identity_component_id",
    "label",
    "left_component_id",
    "pair_id",
    "provisional_metric_eligible",
    "right_component_id",
    "detector_outcome",
    "detector_score",
    "primary_error",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True, type=Path)
    parser.add_argument("--samples", required=True, type=Path)
    parser.add_argument("--pose", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--kpr-root", required=True, type=Path)
    parser.add_argument(
        "--config",
        default="configs/kpr/imagenet/kpr_occ_posetrack_test.yaml",
    )
    parser.add_argument(
        "--checkpoint",
        default="pretrained_models/kpr_occ_pt_IN_82.34_92.33_42323828.pth.tar",
    )
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--cpu-threads", type=int, default=2)
    return parser.parse_args()


def read_jsonl(path: Path) -> list[dict]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def validate_samples(samples: list[dict]) -> list[dict]:
    indexed = {}
    for sample in samples:
        sample_id = sample.get("sample_id")
        if not isinstance(sample_id, str) or not sample_id:
            raise ValueError("endpoint sample lacks sample_id")
        leaked = FORBIDDEN_SAMPLE_KEYS & set(sample)
        if leaked:
            raise ValueError(
                f"endpoint sample leaks private fields: {sample_id} {sorted(leaked)}"
            )
        if sample_id in indexed:
            raise ValueError(f"duplicate endpoint sample: {sample_id}")
        if not isinstance(sample.get("bbox"), list) or len(sample["bbox"]) != 4:
            raise ValueError(f"endpoint sample lacks bbox: {sample_id}")
        indexed[sample_id] = sample
    return [indexed[key] for key in sorted(indexed)]


def pose_indexes(
    poses: list[dict],
) -> tuple[dict[tuple[int, int], dict], dict[int, list[tuple[int, dict]]]]:
    by_key: dict[tuple[int, int], dict] = {}
    by_frame: dict[int, list[tuple[int, dict]]] = defaultdict(list)
    for row in poses:
        key = (int(row["frame_idx"]), int(row["obj_id"]))
        if key in by_key:
            raise ValueError(f"duplicate pose row: {key}")
        pose = row.get("pose")
        if not isinstance(pose, dict):
            raise ValueError(f"pose row lacks pose object: {key}")
        by_key[key] = row
        by_frame[key[0]].append((key[1], pose))
    for values in by_frame.values():
        values.sort(key=lambda item: item[0])
    return by_key, by_frame


def crop_and_prompts(
    dataset: Path,
    sample: dict,
    pose_by_key: dict[tuple[int, int], dict],
    poses_by_frame: dict[int, list[tuple[int, dict]]],
) -> tuple[dict, dict]:
    frame_path = dataset / sample["frame_path"]
    if not frame_path.is_file():
        raise FileNotFoundError(f"endpoint frame missing: {frame_path}")
    expected_hash = sample.get("frame_sha256")
    if not isinstance(expected_hash, str) or sha256_file(frame_path) != expected_hash:
        raise ValueError(f"endpoint frame checksum mismatch: {frame_path}")
    frame = cv2.imread(str(frame_path))
    if frame is None:
        raise RuntimeError(f"cannot decode endpoint frame: {frame_path}")
    height, width = frame.shape[:2]
    x1, y1, x2, y2 = (int(value) for value in sample["bbox"])
    if not (0 <= x1 < x2 <= width and 0 <= y1 < y2 <= height):
        raise ValueError(f"endpoint bbox outside frame: {sample['sample_id']}")
    crop = frame[y1:y2, x1:x2]
    if crop.shape[0] < 16 or crop.shape[1] < 8:
        raise ValueError(f"endpoint crop too small: {sample['sample_id']}")
    frame_idx = int(sample["frame_idx"])
    tracklet_id = int(sample["source_tracklet_id"])
    matched = pose_by_key.get((frame_idx, tracklet_id))
    pose = (
        matched["pose"] if matched else {"keypoints": [None] * 17, "pose_quality": 0.0}
    )
    target_points = shifted_keypoints(
        pose.get("keypoints", []), sample["bbox"], crop.shape[:2]
    )
    negatives = []
    for other_tracklet_id, other_pose in poses_by_frame.get(frame_idx, []):
        if other_tracklet_id == tracklet_id:
            continue
        points = shifted_keypoints(
            other_pose.get("keypoints", []), sample["bbox"], crop.shape[:2]
        )
        if points[:, 2].any():
            negatives.append(points)
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    metadata = {
        "sample": sample,
        "pose_quality": float(pose.get("pose_quality", 0.0)),
        "target_prompt_available": bool(target_points[:, 2].any()),
        "negative_prompts": len(negatives),
        "sharpness": float(cv2.Laplacian(gray, cv2.CV_64F).var()),
    }
    request = {
        "image": crop,
        "keypoints_xyc": target_points,
        "negative_kps": (
            np.asarray(negatives, dtype=np.float32)
            if negatives
            else np.empty((0, 17, 3), dtype=np.float32)
        ),
    }
    return request, metadata


def frozen_quality_score(
    detection_score: float,
    pose_quality: float,
    mean_visibility: float,
    sharpness: float,
) -> float:
    sharpness_quality = sharpness / (sharpness + 100.0) if sharpness > 0 else 0.0
    score = (
        detection_score
        * max(0.25, pose_quality)
        * max(0.10, mean_visibility)
        * (0.5 + 0.5 * sharpness_quality)
    )
    return round(float(score), 6)


def output_record(
    metadata: dict, embedding: np.ndarray, visibility: np.ndarray
) -> dict:
    sample = metadata["sample"]
    visible = np.asarray(visibility, dtype=np.float32)
    mean_visibility = float(visible.mean()) if visible.size else 0.0
    record = {
        "sample_id": sample["sample_id"],
        "source_tracklet_id": int(sample["source_tracklet_id"]),
        "frame_idx": int(sample["frame_idx"]),
        "embedding": np.asarray(embedding, dtype=np.float32).round(5).tolist(),
        "visibility_scores": visible.round(5).tolist(),
        "detection_score": float(sample["detection_score"]),
        "pose_quality": round(float(metadata["pose_quality"]), 5),
        "target_prompt_available": bool(metadata["target_prompt_available"]),
        "negative_prompts": int(metadata["negative_prompts"]),
        "sharpness": round(float(metadata["sharpness"]), 5),
        "quality_score": frozen_quality_score(
            float(sample["detection_score"]),
            float(metadata["pose_quality"]),
            mean_visibility,
            float(metadata["sharpness"]),
        ),
    }
    # Older boundary packages expose a non-identity raw-track key.  New
    # component packages intentionally omit it and use a unique anonymous
    # numeric handle per sample so GPU outputs cannot reveal membership.
    tracklet_key = sample.get("tracklet_key")
    if isinstance(tracklet_key, str) and tracklet_key:
        record["tracklet_key"] = tracklet_key
    return record


def nvidia_smi_gate() -> str:
    result = subprocess.run(
        ["nvidia-smi", "--query-gpu=name,driver_version", "--format=csv,noheader"],
        capture_output=True,
        check=False,
        text=True,
        timeout=10,
    )
    if result.returncode != 0 or not result.stdout.strip():
        detail = result.stderr.strip() or result.stdout.strip() or "no GPU reported"
        raise RuntimeError(f"nvidia-smi GPU Gate failed: {detail}")
    return result.stdout.strip()


def run(args: argparse.Namespace) -> dict:
    if args.batch_size < 1 or args.cpu_threads not in {1, 2, 3}:
        raise ValueError("batch-size must be positive and cpu-threads must be 1..3")
    dataset_path = args.dataset.resolve()
    samples_path = args.samples.resolve()
    pose_path = args.pose.resolve()
    output_path = args.output.resolve()
    manifest_path = args.manifest.resolve()
    kpr_root = args.kpr_root.resolve()
    config_path = kpr_root / args.config
    checkpoint_path = kpr_root / args.checkpoint
    if not config_path.is_file() or not checkpoint_path.is_file():
        raise FileNotFoundError("KPR config or checkpoint missing")

    for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ[name] = str(args.cpu_threads)
    os.environ.setdefault("WANDB_MODE", "disabled")
    cv2.setNumThreads(args.cpu_threads)
    nvidia_smi = nvidia_smi_gate()

    import torch

    if not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA is unavailable; CPU fallback is forbidden for endpoint KPR"
        )
    torch.set_num_threads(args.cpu_threads)
    torch.backends.cudnn.benchmark = False
    probe = torch.ones(1, device="cuda") * 2
    if float(probe.item()) != 2.0:
        raise RuntimeError("CUDA tensor probe failed")

    os.chdir(kpr_root)
    sys.path.insert(0, str(kpr_root))
    import matplotlib
    import matplotlib.cm

    matplotlib.cm.get_cmap = matplotlib.colormaps.get_cmap
    from torchreid.scripts.builder import build_config
    from torchreid.tools.feature_extractor import KPRFeatureExtractor

    config = build_config(config_path=args.config)
    config.use_gpu = True
    extractor = KPRFeatureExtractor(config)

    samples = validate_samples(read_jsonl(samples_path))
    poses = read_jsonl(pose_path)
    pose_by_key, poses_by_frame = pose_indexes(poses)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    records = []
    with torch.inference_mode():
        for start in range(0, len(samples), args.batch_size):
            batch = []
            metadata = []
            for sample in samples[start : start + args.batch_size]:
                request, details = crop_and_prompts(
                    dataset_path, sample, pose_by_key, poses_by_frame
                )
                batch.append(request)
                metadata.append(details)
            _, embeddings, visibility, _ = extractor(batch)
            embeddings_np = embeddings.detach().float().cpu().numpy()
            visibility_np = visibility.detach().float().cpu().numpy()
            records.extend(
                output_record(details, embedding, visible)
                for details, embedding, visible in zip(
                    metadata, embeddings_np, visibility_np, strict=True
                )
            )
            print(
                f"batch {start // args.batch_size + 1} written={len(records)}",
                flush=True,
            )

    write_text = "".join(
        json.dumps(record, ensure_ascii=False, sort_keys=True) + "\n"
        for record in records
    )
    output_path.write_text(write_text, encoding="utf-8")
    prompt_hits = sum(record["target_prompt_available"] for record in records)
    summary = {
        "samples": len(samples),
        "written": len(records),
        "target_prompt_available": prompt_hits,
        "target_prompt_missing": len(records) - prompt_hits,
        "mean_quality_score": round(
            sum(record["quality_score"] for record in records) / len(records), 6
        )
        if records
        else None,
    }
    manifest = {
        "schema_version": 1,
        "advisory_only": True,
        "training_allowed": False,
        "cpu_fallback_allowed": False,
        "inputs": {
            "samples": {"path": str(samples_path), "sha256": sha256_file(samples_path)},
            "pose": {"path": str(pose_path), "sha256": sha256_file(pose_path)},
            "config": {"path": str(config_path), "sha256": sha256_file(config_path)},
            "checkpoint": {
                "path": str(checkpoint_path),
                "sha256": sha256_file(checkpoint_path),
            },
        },
        "parameters": {
            "batch_size": args.batch_size,
            "cpu_threads": args.cpu_threads,
            "quality_formula": "det*max(.25,pose)*max(.10,mean_visibility)*(.5+.5*sharpness/(sharpness+100))",
        },
        "runtime": {
            "nvidia_smi": nvidia_smi,
            "torch": torch.__version__,
            "torch_cuda": torch.version.cuda,
            "gpu": torch.cuda.get_device_name(0),
        },
        "summary": summary,
        "output": {"path": str(output_path), "sha256": sha256_file(output_path)},
    }
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return manifest


def main() -> int:
    manifest = run(parse_args())
    print(
        json.dumps(manifest["summary"], ensure_ascii=False, sort_keys=True), flush=True
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
