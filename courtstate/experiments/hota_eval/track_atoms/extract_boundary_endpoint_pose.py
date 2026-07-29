"""Extract CUDA-only YOLO poses for label-free endpoint frame samples."""

from __future__ import annotations

import argparse
import json
import os
import sys
from collections import defaultdict
from pathlib import Path

import cv2

from detect_track_atom_boundaries import sha256_file
from extract_boundary_endpoint_kpr import FORBIDDEN_SAMPLE_KEYS, nvidia_smi_gate

HOTA_EVAL_DIR = Path(__file__).resolve().parent.parent
if str(HOTA_EVAL_DIR) not in sys.path:
    sys.path.insert(0, str(HOTA_EVAL_DIR))
from pose_feature_extract import (  # noqa: E402
    best_pose_match,
    extract_features,
    pose_for_frame,
    small_target_kpts,
    torso_crop_feature,
)


def read_jsonl(path: Path) -> list[dict]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def validate_inputs(samples: list[dict], tracks: list[dict]) -> list[dict]:
    samples_by_id = {}
    for sample in samples:
        sample_id = sample.get("sample_id")
        leaked = FORBIDDEN_SAMPLE_KEYS & set(sample)
        if not isinstance(sample_id, str) or not sample_id or leaked:
            raise ValueError(f"invalid or private endpoint sample: {sample_id}")
        if sample_id in samples_by_id:
            raise ValueError(f"duplicate endpoint sample: {sample_id}")
        samples_by_id[sample_id] = sample
    tracks_by_id = {}
    frame_object_keys = set()
    for track in tracks:
        sample_id = track.get("sample_id")
        leaked = FORBIDDEN_SAMPLE_KEYS & set(track)
        if not isinstance(sample_id, str) or not sample_id or leaked:
            raise ValueError(f"invalid or private endpoint pose track: {sample_id}")
        if sample_id in tracks_by_id:
            raise ValueError(f"duplicate endpoint pose track: {sample_id}")
        key = (int(track["frame_idx"]), int(track["obj_id"]))
        if key in frame_object_keys:
            raise ValueError(f"duplicate endpoint frame/object: {key}")
        frame_object_keys.add(key)
        tracks_by_id[sample_id] = track
    if set(samples_by_id) != set(tracks_by_id):
        raise ValueError("endpoint sample/pose-track coverage mismatch")
    merged = []
    for sample_id in sorted(samples_by_id):
        sample = samples_by_id[sample_id]
        track = tracks_by_id[sample_id]
        bbox = [int(value) for value in sample.get("bbox", [])]
        if (
            len(bbox) != 4
            or int(sample["frame_idx"]) != int(track["frame_idx"])
            or int(sample["source_tracklet_id"]) != int(track["obj_id"])
            or bbox != [
                int(track["x1"]),
                int(track["y1"]),
                int(track["x2"]),
                int(track["y2"]),
            ]
        ):
            raise ValueError(f"endpoint sample/pose-track binding mismatch: {sample_id}")
        merged.append(sample)
    return merged


def output_record(sample: dict, frame, keypoints, source: str) -> dict:
    bbox = tuple(int(value) for value in sample["bbox"])
    features = extract_features(keypoints)
    features["torso_color"] = torso_crop_feature(frame, keypoints, bbox)
    return {
        "sample_id": sample["sample_id"],
        "frame_idx": int(sample["frame_idx"]),
        "obj_id": int(sample["source_tracklet_id"]),
        "box": list(bbox),
        "pose_source": source,
        "pose": features,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True, type=Path)
    parser.add_argument("--samples", required=True, type=Path)
    parser.add_argument("--tracks", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--device", default="0")
    parser.add_argument("--iou-threshold", type=float, default=0.15)
    parser.add_argument("--small-edge", type=int, default=120)
    parser.add_argument("--cpu-threads", type=int, default=2)
    return parser.parse_args()


def run(args: argparse.Namespace) -> dict:
    if args.cpu_threads not in {1, 2, 3}:
        raise ValueError("cpu-threads must be 1..3")
    if args.iou_threshold <= 0 or args.small_edge < 0:
        raise ValueError("iou-threshold must be positive and small-edge non-negative")
    dataset = args.dataset.resolve()
    samples_path = args.samples.resolve()
    tracks_path = args.tracks.resolve()
    output_path = args.output.resolve()
    manifest_path = args.manifest.resolve()
    model_path = args.model.resolve()
    if not model_path.is_file():
        raise FileNotFoundError(f"pose model missing: {model_path}")
    for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ[name] = str(args.cpu_threads)
    cv2.setNumThreads(args.cpu_threads)
    nvidia_smi = nvidia_smi_gate()

    import torch
    from ultralytics import YOLO

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable; CPU fallback is forbidden for pose")
    torch.set_num_threads(args.cpu_threads)
    if float((torch.ones(1, device="cuda") * 2).item()) != 2.0:
        raise RuntimeError("CUDA tensor probe failed")

    samples = validate_inputs(read_jsonl(samples_path), read_jsonl(tracks_path))
    by_frame: dict[int, list[dict]] = defaultdict(list)
    for sample in samples:
        by_frame[int(sample["frame_idx"])].append(sample)
    model = YOLO(str(model_path))
    records = []
    full_hits = 0
    small_hits = 0
    missing = 0
    for index, (frame_idx, frame_samples) in enumerate(sorted(by_frame.items()), 1):
        frame_path = dataset / str(frame_samples[0]["frame_path"])
        expected_hash = str(frame_samples[0].get("frame_sha256", ""))
        if not frame_path.is_file() or sha256_file(frame_path) != expected_hash:
            raise ValueError(f"endpoint pose frame checksum mismatch: {frame_path}")
        if any(
            sample["frame_path"] != frame_samples[0]["frame_path"]
            or sample.get("frame_sha256") != expected_hash
            for sample in frame_samples
        ):
            raise ValueError(f"endpoint samples disagree on frame content: f{frame_idx}")
        frame = cv2.imread(str(frame_path))
        if frame is None:
            raise RuntimeError(f"cannot decode endpoint pose frame: {frame_path}")
        pose_boxes, pose_keypoints = pose_for_frame(model, frame, args.device)
        for sample in sorted(frame_samples, key=lambda row: row["sample_id"]):
            bbox = tuple(int(value) for value in sample["bbox"])
            keypoints = best_pose_match(
                bbox, pose_boxes, pose_keypoints, args.iou_threshold
            )
            source = "full"
            if keypoints is None and args.small_edge > 0:
                width = bbox[2] - bbox[0]
                height = bbox[3] - bbox[1]
                if min(width, height) < args.small_edge:
                    keypoints, _ = small_target_kpts(
                        model, frame, bbox, args.device
                    )
                    source = "small" if keypoints is not None else "missing"
            if keypoints is None:
                source = "missing"
                missing += 1
            elif source == "small":
                small_hits += 1
            else:
                full_hits += 1
            records.append(output_record(sample, frame, keypoints, source))
        if index % 20 == 0:
            print(
                f"frames {index}/{len(by_frame)} written={len(records)}",
                flush=True,
            )

    records.sort(key=lambda row: row["sample_id"])
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        "".join(
            json.dumps(record, ensure_ascii=False, sort_keys=True) + "\n"
            for record in records
        ),
        encoding="utf-8",
    )
    summary = {
        "samples": len(samples),
        "unique_frames": len(by_frame),
        "written": len(records),
        "full_pose_hits": full_hits,
        "small_pose_hits": small_hits,
        "pose_missing": missing,
    }
    manifest = {
        "schema_version": 1,
        "advisory_only": True,
        "training_allowed": False,
        "cpu_fallback_allowed": False,
        "inputs": {
            "samples": {"path": str(samples_path), "sha256": sha256_file(samples_path)},
            "tracks": {"path": str(tracks_path), "sha256": sha256_file(tracks_path)},
            "model": {"path": str(model_path), "sha256": sha256_file(model_path)},
        },
        "parameters": {
            "device": args.device,
            "iou_threshold": args.iou_threshold,
            "small_edge": args.small_edge,
            "cpu_threads": args.cpu_threads,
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
    print(json.dumps(manifest["summary"], sort_keys=True), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
