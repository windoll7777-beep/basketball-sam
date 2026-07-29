"""Materialize label-free endpoint frames from a checksum-bound source video."""

from __future__ import annotations

import argparse
import json
import os
import sys
from collections import defaultdict
from pathlib import Path

import cv2

from detect_track_atom_boundaries import sha256_file
from extract_boundary_endpoint_kpr import FORBIDDEN_SAMPLE_KEYS


def read_jsonl(path: Path) -> list[dict]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.write_text(
        "".join(
            json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in rows
        ),
        encoding="utf-8",
    )


def validate_samples(samples: list[dict]) -> list[dict]:
    indexed = {}
    frame_paths: dict[int, str] = {}
    for sample in samples:
        sample_id = sample.get("sample_id")
        leaked = FORBIDDEN_SAMPLE_KEYS & set(sample)
        frame_idx = sample.get("frame_idx")
        frame_path = sample.get("frame_path")
        if (
            not isinstance(sample_id, str)
            or not sample_id
            or leaked
            or not isinstance(frame_idx, int)
            or frame_idx < 0
            or not isinstance(frame_path, str)
            or not frame_path
        ):
            raise ValueError(f"invalid or private endpoint sample: {sample_id}")
        if sample_id in indexed:
            raise ValueError(f"duplicate endpoint sample: {sample_id}")
        previous = frame_paths.setdefault(frame_idx, frame_path)
        if previous != frame_path:
            raise ValueError(f"samples disagree on source frame path: f{frame_idx}")
        indexed[sample_id] = sample
    return [indexed[key] for key in sorted(indexed)]


def rebound_sample(sample: dict, frame_path: str, frame_hash: str, size: list[int]) -> dict:
    rebound = {
        **sample,
        "frame_path": frame_path,
        "frame_sha256": frame_hash,
        "frame_size": size,
    }
    return rebound


def materialize(
    video: Path,
    samples_path: Path,
    dataset_output: Path,
    output_samples: Path,
    manifest_path: Path,
    jpeg_quality: int = 95,
    cpu_threads: int = 2,
) -> dict:
    if not 1 <= jpeg_quality <= 100:
        raise ValueError("jpeg-quality must be 1..100")
    if cpu_threads not in {1, 2, 3}:
        raise ValueError("cpu-threads must be 1..3")
    video = video.resolve()
    samples_path = samples_path.resolve()
    dataset_output = dataset_output.resolve()
    output_samples = output_samples.resolve()
    manifest_path = manifest_path.resolve()
    if not video.is_file():
        raise FileNotFoundError(f"endpoint source video missing: {video}")
    for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ[name] = str(cpu_threads)
    cv2.setNumThreads(cpu_threads)
    samples = validate_samples(read_jsonl(samples_path))
    by_frame: dict[int, list[dict]] = defaultdict(list)
    for sample in samples:
        by_frame[int(sample["frame_idx"])].append(sample)
    if not by_frame:
        raise ValueError("endpoint sample ledger is empty")

    frames_dir = dataset_output / "frames"
    frames_dir.mkdir(parents=True, exist_ok=True)
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise RuntimeError(f"cannot open endpoint source video: {video}")
    frame_records = {}
    try:
        for frame_idx in sorted(by_frame):
            if not cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx):
                raise RuntimeError(f"cannot seek endpoint source frame: f{frame_idx}")
            ok, frame = cap.read()
            if not ok:
                raise RuntimeError(f"cannot decode endpoint source frame: f{frame_idx}")
            height, width = frame.shape[:2]
            relative_path = f"frames/f{frame_idx:06d}.jpg"
            destination = dataset_output / relative_path
            if not cv2.imwrite(
                str(destination), frame, [cv2.IMWRITE_JPEG_QUALITY, jpeg_quality]
            ):
                raise RuntimeError(f"cannot write materialized endpoint frame: {destination}")
            frame_records[frame_idx] = {
                "frame_idx": frame_idx,
                "path": relative_path,
                "sha256": sha256_file(destination),
                "frame_size": [width, height],
            }
    finally:
        cap.release()

    rebound = [
        rebound_sample(
            sample,
            frame_records[int(sample["frame_idx"])]["path"],
            frame_records[int(sample["frame_idx"])]["sha256"],
            frame_records[int(sample["frame_idx"])]["frame_size"],
        )
        for sample in samples
    ]
    output_samples.parent.mkdir(parents=True, exist_ok=True)
    write_jsonl(output_samples, rebound)
    manifest = {
        "schema_version": 1,
        "advisory_only": True,
        "training_allowed": False,
        "labels_used": False,
        "inputs": {
            "video": {"path": str(video), "sha256": sha256_file(video)},
            "samples": {"path": str(samples_path), "sha256": sha256_file(samples_path)},
        },
        "parameters": {
            "jpeg_quality": jpeg_quality,
            "cpu_threads": cpu_threads,
            "decode": "OpenCV absolute frame seek; one decode per unique frame",
        },
        "summary": {
            "samples": len(rebound),
            "unique_frames": len(frame_records),
            "first_frame": min(frame_records),
            "last_frame": max(frame_records),
        },
        "output": {
            "samples": {
                "path": str(output_samples),
                "sha256": sha256_file(output_samples),
            },
            "frames": [frame_records[key] for key in sorted(frame_records)],
        },
    }
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return manifest


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--video", required=True, type=Path)
    parser.add_argument("--samples", required=True, type=Path)
    parser.add_argument("--dataset-output", required=True, type=Path)
    parser.add_argument("--output-samples", required=True, type=Path)
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--jpeg-quality", type=int, default=95)
    parser.add_argument("--cpu-threads", type=int, default=2)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    manifest = materialize(
        args.video,
        args.samples,
        args.dataset_output,
        args.output_samples,
        args.manifest,
        args.jpeg_quality,
        args.cpu_threads,
    )
    print(json.dumps(manifest["summary"], sort_keys=True), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
