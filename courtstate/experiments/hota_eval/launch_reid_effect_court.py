"""Atomically launch one detached, resource-limited R8 court projection stage."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--python", required=True, type=Path)
    parser.add_argument("--script", required=True, type=Path)
    parser.add_argument("--video", required=True, type=Path)
    parser.add_argument("--tracklets", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--kali-root", required=True, type=Path)
    parser.add_argument("--git-commit", required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--sample-frames", type=int, default=5)
    parser.add_argument("--frame-key", choices=("frame_idx", "clip_frame"), default="frame_idx")
    parser.add_argument("--cpu-cores", default="0-3")
    parser.add_argument("--nice", type=int, default=10)
    return parser.parse_args()


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def build_command(args: argparse.Namespace) -> list[str]:
    if args.sample_frames < 1:
        raise ValueError("--sample-frames must be positive")
    if not 0 <= args.nice <= 19:
        raise ValueError("--nice must be between 0 and 19")
    return [
        "taskset",
        "-c",
        args.cpu_cores,
        "nice",
        "-n",
        str(args.nice),
        str(args.python),
        str(args.script),
    ]


def build_environment(args: argparse.Namespace) -> dict[str, str]:
    if args.frame_key not in {"frame_idx", "clip_frame"}:
        raise ValueError("--frame-key must be frame_idx or clip_frame")
    return dict(
        os.environ,
        OMP_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
        OPENBLAS_NUM_THREADS="1",
        CP_VIDEO=str(args.video),
        CP_TRACKLETS=str(args.tracklets),
        CP_OUT=str(args.output_dir / "tracklets_court.jsonl"),
        CP_H_OUT=str(args.output_dir / "court_H.jsonl"),
        CP_MODEL=str(args.model),
        CP_KALI_ROOT=str(args.kali_root),
        CP_DEVICE=args.device,
        CP_SAMPLE=str(args.sample_frames),
        CP_FRAME_KEY=args.frame_key,
        CP_H_STRIDE="0",
        CP_DROP_OUTSIDE="0",
    )


def main() -> int:
    args = parse_args()
    for path in (args.python, args.script, args.video, args.tracklets, args.model, args.kali_root):
        if not path.exists():
            raise FileNotFoundError(f"missing input: {path}")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    log_path = args.output_dir / "run.log"
    manifest_path = args.output_dir / "launch.json"
    if log_path.exists() or manifest_path.exists():
        raise FileExistsError(f"refusing to reuse launched output: {args.output_dir}")
    lock_dir = args.output_dir / "launch.lock"
    lock_dir.mkdir()

    command = build_command(args)
    environment = build_environment(args)
    with log_path.open("x") as log:
        process = subprocess.Popen(
            command,
            env=environment,
            stdin=subprocess.DEVNULL,
            stdout=log,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
    manifest = {
        "schema_version": 1,
        "git_commit": args.git_commit,
        "started_at": datetime.now(timezone.utc).isoformat(),
        "pid": process.pid,
        "command": command,
        "resources": {
            "cpu_cores": args.cpu_cores,
            "nice": args.nice,
            "omp_threads": 1,
            "device": args.device,
        },
        "inputs": {
            "video": str(args.video),
            "video_sha256": sha256(args.video),
            "video_frame_key": args.frame_key,
            "tracklets": str(args.tracklets),
            "tracklets_sha256": sha256(args.tracklets),
            "model": str(args.model),
            "model_sha256": sha256(args.model),
            "kali_root": str(args.kali_root),
        },
        "outputs": {
            "log": str(log_path),
            "tracklets": str(args.output_dir / "tracklets_court.jsonl"),
            "homography": str(args.output_dir / "court_H.jsonl"),
        },
    }
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True) + "\n")
    print(json.dumps({"pid": process.pid, "output_dir": str(args.output_dir)}, sort_keys=True), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
