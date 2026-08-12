"""Decode checksum-bound video frames for clean occlusion appearance requests."""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from collections import defaultdict
from pathlib import Path

import cv2

from audit_automatic_identity_benchmark_readiness import (
    ReadinessError,
    _read_json,
    _read_jsonl,
    _reject_test10,
    _verify_file,
    sha256_file,
)


class FrameMaterializationError(ReadinessError):
    """A frame-package binding or video decode is invalid."""


def _write_json(path: Path, value: object) -> None:
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    path.write_text("".join(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in rows), encoding="utf-8")


def _load_request_package(repo_root: Path, binding: object) -> tuple[Path, dict, list[dict]]:
    manifest_path, _ = _verify_file(repo_root, binding, "clean appearance request manifest")
    manifest = _read_json(manifest_path, "clean appearance request manifest")
    if (
        manifest.get("schema_version") != 1
        or manifest.get("advisory_only") is not True
        or manifest.get("production_change_allowed") is not False
        or manifest.get("training_allowed") is not False
        or manifest.get("test10_opened") is not False
    ):
        raise FrameMaterializationError("clean appearance request contract mismatch")
    samples_path = manifest_path.parent / "samples.jsonl"
    if not samples_path.is_file() or sha256_file(samples_path) != (manifest.get("outputs") or {}).get("samples.jsonl"):
        raise FrameMaterializationError("clean appearance samples checksum mismatch")
    return manifest_path, manifest, _read_jsonl(samples_path, "clean appearance samples")


def materialize(config_path: Path, repo_root: Path, output: Path) -> dict:
    _reject_test10(config_path, "frame materialization config")
    config = _read_json(config_path, "frame materialization config")
    if config.get("schema_version") != 1 or config.get("test10_opened") is not False:
        raise FrameMaterializationError("config must be schema v1 with test10_opened=false")
    manifest_path, request_manifest, samples = _load_request_package(repo_root, config.get("request_manifest"))
    videos = (request_manifest.get("inputs") or {}).get("videos")
    if not isinstance(videos, dict):
        raise FrameMaterializationError("request manifest lacks video bindings")
    by_game: dict[str, list[dict]] = defaultdict(list)
    seen = set()
    for sample in samples:
        sample_id = sample.get("sample_id")
        game = sample.get("game")
        if not isinstance(sample_id, str) or sample_id in seen or not isinstance(game, str):
            raise FrameMaterializationError("invalid or duplicate clean appearance sample")
        _reject_test10(game, "frame materialization game")
        seen.add(sample_id)
        by_game[game].append(sample)
    if set(by_game) != set(videos):
        raise FrameMaterializationError("sample games do not match video bindings")
    if output.exists():
        raise FrameMaterializationError(f"output already exists: {output}")
    output.mkdir(parents=True)
    per_game = {}
    output_digests = {}
    try:
        for game in sorted(by_game):
            video_path, video_sha = _verify_file(repo_root, videos[game], f"{game} video")
            game_dir = output / game
            frames_dir = game_dir / "frames"
            frames_dir.mkdir(parents=True)
            wanted = sorted({int(row["frame_idx"]) for row in by_game[game]})
            wanted_set = set(wanted)
            capture = cv2.VideoCapture(str(video_path))
            if not capture.isOpened():
                raise FrameMaterializationError(f"cannot open video: {video_path}")
            decoded = {}
            frame_idx = 0
            high = wanted[-1]
            while frame_idx <= high:
                ok, frame = capture.read()
                if not ok:
                    break
                if frame_idx in wanted_set:
                    frame_path = frames_dir / f"f{frame_idx:06d}.jpg"
                    if not cv2.imwrite(str(frame_path), frame, [cv2.IMWRITE_JPEG_QUALITY, 95]):
                        raise FrameMaterializationError(f"cannot write frame: {frame_path}")
                    decoded[frame_idx] = {
                        "frame_path": f"frames/{frame_path.name}",
                        "frame_sha256": sha256_file(frame_path),
                        "frame_size": [int(frame.shape[1]), int(frame.shape[0])],
                    }
                frame_idx += 1
            capture.release()
            missing = sorted(wanted_set - set(decoded))
            if missing:
                raise FrameMaterializationError(f"{game} missing decoded frames: {missing[:5]}")
            packaged_samples = []
            pose_tracks = []
            for sample in sorted(by_game[game], key=lambda row: row["sample_id"]):
                info = decoded[int(sample["frame_idx"])]
                width, height = info["frame_size"]
                raw_box = sample.get("bbox")
                if not isinstance(raw_box, list) or len(raw_box) != 4:
                    raise FrameMaterializationError(f"invalid bbox: {sample['sample_id']}")
                x1 = max(0, min(width - 1, int(round(float(raw_box[0])))))
                y1 = max(0, min(height - 1, int(round(float(raw_box[1])))))
                x2 = max(x1 + 1, min(width, int(round(float(raw_box[2])))))
                y2 = max(y1 + 1, min(height, int(round(float(raw_box[3])))))
                if x2 - x1 < 8 or y2 - y1 < 16:
                    raise FrameMaterializationError(f"clipped bbox too small: {sample['sample_id']}")
                row = {
                    "bbox": [x1, y1, x2, y2],
                    "detection_score": float(sample["detection_score"]),
                    "frame_idx": int(sample["frame_idx"]),
                    "frame_path": info["frame_path"],
                    "frame_sha256": info["frame_sha256"],
                    "sample_id": sample["sample_id"],
                    "source_tracklet_id": int(sample["source_tracklet_id"]),
                }
                packaged_samples.append(row)
                pose_tracks.append({
                    "frame_idx": row["frame_idx"], "obj_id": row["source_tracklet_id"],
                    "sample_id": row["sample_id"], "x1": x1, "y1": y1, "x2": x2, "y2": y2,
                })
            samples_path = game_dir / "samples.jsonl"
            tracks_path = game_dir / "pose_tracks.jsonl"
            _write_jsonl(samples_path, packaged_samples)
            _write_jsonl(tracks_path, pose_tracks)
            game_manifest = {
                "advisory_only": True,
                "game": game,
                "input_video": {"path": str(video_path), "sha256": video_sha},
                "outputs": {"pose_tracks.jsonl": sha256_file(tracks_path), "samples.jsonl": sha256_file(samples_path)},
                "schema_version": 1,
                "summary": {"samples": len(packaged_samples), "unique_frames": len(wanted)},
                "test10_opened": False,
                "training_allowed": False,
            }
            game_manifest_path = game_dir / "manifest.json"
            _write_json(game_manifest_path, game_manifest)
            per_game[game] = game_manifest["summary"]
            output_digests[f"{game}/manifest.json"] = sha256_file(game_manifest_path)
        manifest = {
            "advisory_only": True,
            "inputs": {"request_manifest": {"path": str(manifest_path), "sha256": sha256_file(manifest_path)}},
            "outputs": output_digests,
            "production_change_allowed": False,
            "schema_version": 1,
            "summary": {"per_game": per_game, "samples": len(samples), "unique_frames": sum(row["unique_frames"] for row in per_game.values())},
            "test10_opened": False,
            "training_allowed": False,
        }
        _write_json(output / "manifest.json", manifest)
        return manifest
    except Exception:
        shutil.rmtree(output)
        raise


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--repo-root", default=Path.cwd(), type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args(argv)
    result = materialize(args.config.resolve(), args.repo_root.resolve(), args.output.resolve())
    print(json.dumps(result["summary"], ensure_ascii=False, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
