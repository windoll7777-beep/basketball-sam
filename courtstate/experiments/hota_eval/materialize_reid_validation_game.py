"""Materialize reviewed shots and runtime metadata from a frozen R9 manifest."""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--manifest-sha256", required=True)
    parser.add_argument("--game-id", required=True)
    parser.add_argument("--output-dir", required=True, type=Path)
    return parser.parse_args()


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def select_game(manifest: dict, game_id: str) -> dict:
    matches = [game for game in manifest["games"] if game["game_id"] == game_id]
    if len(matches) != 1:
        raise ValueError(f"expected exactly one game {game_id!r}, got {len(matches)}")
    return matches[0]


def main() -> int:
    args = parse_args()
    actual_manifest_hash = sha256(args.manifest)
    if actual_manifest_hash != args.manifest_sha256:
        raise ValueError("dataset manifest checksum mismatch")
    manifest = json.loads(args.manifest.read_text())
    game = select_game(manifest, args.game_id)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    shots_path = args.output_dir / "reviewed-shots.jsonl"
    shots_path.write_text(
        "".join(json.dumps(shot, ensure_ascii=False, sort_keys=True) + "\n" for shot in game["reviewed_shots"])
    )
    runtime = {
        "dataset_id": manifest["dataset_id"],
        "dataset_manifest": str(args.manifest),
        "dataset_manifest_sha256": actual_manifest_hash,
        "game_id": game["game_id"],
        "role": game["role"],
        "video": game["video"],
        "video_sha256": game["video_sha256"],
        "video_metadata": game["video_metadata"],
        "reviewed_shots": str(shots_path),
        "reviewed_shots_sha256": sha256(shots_path),
        "selected_live_shots": game["selected_live_shots"],
        "selection_inputs": game["selection_inputs"],
    }
    runtime_path = args.output_dir / "runtime.json"
    runtime_path.write_text(json.dumps(runtime, ensure_ascii=False, indent=2, sort_keys=True) + "\n")
    print(
        f"materialized {args.game_id} -> {args.output_dir} "
        f"shots_sha256={runtime['reviewed_shots_sha256']}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
