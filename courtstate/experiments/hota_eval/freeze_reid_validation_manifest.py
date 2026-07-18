"""Freeze a checksum-bound multi-game ReID validation dataset manifest."""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from fractions import Fraction
from pathlib import Path


SCHEMA_VERSION = 1


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--spec", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--git-commit", required=True)
    return parser.parse_args()


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def run_output(command: list[str]) -> str:
    result = subprocess.run(command, check=True, capture_output=True, text=True)
    return result.stdout


def tool_version(tool: str) -> str:
    return run_output([tool, "-version"]).splitlines()[0]


def parse_rate(value: str) -> float:
    if not value or value == "0/0":
        raise ValueError(f"invalid frame rate: {value!r}")
    return float(Fraction(value))


def decoded_frame_count(stream: dict) -> int:
    read_frames = stream.get("nb_read_frames")
    value = read_frames if read_frames not in (None, "N/A") else stream.get("nb_frames")
    if not value or value == "N/A":
        raise ValueError("ffprobe did not report a decoded frame count")
    return int(value)


def probe_video(path: Path) -> dict:
    raw = run_output([
        "ffprobe",
        "-v",
        "error",
        "-select_streams",
        "v:0",
        "-count_frames",
        "-show_entries",
        "stream=width,height,avg_frame_rate,r_frame_rate,nb_frames,nb_read_frames,duration",
        "-of",
        "json",
        str(path),
    ])
    streams = json.loads(raw).get("streams", [])
    if len(streams) != 1:
        raise ValueError(f"expected one video stream in {path}, got {len(streams)}")
    stream = streams[0]
    rate_raw = stream.get("avg_frame_rate") or stream.get("r_frame_rate")
    return {
        "width": int(stream["width"]),
        "height": int(stream["height"]),
        "frame_count": decoded_frame_count(stream),
        "container_frame_count": int(stream["nb_frames"])
        if stream.get("nb_frames") not in (None, "N/A")
        else None,
        "fps": parse_rate(rate_raw),
        "fps_rational": rate_raw,
        "duration_seconds": float(stream["duration"]),
    }


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def validate_shots(shots: list[dict], frame_count: int) -> None:
    if not shots:
        raise ValueError("shots file is empty")
    if int(shots[0]["start_frame"]) != 0:
        raise ValueError("first shot must start at frame 0")
    if int(shots[-1]["end_frame"]) != frame_count - 1:
        raise ValueError("last shot must end at the final video frame")
    for index, shot in enumerate(shots):
        if int(shot["shot_id"]) != index:
            raise ValueError(f"shot_id is not contiguous at index {index}")
        start = int(shot["start_frame"])
        end = int(shot["end_frame"])
        if start > end:
            raise ValueError(f"empty shot {index}")
        if index and start != int(shots[index - 1]["end_frame"]) + 1:
            raise ValueError(f"shot coverage has a gap or overlap at {index}")
        if shot["kind"] not in {"live", "nonlive", "unknown"}:
            raise ValueError(f"invalid shot kind at {index}: {shot['kind']}")


def apply_cut_review(shots: list[dict], reviews: list[dict]) -> list[dict]:
    expected_boundaries = {int(shot["start_frame"]) for shot in shots[1:]}
    review_boundaries = {int(review["boundary_frame"]) for review in reviews}
    if expected_boundaries != review_boundaries:
        raise ValueError(
            f"cut review boundaries do not match raw shots: expected {sorted(expected_boundaries)}, "
            f"got {sorted(review_boundaries)}"
        )
    by_boundary = {int(review["boundary_frame"]): review for review in reviews}
    reviewed = [dict(shots[0])]
    for shot in shots[1:]:
        boundary = int(shot["start_frame"])
        decision = by_boundary[boundary]["decision"]
        if decision == "keep_cut":
            reviewed.append(dict(shot))
        elif decision == "merge_false_positive":
            previous = reviewed[-1]
            if previous["kind"] != shot["kind"]:
                raise ValueError(f"cannot merge different shot kinds at frame {boundary}")
            previous_count = int(previous["end_frame"]) - int(previous["start_frame"]) + 1
            current_count = int(shot["end_frame"]) - int(shot["start_frame"]) + 1
            previous["end_frame"] = int(shot["end_frame"])
            previous["player_mean"] = round(
                (float(previous["player_mean"]) * previous_count + float(shot["player_mean"]) * current_count)
                / (previous_count + current_count),
                2,
            )
        else:
            raise ValueError(f"invalid cut review decision at frame {boundary}: {decision}")
    for shot_id, shot in enumerate(reviewed):
        shot["shot_id"] = shot_id
    return reviewed


def decoded_frame_hashes(path: Path, width: int, height: int, frames: list[int]) -> dict[str, str]:
    ordered = sorted(set(frames))
    expression = "+".join(f"eq(n\\,{frame})" for frame in ordered)
    result = subprocess.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-i",
            str(path),
            "-vf",
            f"select={expression}",
            "-fps_mode",
            "passthrough",
            "-pix_fmt",
            "rgb24",
            "-f",
            "rawvideo",
            "pipe:1",
        ],
        check=True,
        capture_output=True,
    )
    frame_bytes = width * height * 3
    expected = frame_bytes * len(ordered)
    if len(result.stdout) != expected:
        raise ValueError(
            f"decoded byte count mismatch for {path}: expected {expected}, got {len(result.stdout)}"
        )
    return {
        str(frame): hashlib.sha256(result.stdout[index * frame_bytes : (index + 1) * frame_bytes]).hexdigest()
        for index, frame in enumerate(ordered)
    }


def selected_live_shots(shots: list[dict], selected_ids: list[int]) -> list[dict]:
    if len(selected_ids) != len(set(selected_ids)):
        raise ValueError("selected_shot_ids contains duplicates")
    by_id = {int(shot["shot_id"]): shot for shot in shots}
    selected = []
    for shot_id in selected_ids:
        if shot_id not in by_id:
            raise ValueError(f"selected shot does not exist: {shot_id}")
        shot = by_id[shot_id]
        if shot["kind"] != "live":
            raise ValueError(f"selected shot is not live: {shot_id}")
        selected.append({
            "shot_id": shot_id,
            "start_frame": int(shot["start_frame"]),
            "end_frame": int(shot["end_frame"]),
            "frame_count": int(shot["end_frame"]) - int(shot["start_frame"]) + 1,
            "kind": "live",
            "player_mean": float(shot["player_mean"]),
        })
    return selected


def validate_policy(games: list[dict], policy: dict) -> dict:
    if len(games) < int(policy["min_games"]):
        raise ValueError("not enough games")
    game_ids = [game["game_id"] for game in games]
    if len(game_ids) != len(set(game_ids)):
        raise ValueError("game_id values must be unique")
    total_live = sum(game["selected_live_frames"] for game in games)
    if total_live < int(policy["min_total_live_frames"]):
        raise ValueError(f"only {total_live} selected live frames")
    longest = max(
        shot["frame_count"]
        for game in games
        for shot in game["selected_live_shots"]
    )
    if longest < int(policy["min_continuous_live_frames"]):
        raise ValueError(f"longest live shot is only {longest} frames")
    for game in games:
        minimum = int(game["minimum_live_frames"])
        if game["selected_live_frames"] < minimum:
            raise ValueError(
                f"{game['game_id']} has {game['selected_live_frames']} live frames, expected at least {minimum}"
            )
    promotion_games = sum(game["role"] == "promotion" for game in games)
    if promotion_games < int(policy["min_promotion_games"]):
        raise ValueError("not enough promotion games")
    return {
        "game_count": len(games),
        "promotion_game_count": promotion_games,
        "selected_live_frames": total_live,
        "longest_continuous_live_frames": longest,
    }


def freeze_selection_inputs(items: list[dict]) -> list[dict]:
    frozen = []
    for item in items:
        path = Path(item["path"])
        if not path.is_file():
            raise FileNotFoundError(path)
        actual = sha256(path)
        if actual != item["sha256"]:
            raise ValueError(f"selection input checksum mismatch: {item['name']}")
        frozen.append({"name": item["name"], "path": str(path), "sha256": actual})
    return frozen


def freeze_game(spec: dict) -> dict:
    video = Path(spec["video"])
    shots_path = Path(spec["shots"])
    if not video.is_file():
        raise FileNotFoundError(video)
    if not shots_path.is_file():
        raise FileNotFoundError(shots_path)
    metadata = probe_video(video)
    expected = spec["expected"]
    video_hash = sha256(video)
    if video_hash != expected["video_sha256"]:
        raise ValueError(f"video checksum mismatch for {spec['game_id']}")
    if metadata["frame_count"] != int(expected["frame_count"]):
        raise ValueError(f"frame count mismatch for {spec['game_id']}")
    if metadata["width"] != int(expected["width"]) or metadata["height"] != int(expected["height"]):
        raise ValueError(f"video dimensions mismatch for {spec['game_id']}")
    if metadata["fps_rational"] != expected["fps_rational"]:
        raise ValueError(f"frame rate mismatch for {spec['game_id']}")
    raw_shots = read_jsonl(shots_path)
    validate_shots(raw_shots, metadata["frame_count"])
    shots_hash = sha256(shots_path)
    if shots_hash != expected["shots_sha256"]:
        raise ValueError(f"shots checksum mismatch for {spec['game_id']}")
    reviewed_shots = apply_cut_review(raw_shots, spec["cut_review"])
    validate_shots(reviewed_shots, metadata["frame_count"])
    selected = selected_live_shots(reviewed_shots, [int(value) for value in spec["selected_shot_ids"]])
    boundary_frames = [0, metadata["frame_count"] - 1]
    for shot in selected:
        boundary_frames.extend((shot["start_frame"], shot["end_frame"]))
    return {
        "game_id": spec["game_id"],
        "role": spec["role"],
        "history": spec["history"],
        "video": str(video),
        "video_sha256": video_hash,
        "video_metadata": metadata,
        "raw_shots": str(shots_path),
        "raw_shots_sha256": shots_hash,
        "raw_shot_count": len(raw_shots),
        "cut_review": spec["cut_review"],
        "reviewed_shots": reviewed_shots,
        "selection_inputs": freeze_selection_inputs(spec["selection_inputs"]),
        "selected_live_shots": selected,
        "selected_live_frames": sum(shot["frame_count"] for shot in selected),
        "minimum_live_frames": int(spec["minimum_live_frames"]),
        "decoded_rgb24_sha256": decoded_frame_hashes(
            video, metadata["width"], metadata["height"], boundary_frames
        ),
    }


def main() -> int:
    args = parse_args()
    spec = json.loads(args.spec.read_text())
    games = [freeze_game(game) for game in spec["games"]]
    manifest = {
        "schema_version": SCHEMA_VERSION,
        "dataset_id": spec["dataset_id"],
        "git_commit": args.git_commit,
        "spec": str(args.spec),
        "spec_sha256": sha256(args.spec),
        "policy": spec["policy"],
        "summary": validate_policy(games, spec["policy"]),
        "games": games,
        "tools": {
            "ffmpeg": tool_version("ffmpeg"),
            "ffprobe": tool_version("ffprobe"),
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True) + "\n")
    sidecar = args.output.with_name(args.output.name + ".sha256")
    sidecar.write_text(f"{sha256(args.output)}  {args.output.name}\n")
    print(json.dumps(manifest["summary"], ensure_ascii=False, sort_keys=True), flush=True)
    print(f"manifest -> {args.output} sha256={sha256(args.output)}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
