"""Build checksum-bound 0-based detection clips for tracker A/B replay."""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--detections", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--clip", action="append", required=True, help="NAME:START:END:VIDEO")
    parser.add_argument("--git-commit", required=True)
    return parser.parse_args()


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def parse_clip(value: str) -> tuple[str, int, int, Path]:
    parts = value.split(":", 3)
    if len(parts) != 4:
        raise ValueError(f"invalid --clip {value!r}; expected NAME:START:END:VIDEO")
    name, start_text, end_text, video_text = parts
    start, end = int(start_text), int(end_text)
    if not name or start < 0 or end < start:
        raise ValueError(f"invalid --clip range: {value!r}")
    return name, start, end, Path(video_text)


def slice_rows(rows: list[dict], start: int, end: int) -> list[dict]:
    output = []
    for row in rows:
        source_frame_idx = int(row["frame_idx"])
        if start <= source_frame_idx <= end:
            output.append(
                {
                    **row,
                    "source_frame_idx": source_frame_idx,
                    "frame_idx": source_frame_idx - start,
                }
            )
    return output


def write_jsonl(path: Path, rows: list[dict]) -> None:
    with path.open("x") as target:
        for row in rows:
            target.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")


def main() -> int:
    args = parse_args()
    if not args.detections.exists():
        raise FileNotFoundError(args.detections)
    clip_specs = [parse_clip(value) for value in args.clip]
    if len({name for name, _, _, _ in clip_specs}) != len(clip_specs):
        raise ValueError("duplicate clip name")
    for _, _, _, video in clip_specs:
        if not video.exists():
            raise FileNotFoundError(video)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = args.output_dir / "manifest.json"
    if manifest_path.exists():
        raise FileExistsError(f"refusing to reuse output: {args.output_dir}")

    source_rows = [json.loads(line) for line in args.detections.read_text().splitlines() if line.strip()]
    clips = []
    for name, start, end, video in clip_specs:
        rows = slice_rows(source_rows, start, end)
        if not rows:
            raise RuntimeError(f"no detections for {name} frames {start}-{end}")
        output_path = args.output_dir / f"{name}.detections.jsonl"
        write_jsonl(output_path, rows)
        class_counts = Counter(str(row["cls"]) for row in rows)
        clips.append(
            {
                "clip": name,
                "source_start_frame": start,
                "source_end_frame": end,
                "video": str(video),
                "video_sha256": sha256(video),
                "output": str(output_path),
                "output_sha256": sha256(output_path),
                "rows": len(rows),
                "frames_with_detections": len({int(row["frame_idx"]) for row in rows}),
                "class_counts": dict(sorted(class_counts.items())),
            }
        )

    manifest = {
        "schema_version": 1,
        "git_commit": args.git_commit,
        "source_detections": str(args.detections),
        "source_detections_sha256": sha256(args.detections),
        "clips": clips,
    }
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True) + "\n")
    print(json.dumps(manifest, ensure_ascii=False, sort_keys=True), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
