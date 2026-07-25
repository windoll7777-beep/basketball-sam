"""Prepare a checksum-bound dense box-GT review window from frozen artifacts.

The script does not run a detector or tracker. It materializes selected source
frames, maps frozen per-frame tracklets to identity-prefill boxes, filters the
frozen detection cache for add-box snapping, and creates one visual thumbnail
per identity. The output is consumed by ``build_box_gt_package.py``.

Example:
    python3 prepare_box_gt_window.py \
        --video /data/cba_test1.mov \
        --tracklets /artifacts/tracklets.normalized.jsonl \
        --identities /artifacts/identities.json \
        --detections /artifacts/detections.jsonl \
        --window 300:420 \
        --output /artifacts/gold0/cba-test1-w1
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import cv2


@dataclass(frozen=True)
class Window:
    start: int
    end: int

    @property
    def frame_count(self) -> int:
        return self.end - self.start + 1

    def contains(self, frame_idx: int) -> bool:
        return self.start <= frame_idx <= self.end

    def to_json(self) -> dict[str, int]:
        return {"start": self.start, "end": self.end, "frame_count": self.frame_count}


def parse_window(value: str) -> Window:
    try:
        start_text, end_text = value.split(":", 1)
        window = Window(int(start_text), int(end_text))
    except (ValueError, TypeError) as exc:
        raise argparse.ArgumentTypeError("window must be START:END (inclusive)") from exc
    if window.start < 0 or window.end < window.start:
        raise argparse.ArgumentTypeError("window must satisfy 0 <= START <= END")
    return window


def validate_windows(windows: list[Window]) -> list[Window]:
    ordered = sorted(windows, key=lambda window: (window.start, window.end))
    for left, right in zip(ordered, ordered[1:]):
        if right.start <= left.end:
            raise ValueError(f"overlapping windows: {left.start}:{left.end} and {right.start}:{right.end}")
    return ordered


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def sha256_directory_files(path: Path) -> str:
    digest = hashlib.sha256()
    for file_path in sorted(p for p in path.iterdir() if p.is_file()):
        digest.update(file_path.name.encode("utf-8"))
        digest.update(b"\0")
        digest.update(sha256_file(file_path).encode("ascii"))
        digest.update(b"\n")
    return digest.hexdigest()


def load_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def frame_of(row: dict) -> int:
    return int(row["video_frame_idx"] if "video_frame_idx" in row else row["frame_idx"])


def tracklet_key_of(row: dict) -> str:
    shot_id = int(row.get("shot_id", 0))
    tracklet_id = int(row.get("tracklet_id", row.get("obj_id")))
    return f"{shot_id}:{tracklet_id}"


def load_identity_map(path: Path) -> tuple[list[dict], dict[str, int], dict[str, str]]:
    identities = json.loads(path.read_text(encoding="utf-8"))
    gid_of: dict[str, int] = {}
    team_of: dict[str, str] = {}
    seen_gids: set[int] = set()
    for identity in identities:
        gid = int(identity["gid"])
        if gid <= 0 or gid in seen_gids:
            raise RuntimeError(f"identity gid must be unique and positive: {gid}")
        seen_gids.add(gid)
        team = identity.get("team") or "unknown"
        if team not in {"A", "B", "unknown"}:
            raise RuntimeError(f"identity gid {gid} has invalid team: {team!r}")
        for key in identity["members"]:
            if key in gid_of:
                raise RuntimeError(f"tracklet {key} appears in multiple identities")
            gid_of[key] = gid
            team_of[key] = team
    return identities, gid_of, team_of


def build_prefill(
    tracklets: list[dict],
    gid_of: dict[str, int],
    team_of: dict[str, str],
    windows: list[Window],
) -> tuple[list[dict], Counter[int], dict[int, dict]]:
    selected: list[dict] = []
    frequency: Counter[int] = Counter()
    thumb_source: dict[int, dict] = {}
    seen_box_keys: set[str] = set()
    for row in tracklets:
        key = tracklet_key_of(row)
        if key not in gid_of:
            raise RuntimeError(f"tracklet {key} has no identity mapping")
        gid = gid_of[key]
        frame_idx = frame_of(row)
        in_window = any(window.contains(frame_idx) for window in windows)
        score = float(row.get("score", 0.0))
        previous = thumb_source.get(gid)
        rank = (1 if in_window else 0, score)
        previous_rank = ((1 if any(w.contains(frame_of(previous)) for w in windows) else 0),
                         float(previous.get("score", 0.0))) if previous else (-1, -1.0)
        if rank > previous_rank:
            thumb_source[gid] = row
        if not in_window:
            continue
        x1, y1, x2, y2 = (int(round(float(row[name]))) for name in ("x1", "y1", "x2", "y2"))
        if x2 <= x1 or y2 <= y1:
            raise RuntimeError(f"degenerate tracklet box {key} frame {frame_idx}: {(x1, y1, x2, y2)}")
        box_key = f"t:{key}:{frame_idx}"
        if box_key in seen_box_keys:
            raise RuntimeError(f"duplicate tracklet row for box_key {box_key}")
        seen_box_keys.add(box_key)
        selected.append({
            "frame_idx": frame_idx,
            "box_key": box_key,
            "gid": gid,
            "tracklet_key": key,
            "x1": x1,
            "y1": y1,
            "x2": x2,
            "y2": y2,
            "score": score,
            # Identity-level team is the stable review default. Per-frame team
            # classification is noisy under overlap and remains audit evidence only.
            "team": team_of[key],
            "observed_team": row.get("team"),
            "source": "frozen_tracklet_prefill",
        })
        frequency[gid] += 1
    selected.sort(key=lambda row: (row["frame_idx"], row["gid"], row["box_key"]))
    return selected, frequency, thumb_source


def write_frames(video: Path, windows: list[Window], output: Path, jpeg_quality: int) -> int:
    output.mkdir(parents=True, exist_ok=True)
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise RuntimeError(f"cannot open video: {video}")
    written = 0
    try:
        for window in windows:
            if not cap.set(cv2.CAP_PROP_POS_FRAMES, window.start):
                raise RuntimeError(f"cannot seek video to frame {window.start}")
            for frame_idx in range(window.start, window.end + 1):
                ok, frame = cap.read()
                if not ok:
                    raise RuntimeError(f"cannot decode frame {frame_idx}")
                path = output / f"f{frame_idx:06d}.jpg"
                if not cv2.imwrite(str(path), frame, [cv2.IMWRITE_JPEG_QUALITY, jpeg_quality]):
                    raise RuntimeError(f"cannot write frame: {path}")
                written += 1
    finally:
        cap.release()
    return written


def write_thumbnails(
    video: Path,
    identities: list[dict],
    frequency: Counter[int],
    thumb_source: dict[int, dict],
    output: Path,
) -> list[dict]:
    output.mkdir(parents=True, exist_ok=True)
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise RuntimeError(f"cannot open video for thumbnails: {video}")
    rows: list[dict] = []
    try:
        for identity in sorted(identities, key=lambda item: int(item["gid"])):
            gid = int(identity["gid"])
            source = thumb_source.get(gid)
            if source is None:
                rows.append({"gid": gid, "label": identity["label"], "team": identity["team"],
                             "freq": int(frequency[gid]), "crop": None})
                continue
            frame_idx = frame_of(source)
            cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
            ok, frame = cap.read()
            if not ok:
                raise RuntimeError(f"cannot decode thumbnail source frame {frame_idx} for gid {gid}")
            height, width = frame.shape[:2]
            x1 = max(0, int(source["x1"])); y1 = max(0, int(source["y1"]))
            x2 = min(width, int(source["x2"])); y2 = min(height, int(source["y2"]))
            if x2 <= x1 or y2 <= y1:
                raise RuntimeError(f"invalid thumbnail crop for gid {gid} frame {frame_idx}")
            crop = frame[y1:y2, x1:x2]
            scale = min(1.0, 240.0 / max(crop.shape[:2]))
            if scale < 1.0:
                crop = cv2.resize(crop, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
            crop_name = f"g{gid}.jpg"
            if not cv2.imwrite(str(output / crop_name), crop, [cv2.IMWRITE_JPEG_QUALITY, 92]):
                raise RuntimeError(f"cannot write thumbnail gid {gid}")
            rows.append({
                "gid": gid,
                "label": identity["label"],
                "team": identity["team"],
                "freq": int(frequency[gid]),
                "crop": f"thumbs/{crop_name}",
                "source_frame_idx": frame_idx,
                "source_tracklet_key": tracklet_key_of(source),
            })
    finally:
        cap.release()
    return rows


def filter_detection_candidates(rows: list[dict], windows: list[Window]) -> list[dict]:
    selected = []
    for row in rows:
        frame_idx = int(row["frame_idx"])
        if not any(window.contains(frame_idx) for window in windows):
            continue
        if row.get("cls", "player") not in {"player", "referee", "person"}:
            continue
        selected.append({
            "frame_idx": frame_idx,
            "x1": int(round(float(row["x1"]))),
            "y1": int(round(float(row["y1"]))),
            "x2": int(round(float(row["x2"]))),
            "y2": int(round(float(row["y2"]))),
            "score": float(row.get("score", 0.0)),
            "cls": row.get("cls", "player"),
        })
    selected.sort(key=lambda row: (row["frame_idx"], -row["score"]))
    return selected


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--video", required=True, type=Path)
    parser.add_argument("--tracklets", required=True, type=Path)
    parser.add_argument("--identities", required=True, type=Path)
    parser.add_argument("--detections", type=Path)
    parser.add_argument("--window", required=True, action="append", type=parse_window,
                        help="inclusive START:END; may be repeated for disjoint windows")
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--jpeg-quality", type=int, default=95)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    windows = validate_windows(args.window)
    if not 1 <= args.jpeg_quality <= 100:
        raise ValueError("--jpeg-quality must be in [1, 100]")
    if args.output.exists() and any(args.output.iterdir()):
        raise RuntimeError(f"output directory is not empty: {args.output}")
    args.output.mkdir(parents=True, exist_ok=True)

    identities, gid_of, team_of = load_identity_map(args.identities)
    tracklets = load_jsonl(args.tracklets)
    prefill, frequency, thumb_source = build_prefill(tracklets, gid_of, team_of, windows)
    selected_frames = {frame for window in windows for frame in range(window.start, window.end + 1)}
    prefill_frames = {row["frame_idx"] for row in prefill}
    empty_prefill_frames = sorted(selected_frames - prefill_frames)

    frame_count = write_frames(args.video, windows, args.output / "frames", args.jpeg_quality)
    thumbs = write_thumbnails(args.video, identities, frequency, thumb_source, args.output / "thumbs")
    detections = filter_detection_candidates(load_jsonl(args.detections), windows) if args.detections else []

    files = {
        "prefill.json": prefill,
        "identities.json": identities,
        "det_candidates.json": detections,
        "gid_thumbs.json": thumbs,
        "gid_tags.json": {},
    }
    for name, payload in files.items():
        (args.output / name).write_text(
            json.dumps(payload, ensure_ascii=False, indent=1) + "\n",
            encoding="utf-8",
        )

    manifest = {
        "schema_version": 1,
        "windows": [window.to_json() for window in windows],
        "inputs": {
            "video": {"path": str(args.video), "sha256": sha256_file(args.video)},
            "tracklets": {"path": str(args.tracklets), "sha256": sha256_file(args.tracklets)},
            "identities": {"path": str(args.identities), "sha256": sha256_file(args.identities)},
            "detections": ({"path": str(args.detections), "sha256": sha256_file(args.detections)}
                           if args.detections else None),
        },
        "counts": {
            "frames": frame_count,
            "prefill_boxes": len(prefill),
            "prefill_gids": len(frequency),
            "identity_rows": len(identities),
            "detection_candidates": len(detections),
            "empty_prefill_frames": len(empty_prefill_frames),
        },
        "empty_prefill_frame_indices": empty_prefill_frames,
        "outputs": {
            name: sha256_file(args.output / name) for name in files
        } | {
            "frames_directory_sha256": sha256_directory_files(args.output / "frames"),
            "thumbs_directory_sha256": sha256_directory_files(args.output / "thumbs"),
        },
    }
    manifest_path = args.output / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({
        "output": str(args.output),
        "frames": frame_count,
        "prefill_boxes": len(prefill),
        "prefill_gids": len(frequency),
        "detection_candidates": len(detections),
        "empty_prefill_frames": len(empty_prefill_frames),
        "manifest_sha256": sha256_file(manifest_path),
    }, ensure_ascii=False), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
