"""Build a blind whole-track integrity census for one frozen frame window.

Each public case is an image sequence for one raw track.  The reviewer only
answers whether the green box stays on the same person for the full sequence,
changes person, or is unobservable.  Raw track IDs, source frame numbers,
teams, detector outputs, and prior labels remain private.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import defaultdict
from pathlib import Path

import cv2

from detect_contiguous_track_drift import load_rows, tracklet_key_of
from detect_track_atom_boundaries import frame_of, resolve_frame, sha256_file

TEMPLATE_PATH = Path(__file__).with_name("track_integrity_review_template.html")
CANVAS_WIDTH = 720
CANVAS_HEIGHT = 540
JPEG_QUALITY = 92


def group_window_rows(
    rows: list[dict], frame_start: int, frame_end: int
) -> dict[str, list[dict]]:
    if frame_end < frame_start:
        raise ValueError("frame_end must be greater than or equal to frame_start")
    grouped: dict[str, list[dict]] = defaultdict(list)
    seen: set[tuple[str, int]] = set()
    for row in rows:
        frame_idx = frame_of(row)
        if frame_idx < frame_start or frame_idx > frame_end:
            continue
        tracklet_key = tracklet_key_of(row)
        identity = (tracklet_key, frame_idx)
        if identity in seen:
            raise ValueError(
                f"duplicate raw-track observation: {tracklet_key} frame {frame_idx}"
            )
        seen.add(identity)
        grouped[tracklet_key].append(row)
    for track_rows in grouped.values():
        track_rows.sort(key=frame_of)
    return dict(grouped)


def required_frame_fingerprint(
    grouped: dict[str, list[dict]], frames_dir: Path
) -> str:
    digest = hashlib.sha256()
    frame_indices = sorted(
        {frame_of(row) for track_rows in grouped.values() for row in track_rows}
    )
    for frame_idx in frame_indices:
        path = resolve_frame(frames_dir, frame_idx)
        if path is None:
            raise FileNotFoundError(f"no frame image for {frame_idx} in {frames_dir}")
        digest.update(f"{frame_idx}:".encode())
        digest.update(sha256_file(path).encode())
        digest.update(b"\0")
    return digest.hexdigest()


def package_binding(
    tracklets_path: Path,
    frames_fingerprint: str,
    frame_start: int,
    frame_end: int,
    min_observations: int,
) -> str:
    payload = {
        "tracklets_sha256": sha256_file(tracklets_path),
        "frames_sha256": frames_fingerprint,
        "frame_start": frame_start,
        "frame_end": frame_end,
        "min_observations": min_observations,
        "canvas": [CANVAS_WIDTH, CANVAS_HEIGHT],
        "jpeg_quality": JPEG_QUALITY,
        "template_sha256": sha256_file(TEMPLATE_PATH),
    }
    return hashlib.sha256(
        json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


def _crop_bounds(
    row: dict, image_width: int, image_height: int
) -> tuple[int, int, int, int]:
    x1, y1, x2, y2 = (
        int(round(float(row[key]))) for key in ("x1", "y1", "x2", "y2")
    )
    x1, x2 = max(0, x1), min(image_width, x2)
    y1, y2 = max(0, y1), min(image_height, y2)
    if x2 - x1 < 4 or y2 - y1 < 8:
        raise ValueError(f"invalid review box at frame {frame_of(row)}")

    box_width, box_height = x2 - x1, y2 - y1
    center_x, center_y = (x1 + x2) / 2.0, (y1 + y2) / 2.0
    crop_height = max(box_height * 1.55, box_width * 1.35)
    crop_width = crop_height * CANVAS_WIDTH / CANVAS_HEIGHT
    if crop_width < box_width * 2.4:
        crop_width = box_width * 2.4
        crop_height = crop_width * CANVAS_HEIGHT / CANVAS_WIDTH
    crop_width = min(float(image_width), crop_width)
    crop_height = min(float(image_height), crop_height)
    crop_x1 = min(max(0.0, center_x - crop_width / 2.0), image_width - crop_width)
    crop_y1 = min(max(0.0, center_y - crop_height / 2.0), image_height - crop_height)
    return (
        int(round(crop_x1)),
        int(round(crop_y1)),
        int(round(crop_x1 + crop_width)),
        int(round(crop_y1 + crop_height)),
    )


def write_observation_crop(
    image_path: Path,
    row: dict,
    output: Path,
    observation_order: int,
    observation_count: int,
    gap_before: bool,
) -> None:
    image = cv2.imread(str(image_path))
    if image is None:
        raise RuntimeError(f"cannot decode review frame {image_path}")
    image_height, image_width = image.shape[:2]
    crop_x1, crop_y1, crop_x2, crop_y2 = _crop_bounds(
        row, image_width, image_height
    )
    crop = image[crop_y1:crop_y2, crop_x1:crop_x2].copy()
    if crop.size == 0:
        raise RuntimeError(f"empty review crop at frame {frame_of(row)}")
    scale_x = CANVAS_WIDTH / crop.shape[1]
    scale_y = CANVAS_HEIGHT / crop.shape[0]
    crop = cv2.resize(crop, (CANVAS_WIDTH, CANVAS_HEIGHT), interpolation=cv2.INTER_CUBIC)

    x1, y1, x2, y2 = (float(row[key]) for key in ("x1", "y1", "x2", "y2"))
    box = (
        round((x1 - crop_x1) * scale_x),
        round((y1 - crop_y1) * scale_y),
        round((x2 - crop_x1) * scale_x),
        round((y2 - crop_y1) * scale_y),
    )
    cv2.rectangle(crop, box[:2], box[2:], (70, 240, 90), 4)
    cv2.putText(
        crop,
        f"OBS {observation_order}/{observation_count}",
        (16, 36),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.85,
        (0, 255, 255),
        2,
        cv2.LINE_AA,
    )
    if gap_before:
        cv2.putText(
            crop,
            "GAP BEFORE",
            (CANVAS_WIDTH - 210, 36),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.75,
            (0, 165, 255),
            2,
            cv2.LINE_AA,
        )
    output.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(output), crop, [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY]):
        raise RuntimeError(f"cannot write review crop {output}")


def evidence_tree_sha256(output: Path, paths: list[Path]) -> str:
    digest = hashlib.sha256()
    for path in sorted(paths, key=lambda item: item.as_posix()):
        digest.update(path.as_posix().encode())
        digest.update(b"\0")
        digest.update(sha256_file(output / path).encode())
        digest.update(b"\0")
    return digest.hexdigest()


def render_html(review_items: list[dict], binding: str) -> str:
    html = TEMPLATE_PATH.read_text(encoding="utf-8")
    replacements = {
        "__REVIEW_ITEMS_JSON__": json.dumps(
            review_items, ensure_ascii=False, separators=(",", ":")
        ).replace("</", "<\\/"),
        "__BINDING_JSON__": json.dumps(binding),
        "__NAMESPACE_JSON__": json.dumps(binding[:16]),
    }
    for marker, value in replacements.items():
        if marker not in html:
            raise RuntimeError(f"template missing placeholder {marker}")
        html = html.replace(marker, value)
    return html


def build_package(
    tracklets_path: Path,
    frames_dir: Path,
    output: Path,
    frame_start: int,
    frame_end: int,
    min_observations: int = 2,
) -> dict:
    if min_observations < 2:
        raise ValueError("min_observations must be at least 2")
    grouped = group_window_rows(load_rows(tracklets_path), frame_start, frame_end)
    eligible = {
        key: rows for key, rows in grouped.items() if len(rows) >= min_observations
    }
    if not eligible:
        raise ValueError("no raw tracks are eligible for integrity review")
    frames_fingerprint = required_frame_fingerprint(eligible, frames_dir)
    binding = package_binding(
        tracklets_path,
        frames_fingerprint,
        frame_start,
        frame_end,
        min_observations,
    )
    ordered = sorted(
        eligible.items(),
        key=lambda item: hashlib.sha256(
            f"{binding}\x1f{item[0]}".encode()
        ).hexdigest(),
    )
    output.mkdir(parents=True, exist_ok=True)

    review_items = []
    private_rows = []
    evidence_paths: list[Path] = []
    for review_order, (tracklet_key, rows) in enumerate(ordered, 1):
        review_id = "integrity-" + hashlib.sha256(
            f"{binding}\x1f{tracklet_key}".encode()
        ).hexdigest()[:16]
        public_evidence = []
        private_evidence = []
        previous_frame: int | None = None
        for observation_order, row in enumerate(rows, 1):
            frame_idx = frame_of(row)
            gap_before = (
                previous_frame is not None and frame_idx != previous_frame + 1
            )
            relative = (
                Path("sequences")
                / review_id
                / f"observation_{observation_order:04d}.jpg"
            )
            frame_path = resolve_frame(frames_dir, frame_idx)
            if frame_path is None:
                raise FileNotFoundError(
                    f"no frame image for {frame_idx} in {frames_dir}"
                )
            write_observation_crop(
                frame_path,
                row,
                output / relative,
                observation_order,
                len(rows),
                gap_before,
            )
            evidence_paths.append(relative)
            public_evidence.append(
                {
                    "order": observation_order,
                    "path": relative.as_posix(),
                    "gap_before": gap_before,
                }
            )
            private_evidence.append(
                {
                    "order": observation_order,
                    "source_frame_idx": frame_idx,
                    "source_box_key": row.get("box_key"),
                    "gap_before": gap_before,
                    "path": relative.as_posix(),
                    "sha256": sha256_file(output / relative),
                }
            )
            previous_frame = frame_idx
        review_items.append(
            {
                "review_id": review_id,
                "review_order": review_order,
                "evidence": public_evidence,
            }
        )
        private_rows.append(
            {
                "review_id": review_id,
                "review_order": review_order,
                "tracklet_key": tracklet_key,
                "observation_count": len(rows),
                "gap_count": sum(item["gap_before"] for item in public_evidence),
                "first_frame": frame_of(rows[0]),
                "last_frame": frame_of(rows[-1]),
                "evidence": private_evidence,
            }
        )

    review_items_path = output / "review_items.json"
    review_items_path.write_text(
        json.dumps(review_items, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    private_path = output / "private_manifest.jsonl"
    private_path.write_text(
        "".join(
            json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n"
            for row in private_rows
        ),
        encoding="utf-8",
    )
    html_path = output / "index.html"
    html_path.write_text(render_html(review_items, binding), encoding="utf-8")
    manifest = {
        "schema_version": 1,
        "advisory_only": True,
        "review_mode": "whole_raw_track_integrity_census",
        "purpose": "blind census of whether each raw track stays on one identity",
        "labels": ["pure_track", "impure_track", "uncertain"],
        "binding_sha256": binding,
        "frame_window": {"start": frame_start, "end": frame_end},
        "min_observations": min_observations,
        "raw_tracks_in_window": len(grouped),
        "review_cases": len(review_items),
        "excluded_short_tracks": len(grouped) - len(review_items),
        "single_review_gold_eligible": False,
        "inputs": {
            "tracklets": {
                "path": str(tracklets_path),
                "sha256": sha256_file(tracklets_path),
            },
            "frames_dir": str(frames_dir),
            "required_frames_sha256": frames_fingerprint,
            "review_template": {
                "path": str(TEMPLATE_PATH),
                "sha256": sha256_file(TEMPLATE_PATH),
            },
        },
        "render": {
            "canvas": [CANVAS_WIDTH, CANVAS_HEIGHT],
            "jpeg_quality": JPEG_QUALITY,
        },
        "outputs": {
            "index.html": sha256_file(html_path),
            "review_items.json": sha256_file(review_items_path),
            "private_manifest.jsonl": sha256_file(private_path),
            "evidence_tree_sha256": evidence_tree_sha256(output, evidence_paths),
        },
    }
    (output / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return manifest


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tracklets", required=True, type=Path)
    parser.add_argument("--frames-dir", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--frame-start", required=True, type=int)
    parser.add_argument("--frame-end", required=True, type=int)
    parser.add_argument("--min-observations", type=int, default=2)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    manifest = build_package(
        args.tracklets,
        args.frames_dir,
        args.output,
        args.frame_start,
        args.frame_end,
        args.min_observations,
    )
    print(
        f"wrote {manifest['review_cases']} whole-track integrity cases to {args.output}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
