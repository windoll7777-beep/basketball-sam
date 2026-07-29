"""Build a blind, three-button review package for track-atom boundaries.

The reviewer sees only enlarged left/right frame sequences and answers
same_identity, different_identity, or uncertain.  Source labels, raw track
keys, frame numbers, detector scores, and first-review evidence remain in a
private manifest and are never embedded in the page.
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

TEMPLATE_PATH = Path(__file__).with_name("simple_review_template.html")
SOURCE_LABELS = {
    "same": "same_identity",
    "same_identity": "same_identity",
    "different": "different_identity",
    "different_identity": "different_identity",
    "uncertain": "uncertain",
}


def normalize_event(event: dict, source_ledger: Path) -> dict:
    tracklet_key = str(event["tracklet_key"])
    if "split_after_frame" in event:
        split = int(event["split_after_frame"])
        kind = "contiguous_boundary"
        left_anchor = int(event.get("left_stable_frame", split - 2))
        right_anchor = int(event.get("right_stable_frame", split + 3))
        event_key = f"{kind}|{tracklet_key}|{split}"
    elif "left_frame" in event and "right_frame" in event:
        kind = "gap_boundary"
        left_anchor = int(event["left_frame"])
        right_anchor = int(event["right_frame"])
        event_key = f"{kind}|{tracklet_key}|{left_anchor}|{right_anchor}"
    else:
        raise ValueError(
            f"boundary event has no supported frame anchors in {source_ledger}"
        )
    if right_anchor <= left_anchor:
        raise ValueError(
            f"boundary right anchor must follow left anchor in {source_ledger}"
        )

    raw_label = event.get("label")
    first_review_label = (
        None if raw_label is None else SOURCE_LABELS.get(str(raw_label))
    )
    if raw_label is not None and first_review_label is None:
        raise ValueError(f"unsupported source label {raw_label!r} in {source_ledger}")
    return {
        "event_key": event_key,
        "event_kind": kind,
        "tracklet_key": tracklet_key,
        "left_anchor": left_anchor,
        "right_anchor": right_anchor,
        "first_review_label": first_review_label,
        "source_event": event,
        "source_ledger": str(source_ledger),
    }


def load_review_events(
    paths: list[Path], *, candidate_only: bool = False
) -> list[dict]:
    by_key: dict[str, dict] = {}
    for path in paths:
        payload = json.loads(path.read_text(encoding="utf-8"))
        source_field = "events" if "events" in payload else "candidates"
        events = payload.get(source_field)
        if not isinstance(events, list):
            raise ValueError(f"ledger events/candidates must be an array: {path}")
        for raw_event in events:
            if candidate_only:
                marker = raw_event.get("boundary_candidate")
                if source_field == "events" and marker is None:
                    raise ValueError(
                        f"candidate-only events require boundary_candidate markers: {path}"
                    )
                if marker is False:
                    continue
            event = normalize_event(raw_event, path)
            previous = by_key.get(event["event_key"])
            if previous is not None:
                if previous["first_review_label"] != event["first_review_label"]:
                    raise ValueError(
                        f"conflicting source labels for {event['event_key']}"
                    )
                continue
            by_key[event["event_key"]] = event
    return sorted(
        by_key.values(),
        key=lambda row: (
            row["left_anchor"],
            row["right_anchor"],
            row["tracklet_key"],
            row["event_kind"],
        ),
    )


def group_track_rows(rows: list[dict]) -> dict[str, list[dict]]:
    grouped: dict[str, list[dict]] = defaultdict(list)
    seen: set[tuple[str, int]] = set()
    for row in rows:
        key = tracklet_key_of(row)
        frame_idx = frame_of(row)
        identity = (key, frame_idx)
        if identity in seen:
            raise ValueError(f"duplicate raw-track frame: {key} frame {frame_idx}")
        seen.add(identity)
        grouped[key].append(row)
    for track_rows in grouped.values():
        track_rows.sort(key=frame_of)
    return grouped


def select_context(
    event: dict, grouped: dict[str, list[dict]], count: int
) -> tuple[list[dict], list[dict]]:
    rows = grouped.get(event["tracklet_key"])
    if not rows:
        raise ValueError(
            f"review event references missing tracklet {event['tracklet_key']}"
        )
    left = [row for row in rows if frame_of(row) <= event["left_anchor"]][-count:]
    right = [row for row in rows if frame_of(row) >= event["right_anchor"]][:count]
    if not left or not right:
        raise ValueError(f"review event lacks two-sided evidence: {event['event_key']}")
    return left, right


def required_frame_fingerprint(
    contexts: list[tuple[list[dict], list[dict]]], frames_dir: Path
) -> str:
    digest = hashlib.sha256()
    frame_indices = sorted(
        {frame_of(row) for pair in contexts for side in pair for row in side}
    )
    for frame_idx in frame_indices:
        path = resolve_frame(frames_dir, frame_idx)
        if path is None:
            raise FileNotFoundError(f"no frame image for {frame_idx} in {frames_dir}")
        digest.update(f"{frame_idx}:".encode())
        digest.update(sha256_file(path).encode())
        digest.update(b"\0")
    return digest.hexdigest()


def binding_sha256(
    tracklets_path: Path,
    ledger_paths: list[Path],
    frames_fingerprint: str,
    context_frames: int,
) -> str:
    payload = {
        "tracklets_sha256": sha256_file(tracklets_path),
        "ledger_sha256": sorted(sha256_file(path) for path in ledger_paths),
        "frames_sha256": frames_fingerprint,
        "context_frames": context_frames,
        "template_sha256": sha256_file(TEMPLATE_PATH),
    }
    return hashlib.sha256(
        json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


def write_evidence_crop(
    image_path: Path, row: dict, output: Path, side: str, order: int
) -> None:
    image = cv2.imread(str(image_path))
    if image is None:
        raise RuntimeError(f"cannot decode review frame {image_path}")
    height, width = image.shape[:2]
    x1, y1, x2, y2 = (int(round(float(row[key]))) for key in ("x1", "y1", "x2", "y2"))
    if x2 <= x1 or y2 <= y1:
        raise ValueError(f"invalid review box at frame {frame_of(row)}")
    pad_x = max(20, round((x2 - x1) * 0.45))
    pad_y = max(14, round((y2 - y1) * 0.16))
    crop_x1, crop_y1 = max(0, x1 - pad_x), max(0, y1 - pad_y)
    crop_x2, crop_y2 = min(width, x2 + pad_x), min(height, y2 + pad_y)
    crop = image[crop_y1:crop_y2, crop_x1:crop_x2].copy()
    if crop.size == 0:
        raise RuntimeError(f"empty review crop at frame {frame_of(row)}")
    cv2.rectangle(
        crop,
        (x1 - crop_x1, y1 - crop_y1),
        (x2 - crop_x1, y2 - crop_y1),
        (70, 240, 90),
        3,
    )
    target_height = 360
    scale = target_height / crop.shape[0]
    crop = cv2.resize(
        crop,
        (max(1, round(crop.shape[1] * scale)), target_height),
        interpolation=cv2.INTER_CUBIC if scale > 1 else cv2.INTER_AREA,
    )
    cv2.putText(
        crop,
        f"{'L' if side == 'left' else 'R'}{order}",
        (10, 28),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (0, 255, 255),
        2,
        cv2.LINE_AA,
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(output), crop, [cv2.IMWRITE_JPEG_QUALITY, 95]):
        raise RuntimeError(f"cannot write review crop {output}")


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
    ledger_paths: list[Path],
    frames_dir: Path,
    output: Path,
    context_frames: int,
    candidate_only: bool = False,
) -> dict:
    if context_frames < 1:
        raise ValueError("context_frames must be positive")
    events = load_review_events(ledger_paths, candidate_only=candidate_only)
    grouped = group_track_rows(load_rows(tracklets_path))
    contexts = [select_context(event, grouped, context_frames) for event in events]
    frames_fingerprint = required_frame_fingerprint(contexts, frames_dir)
    binding = binding_sha256(
        tracklets_path, ledger_paths, frames_fingerprint, context_frames
    )
    output.mkdir(parents=True, exist_ok=True)

    review_items = []
    private_rows = []
    for review_order, (event, (left_rows, right_rows)) in enumerate(
        zip(events, contexts), 1
    ):
        review_id = (
            "atom-"
            + hashlib.sha256(f"{binding}\x1f{event['event_key']}".encode()).hexdigest()[
                :16
            ]
        )
        public_evidence = []
        private_evidence = []
        for side, rows in (("left", left_rows), ("right", right_rows)):
            for order, row in enumerate(rows, 1):
                relative = Path("crops") / review_id / f"{side}_{order:02d}.jpg"
                frame_path = resolve_frame(frames_dir, frame_of(row))
                if frame_path is None:
                    raise FileNotFoundError(
                        f"no frame image for {frame_of(row)} in {frames_dir}"
                    )
                write_evidence_crop(frame_path, row, output / relative, side, order)
                public_evidence.append(
                    {"side": side, "order": order, "path": relative.as_posix()}
                )
                private_evidence.append(
                    {
                        "side": side,
                        "order": order,
                        "source_frame_idx": frame_of(row),
                        "source_box_key": row.get("box_key"),
                        "path": relative.as_posix(),
                        "sha256": sha256_file(output / relative),
                    }
                )
        review_items.append(
            {
                "review_id": review_id,
                "review_order": review_order,
                "evidence": public_evidence,
            }
        )
        private_rows.append(
            {
                **event,
                "review_id": review_id,
                "review_order": review_order,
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
        "purpose": "blind review of track-atom identity boundaries",
        "labels": ["same_identity", "different_identity", "uncertain"],
        "binding_sha256": binding,
        "context_frames_per_side": context_frames,
        "candidate_only": candidate_only,
        "review_cases": len(review_items),
        "inputs": {
            "tracklets": {
                "path": str(tracklets_path),
                "sha256": sha256_file(tracklets_path),
            },
            "ledgers": [
                {"path": str(path), "sha256": sha256_file(path)}
                for path in ledger_paths
            ],
            "frames_dir": str(frames_dir),
            "required_frames_sha256": frames_fingerprint,
            "review_template": {
                "path": str(TEMPLATE_PATH),
                "sha256": sha256_file(TEMPLATE_PATH),
            },
        },
        "outputs": {
            "index.html": sha256_file(html_path),
            "review_items.json": sha256_file(review_items_path),
            "private_manifest.jsonl": sha256_file(private_path),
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
    parser.add_argument("--ledger", required=True, type=Path, action="append")
    parser.add_argument("--frames-dir", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--context-frames", type=int, default=4)
    parser.add_argument(
        "--candidate-only",
        action="store_true",
        help="include only detector candidates and require event candidate markers",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    manifest = build_package(
        args.tracklets,
        args.ledger,
        args.frames_dir,
        args.output,
        args.context_frames,
        args.candidate_only,
    )
    print(
        f"wrote {manifest['review_cases']} blind three-button cases to {args.output}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
