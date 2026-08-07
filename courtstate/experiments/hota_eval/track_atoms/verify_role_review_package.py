"""Pre-annotation self-check for a role review package.

Before the owner annotates, this verifier confirms the package is internally
consistent and every crop is decodable and geometrically correct.  It does
**not** read any annotation — it only checks the builder's own outputs against
the frozen source frames.  A package that fails this gate must not be sent to
annotation: a mis-placed green box or a broken checksum would silently corrupt
the resulting Gold.

Checks per review item:

* the crop file exists, is decodable, and matches its recorded ``crop_sha256``;
* the crop's resized dimensions match the deterministic pad+resize geometry
  used by ``write_evidence_crop`` (target height 360, padded box);
* the source frame exists, is decodable, matches ``source_frame_sha256``, and
  actually contains the target bbox;
* public ``review_items`` and ``private_manifest`` are 1:1 by ``review_id``;
* no identity-anchoring field (game / raw / component / team value / frame /
  number / path) leaks into the public page.

The verifier never opens test10 and changes nothing on disk.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import cv2
import numpy as np

from detect_track_atom_boundaries import sha256_file

TARGET_HEIGHT = 360
PAD_X_FACTOR = 0.45
PAD_Y_FACTOR = 0.16
PAD_X_MIN = 20
PAD_Y_MIN = 14


class RoleReviewVerifyError(RuntimeError):
    """The package failed the pre-annotation self-check."""


def _read_json(path: Path, description: str) -> dict:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise RoleReviewVerifyError(f"{description} unreadable: {exc}") from exc
    if not isinstance(value, dict):
        raise RoleReviewVerifyError(f"{description} root must be a JSON object")
    return value


def _read_jsonl(path: Path, description: str) -> list[dict]:
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except OSError as exc:
        raise RoleReviewVerifyError(f"{description} unreadable: {exc}") from exc
    rows: list[dict] = []
    for line_number, line in enumerate(lines, 1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError as exc:
            raise RoleReviewVerifyError(
                f"{description} line {line_number} invalid JSON"
            ) from exc
        if not isinstance(row, dict):
            raise RoleReviewVerifyError(
                f"{description} line {line_number} not an object"
            )
        rows.append(row)
    return rows


def expected_crop_width(bbox: tuple[int, int, int, int], frame_shape: tuple[int, int]) -> int:
    """Reproduce ``write_evidence_crop``'s pad + resize to predict crop width.

    ``frame_shape`` is ``(height, width)``.  The builder pads the box, clips to
    the frame, resizes to ``TARGET_HEIGHT`` keeping aspect; we only need the
    resulting integer width to detect a geometry drift.
    """
    frame_h, frame_w = frame_shape
    x1, y1, x2, y2 = bbox
    width = x2 - x1
    height = y2 - y1
    pad_x = max(PAD_X_MIN, round(width * PAD_X_FACTOR))
    pad_y = max(PAD_Y_MIN, round(height * PAD_Y_FACTOR))
    crop_x1 = max(0, x1 - pad_x)
    crop_y1 = max(0, y1 - pad_y)
    crop_x2 = min(frame_w, x2 + pad_x)
    crop_y2 = min(frame_h, y2 + pad_y)
    crop_h = crop_y2 - crop_y1
    if crop_h <= 0:
        return 0
    scale = TARGET_HEIGHT / crop_h
    return max(1, round((crop_x2 - crop_x1) * scale))


def _bbox_inside_frame(bbox: tuple[int, int, int, int], frame_shape: tuple[int, int]) -> bool:
    frame_h, frame_w = frame_shape
    x1, y1, x2, y2 = bbox
    return 0 <= x1 < x2 <= frame_w and 0 <= y1 < y2 <= frame_h


def _decode(path: Path, description: str) -> np.ndarray:
    image = cv2.imread(str(path))
    if image is None:
        raise RoleReviewVerifyError(f"{description} is not decodable: {path}")
    return image


LEAK_PATTERNS = {
    "game": re.compile(r"test[3-9]"),
    "raw_track": re.compile(r'"\d+:\d+"'),
    "component": re.compile(r"gold-component"),
    "team_value": re.compile(r'"team":\s*"[AB]"'),
    "frame_idx": re.compile(r"frame_idx"),
    "source_path": re.compile(r"(outputs/|/Users/|\.jsonl)"),
    "number": re.compile(r"(jersey|digits)"),
}


def verify_package(package: Path) -> dict:
    manifest = _read_json(package / "manifest.json", "manifest")
    for flag in ("advisory_only", "gold_eligible", "test10_opened"):
        if manifest.get(flag) not in (True, False):
            raise RoleReviewVerifyError(f"manifest flag {flag} invalid")
    if manifest.get("test10_opened") is not False:
        raise RoleReviewVerifyError("sealed test10 was opened")
    if manifest.get("advisory_only") is not True:
        raise RoleReviewVerifyError("package must remain advisory_only")
    if manifest.get("competition") != "CBA":
        raise RoleReviewVerifyError("package competition must be CBA")

    # Verify declared output checksums.
    for name, expected in manifest.get("outputs", {}).items():
        path = package / name
        if not path.is_file():
            raise RoleReviewVerifyError(f"declared output missing: {name}")
        if sha256_file(path) != expected:
            raise RoleReviewVerifyError(f"declared output checksum mismatch: {name}")

    public_text = (package / "review_items.json").read_text(encoding="utf-8")
    leaks = {key: len(pat.findall(public_text)) for key, pat in LEAK_PATTERNS.items()}
    leaks = {key: count for key, count in leaks.items() if count}
    if leaks:
        raise RoleReviewVerifyError(f"public review items leak identity fields: {leaks}")

    try:
        public_items = json.loads(public_text)
    except json.JSONDecodeError as exc:
        raise RoleReviewVerifyError(f"review items invalid JSON: {exc}") from exc
    if not isinstance(public_items, list):
        raise RoleReviewVerifyError("review_items.json must be a list")

    private_rows = _read_jsonl(package / "private_manifest.jsonl", "private manifest")
    private_by_id = {str(row["review_id"]): row for row in private_rows}
    public_ids = {str(item["review_id"]) for item in public_items}
    if public_ids != set(private_by_id):
        raise RoleReviewVerifyError(
            "public review ids and private manifest are not 1:1"
        )

    checked = 0
    for item in public_items:
        review_id = str(item["review_id"])
        private = private_by_id[review_id]
        crop_path = package / item["public_evidence"]["crop_path"]
        if not crop_path.is_file():
            raise RoleReviewVerifyError(f"crop missing for {review_id}: {crop_path}")
        if sha256_file(crop_path) != private["crop_sha256"]:
            raise RoleReviewVerifyError(f"crop checksum mismatch: {review_id}")
        crop_img = _decode(crop_path, f"crop {review_id}")
        if crop_img.shape[0] != TARGET_HEIGHT:
            raise RoleReviewVerifyError(
                f"crop {review_id} height {crop_img.shape[0]} != {TARGET_HEIGHT}"
            )

        bbox = tuple(int(v) for v in private["bbox"])
        source_frame = Path(private["source_frame_path"])
        if not source_frame.is_file():
            raise RoleReviewVerifyError(f"source frame missing for {review_id}")
        if sha256_file(source_frame) != private["source_frame_sha256"]:
            raise RoleReviewVerifyError(f"source frame checksum mismatch: {review_id}")
        frame_img = _decode(source_frame, f"source frame {review_id}")
        if not _bbox_inside_frame(bbox, frame_img.shape[:2]):
            raise RoleReviewVerifyError(
                f"bbox {bbox} outside source frame for {review_id}"
            )
        expected_w = expected_crop_width(bbox, frame_img.shape[:2])
        actual_w = crop_img.shape[1]
        # Allow a 1px rounding tolerance from the builder's resize interpolation.
        if abs(expected_w - actual_w) > 1:
            raise RoleReviewVerifyError(
                f"crop {review_id} width {actual_w} != expected {expected_w} "
                f"(geometry drift)"
            )
        checked += 1

    result = {
        "schema_version": 1,
        "package": str(package),
        "competition": "CBA",
        "test10_opened": False,
        "review_cases": len(public_items),
        "crops_verified": checked,
        "annotation_ready": True,
        "leaks_detected": leaks or None,
        "checks": [
            "declared output checksums",
            "public/private 1:1 by review_id",
            "crop decodable + crop_sha256",
            "crop height == 360",
            "source frame exists + source_frame_sha256",
            "bbox inside source frame",
            "crop width matches pad+resize geometry",
            "public page leak scan",
        ],
    }
    return result


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--package", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=None)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    result = verify_package(args.package)
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(
            json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
    json.dump(result, sys.stdout, ensure_ascii=False, indent=2, sort_keys=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
