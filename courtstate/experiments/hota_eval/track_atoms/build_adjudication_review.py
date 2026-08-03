"""Build a blind adjudication review package with pose-precise evidence.

Disagreement and double-uncertain questions from dual-review reconciliation
are re-rendered for the adjudicator: skeleton overlay, brightened torso quad,
dimmed background, dashed detector box, and a torso color chip.  The detector
box stays the observation unit of the data contract; the rendering is only a
display aid.  Neither reviewer label is embedded anywhere in the package.
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

import cv2
import numpy as np

from build_temporal_identity_benchmark import write_json, write_jsonl
from detect_track_atom_boundaries import load_jsonl, resolve_frame, sha256_file

SKELETON = (
    (0, 1), (0, 2), (1, 3), (2, 4), (3, 5), (4, 6),
    (5, 6), (5, 7), (7, 9), (6, 8), (8, 10),
    (5, 11), (6, 12), (11, 12),
    (11, 13), (13, 15), (12, 14), (14, 16),
)
TORSO_QUAD = (5, 6, 12, 11)  # left/right shoulder, right/left hip
DIM_FACTOR = 0.35

FAMILY_LABELS = {
    "boundary": ("same_identity", "different_identity", "uncertain"),
    "integrity": ("pure_track", "impure_track", "uncertain"),
}


def _box_iou(left: list[int], right: list[int]) -> float:
    inter_w = max(0, min(left[2], right[2]) - max(left[0], right[0]))
    inter_h = max(0, min(left[3], right[3]) - max(left[1], right[1]))
    inter = inter_w * inter_h
    area = (left[2] - left[0]) * (left[3] - left[1]) + (right[2] - right[0]) * (
        right[3] - right[1]
    ) - inter
    return inter / max(1.0, area)


def _frame_pose_index(
    pose_index: dict[tuple[int, int], dict]
) -> dict[int, list[dict]]:
    by_frame: dict[int, list[dict]] = {}
    for (obj_id, frame_idx), row in pose_index.items():
        by_frame.setdefault(frame_idx, []).append(row)
    return by_frame


def load_pose_index(pose_path: Path) -> dict[tuple[int, int], dict]:
    index = {}
    for row in load_jsonl(pose_path):
        index[(int(row["obj_id"]), int(row["frame_idx"]))] = row
    if not index:
        raise ValueError("pose ledger is empty")
    return index


def load_atom_obj_ids(tracklets_paths: list[Path]) -> dict[str, int]:
    """Map anonymized atom keys (integrity-root-*/purity-segment-*) to raw obj_id."""
    mapping = {}
    for path in tracklets_paths:
        for row in load_jsonl(path):
            obj_id = int(row["obj_id"])
            for key in (row.get("parent_track_atom_id"), row.get("track_atom_id")):
                if isinstance(key, str) and key:
                    previous = mapping.setdefault(key, obj_id)
                    if previous != obj_id:
                        raise ValueError(f"atom key {key} maps to two obj_ids")
    return mapping


def resolve_obj_id(tracklet_key: str, atom_obj_ids: dict[str, int]) -> int:
    if ":" in tracklet_key:
        return int(tracklet_key.rsplit(":", 1)[1])
    obj_id = atom_obj_ids.get(tracklet_key)
    if obj_id is None:
        raise ValueError(f"cannot resolve obj_id for {tracklet_key}")
    return obj_id


def _dashed_rectangle(image: np.ndarray, box: list[int], color: tuple[int, int, int]) -> None:
    x1, y1, x2, y2 = (int(v) for v in box)
    dash = 12
    for start in range(x1, x2, dash * 2):
        end = min(start + dash, x2)
        cv2.line(image, (start, y1), (end, y1), color, 2)
        cv2.line(image, (start, y2), (end, y2), color, 2)
    for start in range(y1, y2, dash * 2):
        end = min(start + dash, y2)
        cv2.line(image, (x1, start), (x1, end), color, 2)
        cv2.line(image, (x2, start), (x2, end), color, 2)


OVERLAY_COLORS = ((255, 0, 255), (255, 255, 0), (0, 255, 255), (180, 105, 255))
OVERLAP_IOU = 0.05


def _draw_skeleton(
    rendered: np.ndarray,
    keypoints: list[list[float]],
    color: tuple[int, int, int],
) -> None:
    quad = np.array([keypoints[index] for index in TORSO_QUAD], dtype=np.int32)
    for left, right in SKELETON:
        pt1 = tuple(int(v) for v in keypoints[left])
        pt2 = tuple(int(v) for v in keypoints[right])
        cv2.line(rendered, pt1, pt2, color, 3, cv2.LINE_AA)
    for x, y in keypoints:
        cv2.circle(rendered, (int(x), int(y)), 4, color, -1, cv2.LINE_AA)
    cv2.polylines(rendered, [quad], True, color, 1, cv2.LINE_AA)


def render_evidence(
    image: np.ndarray,
    *,
    box: list[int],
    keypoints: list[list[float]] | None,
    torso_color: list[float] | None,
    badge: str,
    extra_poses: list[dict] | None = None,
) -> np.ndarray:
    extras = [
        pose
        for pose in (extra_poses or [])
        if pose.get("keypoints") is not None
        and len(pose["keypoints"]) == 17
        and not any(
            point is None or any(coord is None for coord in point)
            for point in pose["keypoints"]
        )
    ]
    dimmed = (image.astype(np.float32) * DIM_FACTOR).astype(np.uint8)
    rendered = dimmed
    if keypoints is not None:
        if len(keypoints) != 17 or any(
            point is None or any(coord is None for coord in point)
            for point in keypoints
        ):
            raise ValueError("expected 17 non-null pose keypoints")
        if not extras:
            quad = np.array([keypoints[index] for index in TORSO_QUAD], dtype=np.int32)
            mask = np.zeros(image.shape[:2], dtype=np.uint8)
            cv2.fillConvexPoly(mask, quad, 255)
            rendered = np.where(mask[..., None] > 0, image, dimmed)
        _draw_skeleton(rendered, keypoints, (60, 220, 60))
    for index, pose in enumerate(extras):
        _draw_skeleton(
            rendered, pose["keypoints"], OVERLAY_COLORS[index % len(OVERLAY_COLORS)]
        )
    _dashed_rectangle(rendered, box, (255, 200, 0))

    chips = [(torso_color, (255, 255, 255))] if torso_color else []
    chips += [
        (pose.get("torso_color"), OVERLAY_COLORS[index % len(OVERLAY_COLORS)])
        for index, pose in enumerate(extras)
        if pose.get("torso_color")
    ]
    for index, chip in enumerate(chips):
        color, border = chip
        if not color or len(color) < 3:
            continue
        bgr = tuple(int(v) for v in color[:3])
        top = 34 + index * 46
        cv2.rectangle(rendered, (8, top), (48, top + 40), bgr, -1)
        cv2.rectangle(rendered, (8, top), (48, top + 40), border, 2)
    if extras:
        badge = f"OCCLx{len(extras) + (1 if keypoints else 0)} {badge}"
    cv2.putText(
        rendered, badge, (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 4
    )
    cv2.putText(
        rendered, badge, (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2
    )
    return rendered


def _question_rows(disagreement_dirs: list[tuple[str, Path]]) -> list[dict]:
    rows = []
    for family_dir, directory in disagreement_dirs:
        for line in (directory / "disagreements.jsonl").read_text().splitlines():
            if line.strip():
                row = json.loads(line)
                if row.get("first_label") == row.get("second_label"):
                    continue  # 双方一致的 uncertain 是终态,无需裁决
                rows.append({"family_dir": family_dir, **row})
    return rows


def build_adjudication_package(
    *,
    reconciliation_dirs: list[tuple[str, Path]],
    review_packages: Path,
    package_map: dict[str, str],
    package_families: dict[str, str],
    extra_questions: list[dict],
    pose_path: Path | None,
    atom_tracklets: list[Path],
    frames_dir: Path,
    template_path: Path,
    output: Path,
) -> dict:
    if output.exists():
        raise FileExistsError(f"output already exists: {output}")

    pose_index = load_pose_index(pose_path) if pose_path is not None else {}
    pose_by_frame = _frame_pose_index(pose_index)
    atom_obj_ids = load_atom_obj_ids(atom_tracklets)
    questions = _question_rows(reconciliation_dirs) + extra_questions
    if not questions:
        raise ValueError("no adjudication questions supplied")

    sequences_dir = output / "sequences"
    sequences_dir.mkdir(parents=True)
    public_items = []
    private_rows = []
    order = 0
    for question in questions:
        order += 1
        family_dir = question.get("family_dir")
        if family_dir:
            source_package = package_map[family_dir]
            family = package_families.get(family_dir) or (
                "integrity"
                if any(
                    token in source_package
                    for token in ("whole-track", "atom-purity", "localized")
                )
                else "boundary"
            )
            source_review_id = question["review_id"]
        else:
            source_package = question["source_package"]
            family = question["family"]
            source_review_id = question["review_id"]
        private = {
            json.loads(line)["review_id"]: json.loads(line)
            for line in (
                review_packages / source_package / "private_manifest.jsonl"
            ).read_text()
            .splitlines()
            if line.strip()
        }[source_review_id]

        obj_id = resolve_obj_id(str(private["tracklet_key"]), atom_obj_ids)
        review_id = f"adjudication-{order:02d}"
        item_dir = sequences_dir / review_id
        item_dir.mkdir()
        evidence = []
        for index, source in enumerate(private["evidence"], start=1):
            frame_idx = int(source["source_frame_idx"])
            pose_row = pose_index.get((obj_id, frame_idx))
            source_rel = source.get("path")
            source_image = (
                review_packages / source_package / source_rel
                if isinstance(source_rel, str) and source_rel
                else None
            )
            if pose_row is None:
                if source_image is None or not source_image.is_file():
                    raise ValueError(
                        f"no pose row for obj {obj_id} frame {frame_idx}"
                    )
                name = f"observation_{index:04d}.jpg"
                shutil.copyfile(source_image, item_dir / name)
                evidence.append(
                    {
                        "gap_before": bool(source.get("gap_before")),
                        "order": index,
                        "path": f"sequences/{review_id}/{name}",
                        "side": source.get("side"),
                    }
                )
                continue
            frame_path = resolve_frame(frames_dir, frame_idx)
            if frame_path is None:
                raise FileNotFoundError(f"no frame image for {frame_idx}")
            image = cv2.imread(str(frame_path))
            if image is None:
                raise RuntimeError(f"cannot decode frame {frame_path}")
            side = source.get("side")
            badge = f"OBS {index}/{len(private['evidence'])}"
            if side:
                badge = f"{side.upper()} {badge}"
            if source.get("gap_before"):
                badge = f"GAP> {badge}"
            keypoints = pose_row["pose"].get("keypoints")
            if keypoints is None or any(
                point is None or any(coord is None for coord in point)
                for point in keypoints
            ):
                keypoints = None
                badge = f"NO-POSE {badge}"
            extra_poses = []
            for other in pose_by_frame.get(frame_idx, []):
                if int(other["obj_id"]) == obj_id:
                    continue
                if _box_iou(pose_row["box"], other["box"]) > OVERLAP_IOU:
                    other_keypoints = other["pose"].get("keypoints")
                    if other_keypoints is None or any(
                        point is None or any(coord is None for coord in point)
                        for point in other_keypoints
                    ):
                        continue
                    extra_poses.append(
                        {
                            "keypoints": other_keypoints,
                            "torso_color": other["pose"].get("torso_color"),
                        }
                    )
            rendered = render_evidence(
                image,
                box=pose_row["box"],
                keypoints=keypoints,
                torso_color=pose_row["pose"].get("torso_color") if keypoints else None,
                badge=badge,
                extra_poses=extra_poses,
            )
            name = f"observation_{index:04d}.jpg"
            if not cv2.imwrite(str(item_dir / name), rendered):
                raise RuntimeError(f"cannot write evidence image {name}")
            evidence.append(
                {
                    "gap_before": bool(source.get("gap_before")),
                    "order": index,
                    "path": f"sequences/{review_id}/{name}",
                    "side": side,
                }
            )
        public_items.append(
            {
                "evidence": evidence,
                "family": family,
                "labels": list(FAMILY_LABELS[family]),
                "review_id": review_id,
                "review_order": order,
            }
        )
        private_rows.append(
            {
                "family": family,
                "obj_id": obj_id,
                "review_id": review_id,
                "review_order": order,
                "source_frames": [
                    int(row["source_frame_idx"]) for row in private["evidence"]
                ],
                "source_package": source_package,
                "source_review_id": source_review_id,
                "source_tracklet_key": private["tracklet_key"],
            }
        )

    items_path = output / "review_items.json"
    write_json(items_path, public_items)
    private_path = output / "private_manifest.jsonl"
    write_jsonl(private_path, private_rows)
    binding = sha256_file(items_path)
    template_bytes = template_path.read_bytes()
    page = (
        template_bytes.decode("utf-8")
        .replace("__ADJUDICATION_BINDING__", binding)
        .replace(
            "__ADJUDICATION_DATA__",
            json.dumps(public_items, ensure_ascii=False, sort_keys=True),
        )
    )
    page_path = output / "index.html"
    page_path.write_text(page, encoding="utf-8")
    manifest = {
        "advisory_only": True,
        "binding_sha256": binding,
        "inputs": {
            "pose": (
                {"path": str(pose_path), "sha256": sha256_file(pose_path)}
                if pose_path is not None
                else None
            ),
            "reconciliations": [
                {
                    "family": family,
                    "path": str(path),
                    "sha256": sha256_file(path / "disagreements.jsonl"),
                }
                for family, path in reconciliation_dirs
            ],
            "template": {
                "path": str(template_path),
                "sha256": sha256_file(template_path),
            },
        },
        "labels_by_family": {key: list(value) for key, value in FAMILY_LABELS.items()},
        "outputs": {
            "index.html": sha256_file(page_path),
            "private_manifest.jsonl": sha256_file(private_path),
            "review_items.json": sha256_file(items_path),
        },
        "provisional_single_review": False,
        "purpose": "blind adjudication of dual-review disagreements; no reviewer labels embedded",
        "review_cases": len(public_items),
        "schema_version": 1,
        "training_allowed": False,
    }
    write_json(output / "manifest.json", manifest)
    return manifest


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--reconciliation",
        required=True,
        action="append",
        metavar="FAMILY=DIR",
        help="reconciliation output dir tagged with its question family",
    )
    parser.add_argument("--review-packages", required=True, type=Path)
    parser.add_argument("--extra-questions", type=Path, default=None)
    parser.add_argument("--pose", type=Path, default=None)
    parser.add_argument("--atom-tracklets", required=True, type=Path, action="append")
    parser.add_argument("--frames-dir", required=True, type=Path)
    parser.add_argument("--template", required=True, type=Path)
    parser.add_argument(
        "--package-map",
        action="append",
        default=[],
        metavar="FAMILY=PACKAGE",
        help="override the default family-to-package mapping",
    )
    parser.add_argument("--output", required=True, type=Path)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        extra = (
            [
                {key: value for key, value in row.items()}
                for row in load_jsonl(args.extra_questions)
            ]
            if args.extra_questions
            else []
        )
        reconciliation_dirs = []
        for spec in args.reconciliation:
            family, separator, path = spec.partition("=")
            if not separator or not family:
                raise ValueError(f"--reconciliation must be FAMILY=DIR: {spec}")
            reconciliation_dirs.append((family, Path(path)))
        package_map = dict(PACKAGE_MAP)
        for spec in args.package_map:
            family, separator, package = spec.partition("=")
            if not separator or not family or not package:
                raise ValueError(f"--package-map must be FAMILY=PACKAGE: {spec}")
            package_map[family] = package
        manifest = build_adjudication_package(
            reconciliation_dirs=reconciliation_dirs,
            review_packages=args.review_packages,
            package_map=package_map,
            package_families=PACKAGE_FAMILIES,
            extra_questions=extra,
            pose_path=args.pose,
            atom_tracklets=args.atom_tracklets,
            frames_dir=args.frames_dir,
            template_path=args.template,
            output=args.output,
        )
    except (
        FileExistsError,
        FileNotFoundError,
        KeyError,
        RuntimeError,
        TypeError,
        ValueError,
        json.JSONDecodeError,
    ) as exc:
        print(str(exc), file=sys.stderr)
        return 2
    print(json.dumps({"review_cases": manifest["review_cases"]}, sort_keys=True))
    return 0


PACKAGE_MAP = {
    "candidate": "review-candidate-only-v2",
    "impure-boundary": "review-impure-boundary-v2",
    "terminal-adjacent": "review-terminal-adjacent-pkg-v1",
    "lineage-followup": "review-lineage-followup-pkg-v1",
    "whole-track": "review-whole-track-v1",
    "atom-purity-v1": "review-atom-purity-v1",
    "atom-purity-v2": "review-atom-purity-v2",
    "atom-purity-v3": "review-atom-purity-v3",
    "atom-purity-v4": "review-atom-purity-v4",
}

PACKAGE_FAMILIES = {
    "candidate": "boundary",
    "impure-boundary": "boundary",
    "terminal-adjacent": "boundary",
    "lineage-followup": "boundary",
    "whole-track": "integrity",
    "atom-purity-v1": "integrity",
    "atom-purity-v2": "integrity",
    "atom-purity-v3": "integrity",
    "atom-purity-v4": "integrity",
}


if __name__ == "__main__":
    raise SystemExit(main())
