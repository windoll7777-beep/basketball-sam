"""Extract yolov8m-pose keypoints for ALL gold component observations (bb198 GPU).

v1 教训:除 test3 外各场只有 benchmark 物化样本有姿态,全量组件观测
(component_tracklets.jsonl 里每个 identity_component_id 非空的观测)没有。
本脚本对每个需要的帧跑一次整帧 yolov8m-pose,按 IoU≥0.15 匹配到观测框
(小目标走 crop 放大兜底),输出逐观测 pose.jsonl,供
build_part_guided_patch_cache.py 的 obs_pose 模式使用。

GPU 门:无 CUDA 拒绝运行(不允许 CPU fallback);帧文件逐 sha256 记录。
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import defaultdict
from pathlib import Path

import cv2

from extract_boundary_endpoint_kpr import nvidia_smi_gate

HOTA_EVAL_DIR = Path(__file__).resolve().parent.parent
if str(HOTA_EVAL_DIR) not in sys.path:
    sys.path.insert(0, str(HOTA_EVAL_DIR))
from pose_feature_extract import (  # noqa: E402
    best_pose_match,
    extract_features,
    pose_for_frame,
    small_target_kpts,
)


class PoseError(Exception):
    """输入缺失、格式非法或 GPU 门不过,失败关闭。"""


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_json(path: Path, payload: object) -> None:
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def _load_rows(path: Path, description: str) -> list[dict]:
    if not path.is_file():
        raise PoseError(f"{description} is missing: {path}")
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            row = json.loads(line)
            if not isinstance(row, dict):
                raise PoseError(f"{description} rows must be JSON objects")
            rows.append(row)
    return rows


def extract_component_pose(
    components_path: Path,
    frames_dir: Path,
    model_path: Path,
    output_dir: Path,
    game_id: str,
    device: str,
    iou_threshold: float,
    small_edge: int,
) -> dict:
    if output_dir.exists():
        raise FileExistsError(f"output already exists: {output_dir}")
    if not model_path.is_file():
        raise PoseError(f"pose model missing: {model_path}")
    if not frames_dir.is_dir():
        raise PoseError(f"frames dir missing: {frames_dir}")
    rows = _load_rows(components_path, "component tracklets")
    observations = []
    seen_keys = set()
    for row in rows:
        component_id = row.get("identity_component_id")
        if not component_id:
            continue
        bbox = [row.get("x1"), row.get("y1"), row.get("x2"), row.get("y2")]
        if any(v is None for v in bbox) or row.get("frame_idx") is None:
            raise PoseError(f"component observation malformed: {row.get('track_atom_id')}")
        key = (int(row["frame_idx"]), int(row["obj_id"]))
        if key in seen_keys:
            raise PoseError(f"duplicate frame/object observation: {key}")
        seen_keys.add(key)
        observations.append(
            {
                "bbox": [int(v) for v in bbox],
                "frame_idx": int(row["frame_idx"]),
                "identity_component_id": component_id,
                "obj_id": int(row["obj_id"]),
                "obs_id": f"{game_id}::comp-obs-{int(row['frame_idx']):06d}-{int(row['obj_id'])}",
                "source_team": row.get("source_team"),
            }
        )
    if not observations:
        raise PoseError(f"no eligible component observations: {components_path}")

    nvidia_smi_gate()
    import torch
    from ultralytics import YOLO

    if not torch.cuda.is_available():
        raise PoseError("CUDA is unavailable; CPU fallback is forbidden for pose")
    torch.set_num_threads(2)
    if float((torch.ones(1, device="cuda") * 2).item()) != 2.0:
        raise PoseError("CUDA tensor probe failed")
    model = YOLO(str(model_path))

    by_frame: dict[int, list[dict]] = defaultdict(list)
    for obs in observations:
        by_frame[obs["frame_idx"]].append(obs)

    records = []
    frame_shas = {}
    full_hits = small_hits = missing = 0
    for index, (frame_idx, frame_obs) in enumerate(sorted(by_frame.items()), 1):
        frame_path = frames_dir / f"f{frame_idx:06d}.jpg"
        if not frame_path.is_file():
            raise PoseError(f"component frame missing: {frame_path}")
        frame_shas[frame_idx] = sha256_file(frame_path)
        frame = cv2.imread(str(frame_path))
        if frame is None:
            raise PoseError(f"cannot decode frame: {frame_path}")
        pose_boxes, pose_keypoints = pose_for_frame(model, frame, device)
        for obs in sorted(frame_obs, key=lambda row: row["obs_id"]):
            bbox = tuple(obs["bbox"])
            keypoints = best_pose_match(bbox, pose_boxes, pose_keypoints, iou_threshold)
            source = "full"
            if keypoints is None and small_edge > 0:
                width, height = bbox[2] - bbox[0], bbox[3] - bbox[1]
                if min(width, height) < small_edge:
                    keypoints, _ = small_target_kpts(model, frame, bbox, device)
                    source = "small" if keypoints is not None else "missing"
            if keypoints is None:
                source = "missing"
                missing += 1
            elif source == "small":
                small_hits += 1
            else:
                full_hits += 1
            records.append(
                {
                    "box": obs["bbox"],
                    "frame_idx": obs["frame_idx"],
                    "identity_component_id": obs["identity_component_id"],
                    "obj_id": obs["obj_id"],
                    "pose": extract_features(keypoints),
                    "pose_source": source,
                    "sample_id": obs["obs_id"],
                    "source_team": obs["source_team"],
                }
            )
        if index % 20 == 0:
            print(f"frames {index}/{len(by_frame)} written={len(records)}", flush=True)

    records.sort(key=lambda row: row["sample_id"])
    output_dir.mkdir(parents=True)
    pose_path = output_dir / "pose.jsonl"
    pose_path.write_text(
        "".join(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n" for r in records),
        encoding="utf-8",
    )
    manifest = {
        "extract_mode": "component_observation_pose",
        "game_id": game_id,
        "inputs": {
            "components": {
                "path": str(components_path),
                "sha256": sha256_file(components_path),
            },
            "frames_dir": str(frames_dir),
            "model": {"path": str(model_path), "sha256": sha256_file(model_path)},
        },
        "outputs": {"pose.jsonl": sha256_file(pose_path)},
        "schema_version": 1,
        "summary": {
            "full_pose_hits": full_hits,
            "observations": len(records),
            "pose_missing": missing,
            "small_pose_hits": small_hits,
            "unique_frames": len(by_frame),
        },
    }
    write_json(output_dir / "pose-manifest.json", manifest)
    return manifest


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--components", required=True, type=Path)
    parser.add_argument("--frames-dir", required=True, type=Path)
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--game-id", required=True)
    parser.add_argument("--device", default="0")
    parser.add_argument("--iou-threshold", type=float, default=0.15)
    parser.add_argument("--small-edge", type=int, default=120)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        manifest = extract_component_pose(
            args.components,
            args.frames_dir,
            args.model,
            args.output,
            args.game_id,
            args.device,
            args.iou_threshold,
            args.small_edge,
        )
    except (PoseError, FileExistsError, FileNotFoundError, ValueError) as exc:
        print(str(exc), file=sys.stderr)
        return 2
    print(json.dumps(manifest["summary"], sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
