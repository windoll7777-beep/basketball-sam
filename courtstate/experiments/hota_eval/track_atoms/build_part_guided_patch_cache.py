"""Build the part-guided patch cache (runs where frames live, i.e. bb198).

按 game spec 逐样本裁 10 个关键点锚定 patch(part_guided_patches.py),
存成单个 npz(uint8)+ index.jsonl(逐样本 game/component/team 标签)+
manifest(全部输入 sha256 绑定,fail-closed)。

train 模式:components 文件(gold-team 版 component_tracklets.jsonl,含
source_team)按 (frame_idx, bbox) join 出 identity_component_id;缺 join
或缺组件 id 失败关闭。eval 模式(--mode eval)不打组件标签(考场样本)。

spec JSON:{"games": [{"game_id":..., "samples":..., "pose":...,
"frames_dir":..., "components":...(train 必填)}]}
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import cv2
import numpy as np

from part_guided_patches import POSITIONS, crop_patches


class CacheBuildError(Exception):
    """输入缺失、绑定不符、join 失败或格式非法,失败关闭。"""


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
    try:
        text = path.read_text(encoding="utf-8")
    except OSError as exc:
        raise CacheBuildError(f"{description} is unreadable: {exc}") from exc
    rows = []
    for line in text.splitlines():
        if line.strip():
            row = json.loads(line)
            if not isinstance(row, dict):
                raise CacheBuildError(f"{description} rows must be JSON objects")
            rows.append(row)
    return rows


def _component_lookup(path: Path) -> dict[tuple, dict]:
    rows = _load_rows(path, "component tracklets")
    lookup: dict[tuple, dict] = {}
    for row in rows:
        key = (row.get("frame_idx"), row.get("x1"), row.get("y1"), row.get("x2"), row.get("y2"))
        if any(v is None for v in key):
            continue
        lookup[key] = row
    return lookup


def _fuzzy_component(
    lookup: dict[tuple, dict], frame_idx: int, bbox: list, tolerance: int = 2
) -> dict | None:
    """精确 join 失败时:同帧内 bbox 各坐标差 ≤tolerance 的唯一候选才采信。"""

    candidates = [
        row
        for (f, x1, y1, x2, y2), row in lookup.items()
        if f == frame_idx
        and abs(x1 - bbox[0]) <= tolerance
        and abs(y1 - bbox[1]) <= tolerance
        and abs(x2 - bbox[2]) <= tolerance
        and abs(y2 - bbox[3]) <= tolerance
    ]
    if len(candidates) != 1:
        return None
    return candidates[0]


def build_patch_cache(spec_path: Path, output: Path, size: int, mode: str) -> dict:
    if output.exists():
        raise FileExistsError(f"output already exists: {output}")
    if mode not in ("train", "eval"):
        raise CacheBuildError(f"unknown mode: {mode}")
    spec = json.loads(spec_path.read_text(encoding="utf-8"))
    games = spec.get("games")
    if not isinstance(games, list) or not games:
        raise CacheBuildError("spec has no games")

    index_rows: list[dict] = []
    dropped_samples: list[dict] = []
    unmatched_samples: list[str] = []
    fuzzy_matched = 0
    patch_blocks = []
    mask_blocks = []
    inputs_manifest = []
    for game in games:
        game_id = game.get("game_id")
        unmatched_before = len(unmatched_samples)
        if "obs_pose" in game:
            # 全量组件观测模式(extract_component_pose.py 产物):每行即一个
            # 观测,自带框/关键点/组件 id/队别,无需 samples+components join。
            obs_pose_path = Path(game.get("obs_pose", ""))
            frames_dir = Path(game.get("frames_dir", ""))
            if not obs_pose_path.is_file():
                raise CacheBuildError(f"obs_pose missing for {game_id}")
            if not frames_dir.is_dir():
                raise CacheBuildError(f"frames missing for {game_id}")
            if mode != "train":
                raise CacheBuildError("obs_pose mode is train-only")
            for obs in _load_rows(obs_pose_path, f"obs_pose {game_id}"):
                keypoints = (obs.get("pose") or {}).get("keypoints")
                bbox = obs.get("box")
                if not isinstance(keypoints, list) or not isinstance(bbox, list):
                    raise CacheBuildError(f"obs_pose row malformed for {game_id}")
                component_id = obs.get("identity_component_id")
                if not isinstance(component_id, str) or not component_id:
                    raise CacheBuildError(f"obs_pose row lacks component id: {game_id}")
                frame_path = frames_dir / f"f{int(obs['frame_idx']):06d}.jpg"
                image = cv2.imread(str(frame_path))
                if image is None:
                    raise CacheBuildError(f"frame unreadable: {frame_path}")
                patches, mask = crop_patches(image, keypoints, size)
                valid = int(mask.sum())
                if valid < 3:
                    dropped_samples.append(
                        {"sample_id": obs.get("sample_id"), "valid_positions": valid}
                    )
                    continue
                patch_blocks.append(patches)
                mask_blocks.append(mask)
                index_rows.append(
                    {
                        "frame_idx": obs["frame_idx"],
                        "game_id": game_id,
                        "identity_component_id": component_id,
                        "sample_id": obs.get("sample_id"),
                        "source_team": obs.get("source_team"),
                        "valid_positions": valid,
                    }
                )
            inputs_manifest.append(
                {"path": str(obs_pose_path), "sha256": sha256_file(obs_pose_path), "kind": "obs_pose", "game_id": game_id}
            )
            inputs_manifest.append(
                {"path": str(frames_dir), "kind": "frames_dir", "game_id": game_id}
            )
            continue
        samples_path = Path(game.get("samples", ""))
        pose_path = Path(game.get("pose", ""))
        frames_dir = Path(game.get("frames_dir", ""))
        for path, desc in (
            (samples_path, "samples"), (pose_path, "pose"), (frames_dir, "frames"),
        ):
            if not path.exists():
                raise CacheBuildError(f"{desc} missing for {game_id}: {path}")
        pose_by_sample = {}
        for row in _load_rows(pose_path, f"pose {game_id}"):
            sample_id = row.get("sample_id")
            keypoints = (row.get("pose") or {}).get("keypoints")
            if not isinstance(sample_id, str) or not isinstance(keypoints, list):
                raise CacheBuildError(f"pose row malformed for {game_id}")
            pose_by_sample[sample_id] = keypoints

        components = None
        if mode == "train":
            components_path = Path(game.get("components", ""))
            if not components_path.is_file():
                raise CacheBuildError(f"components missing for {game_id}")
            components = _component_lookup(components_path)
            inputs_manifest.append(
                {"path": str(components_path), "sha256": sha256_file(components_path), "kind": "components", "game_id": game_id}
            )

        samples = _load_rows(samples_path, f"samples {game_id}")
        for sample in samples:
            sample_id = sample.get("sample_id")
            bbox = sample.get("bbox")
            frame_idx = sample.get("frame_idx")
            if not isinstance(sample_id, str) or not isinstance(bbox, list):
                raise CacheBuildError(f"sample row malformed for {game_id}")
            keypoints = pose_by_sample.get(sample_id)
            if keypoints is None:
                raise CacheBuildError(f"no pose for sample: {sample_id}")
            frame_path = frames_dir / f"f{int(frame_idx):06d}.jpg"
            image = cv2.imread(str(frame_path))
            if image is None:
                raise CacheBuildError(f"frame unreadable: {frame_path}")
            patches, mask = crop_patches(image, keypoints, size)
            valid = int(mask.sum())
            if valid < 3:
                # 姿态失败/重度遮挡帧(<3 个有效 patch):跳过留痕,
                # 不塞进缓存稀释梯度;缺 pose/帧/join 仍失败关闭。
                dropped_samples.append(
                    {"sample_id": sample_id, "valid_positions": valid}
                )
                continue
            row = {
                "frame_idx": frame_idx,
                "game_id": game_id,
                "sample_id": sample_id,
                "valid_positions": int(mask.sum()),
            }
            if mode == "train":
                key = (frame_idx, *[int(v) for v in bbox])
                component = components.get(key)
                if component is None:
                    component = _fuzzy_component(components, frame_idx, bbox)
                    if component is not None:
                        fuzzy_matched += 1
                if component is None:
                    # 框与组件表对不上(物化重取整超容差/多候选);留痕剔除,
                    # 超 1% 视为系统性错位,失败关闭。
                    unmatched_samples.append(sample_id)
                    continue
                component_id = component.get("identity_component_id")
                if not isinstance(component_id, str) or not component_id:
                    raise CacheBuildError(f"sample has no component id: {sample_id}")
                row["identity_component_id"] = component_id
                row["source_team"] = component.get("source_team")
            patch_blocks.append(patches)
            mask_blocks.append(mask)
            index_rows.append(row)
        if mode == "train":
            game_unmatched = len(unmatched_samples) - unmatched_before
            if game_unmatched > max(1, int(0.01 * len(samples))):
                raise CacheBuildError(
                    f"too many unmatched samples for {game_id}:"
                    f" {game_unmatched}/{len(samples)}"
                )
        for path, kind in ((samples_path, "samples"), (pose_path, "pose")):
            inputs_manifest.append(
                {"path": str(path), "sha256": sha256_file(path), "kind": kind, "game_id": game_id}
            )
        inputs_manifest.append(
            {"path": str(frames_dir), "kind": "frames_dir", "game_id": game_id}
        )

    patches_array = np.stack(patch_blocks)
    mask_array = np.stack(mask_blocks)
    output.mkdir(parents=True)
    npz_path = output / "patches.npz"
    np.savez(npz_path, patches=patches_array, mask=mask_array)
    index_path = output / "index.jsonl"
    with index_path.open("w", encoding="utf-8") as handle:
        for row in index_rows:
            handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
    manifest = {
        "cache_mode": "part_guided_patch_cache",
        "inputs": {"spec": {"path": str(spec_path), "sha256": sha256_file(spec_path)},
                   "files": inputs_manifest},
        "mode": mode,
        "outputs": {
            "index.jsonl": sha256_file(index_path),
            "patches.npz": sha256_file(npz_path),
        },
        "positions": POSITIONS,
        "schema_version": 1,
        "summary": {
            "dropped_low_visibility": len(dropped_samples),
            "games": len(games),
            "positions": len(POSITIONS),
            "samples": len(index_rows),
            "size": size,
            "fuzzy_matched": fuzzy_matched,
            "unmatched_component_samples": len(unmatched_samples),
            "valid_patch_ratio": round(float(mask_array.mean()), 4),
        },
        "dropped_samples": dropped_samples,
        "unmatched_samples": unmatched_samples,
    }
    write_json(output / "cache-manifest.json", manifest)
    return manifest


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--spec", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--size", type=int, default=36)
    parser.add_argument("--mode", choices=("train", "eval"), default="train")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        manifest = build_patch_cache(args.spec, args.output, args.size, args.mode)
    except (CacheBuildError, FileExistsError, FileNotFoundError, ValueError) as exc:
        print(str(exc), file=sys.stderr)
        return 2
    print(json.dumps(manifest["summary"], sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
