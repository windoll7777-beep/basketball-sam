"""Create fresh SAM2 masks from post-conflict tracker boxes and propagate both ways."""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
from pathlib import Path

import cv2
import numpy as np


def _reject_sealed(value: object) -> None:
    if "test" + "10" in str(value).lower():
        raise ValueError("sealed input rejected")


def _read_tracks(path: Path) -> dict[tuple[int, int], tuple[float, float, float, float]]:
    result = {}
    for line in path.read_text().splitlines():
        row = json.loads(line)
        key = (int(row["frame_idx"]), int(row["tracklet_id"]))
        if key in result:
            raise ValueError("duplicate tracker row at reseed frame")
        result[key] = tuple(float(row[name]) for name in ("x1", "y1", "x2", "y2"))
    return result


def _extract(video: Path, start: int, end: int, output: Path) -> list[np.ndarray]:
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened() or not cap.set(cv2.CAP_PROP_POS_FRAMES, start):
        raise RuntimeError("cannot seek source video")
    frames = []
    try:
        for local in range(end - start + 1):
            ok, frame = cap.read()
            if not ok or not cv2.imwrite(str(output / f"{local:05d}.jpg"), frame):
                raise RuntimeError(f"cannot extract frame {start + local}")
            frames.append(frame)
    finally:
        cap.release()
    return frames


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--requests", required=True, type=Path)
    parser.add_argument("--tracks", required=True, type=Path)
    parser.add_argument("--video", required=True, type=Path)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--config", default="sam2_hiera_b+.yaml")
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args(argv)
    try:
        _reject_sealed(vars(args))
        if args.output.exists():
            raise ValueError("output already exists")
        requests = json.loads(args.requests.read_text())
        tracks = _read_tracks(args.tracks)
        if not isinstance(requests, list) or not requests:
            raise ValueError("empty tracker-box reseed requests")
        import torch
        from sam2.build_sam import build_sam2, build_sam2_video_predictor
        from sam2.sam2_image_predictor import SAM2ImagePredictor

        image_predictor = SAM2ImagePredictor(build_sam2(args.config, str(args.checkpoint), device=args.device))
        video_predictor = build_sam2_video_predictor(args.config, str(args.checkpoint), device=args.device)
        args.output.mkdir(parents=True)
        results = []
        for request in requests:
            start, end, seed = (int(request[key]) for key in ("start_frame", "end_frame", "seed_frame"))
            objects = request["objects"]
            if not start <= seed <= end or end - start + 1 > 45 or not 1 <= len(objects) <= 10:
                raise ValueError("invalid tracker-box reseed request")
            batch = args.output / str(request["batch_id"])
            frames_dir = batch / "frames"; frames_dir.mkdir(parents=True)
            frames = _extract(args.video, start, end, frames_dir)
            local_seed = seed - start
            image_predictor.set_image(cv2.cvtColor(frames[local_seed], cv2.COLOR_BGR2RGB))
            fresh_masks = {}
            seed_rows = []
            for row in objects:
                object_id, tracklet_id = int(row["sam_object_id"]), int(row["expected_tracklet_id"])
                box = tracks.get((seed, tracklet_id))
                if box is None:
                    raise ValueError(f"missing expected tracker box {tracklet_id} at frame {seed}")
                masks, scores, _ = image_predictor.predict(
                    box=np.asarray(box, dtype=np.float32), multimask_output=True,
                )
                chosen = int(np.argmax(scores))
                fresh_masks[object_id] = masks[chosen]
                seed_rows.append({"sam_object_id": object_id, "expected_tracklet_id": tracklet_id, "box": box, "sam_score": float(scores[chosen])})
            state = video_predictor.init_state(str(frames_dir), offload_video_to_cpu=True)
            video_predictor.reset_state(state)
            for object_id, mask in fresh_masks.items():
                video_predictor.add_new_mask(state, local_seed, object_id, mask)
            propagated = {}
            started = time.perf_counter()
            with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
                for frame_idx, ids, logits in video_predictor.propagate_in_video(
                    state, start_frame_idx=local_seed, max_frame_num_to_track=end - seed,
                ):
                    for index, object_id in enumerate(ids):
                        propagated[(start + int(frame_idx), int(object_id))] = (logits[index, 0] > 0).cpu().numpy()
                if local_seed:
                    for frame_idx, ids, logits in video_predictor.propagate_in_video(
                        state, start_frame_idx=local_seed, max_frame_num_to_track=local_seed, reverse=True,
                    ):
                        for index, object_id in enumerate(ids):
                            propagated[(start + int(frame_idx), int(object_id))] = (logits[index, 0] > 0).cpu().numpy()
            np.savez_compressed(batch / "masks.npz", **{
                f"f{frame}_a{object_id}": mask for (frame, object_id), mask in propagated.items()
            })
            shutil.rmtree(frames_dir)
            results.append({**request, "seed_rows": seed_rows, "mask_rows": len(propagated), "gpu_seconds": time.perf_counter() - started, "status": "pending_owner_review"})
        (args.output / "manifest.json").write_text(json.dumps({
            "schema_version": 1,
            "seed_source": "post_conflict_expected_tracker_box",
            "advisory_only": True,
            "identity_assignment_allowed": False,
            "test10_opened": False,
            "results": results,
        }, ensure_ascii=False, indent=2) + "\n")
        return 0
    except Exception as error:
        print(f"tracker-box SAM2 reseed failed closed: {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
