"""Run bounded multi-object SAM2 reseed batches from clean accepted masks."""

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


def _extract(video: Path, start: int, end: int, output: Path) -> None:
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened() or not cap.set(cv2.CAP_PROP_POS_FRAMES, start):
        raise RuntimeError("cannot seek source video")
    try:
        for local in range(end - start + 1):
            ok, frame = cap.read()
            if not ok or not cv2.imwrite(str(output / f"{local:05d}.jpg"), frame):
                raise RuntimeError(f"cannot extract frame {start + local}")
    finally:
        cap.release()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--requests", required=True, type=Path)
    parser.add_argument("--video", required=True, type=Path)
    parser.add_argument("--seed-manifest", required=True, type=Path)
    parser.add_argument("--seed-masks", required=True, type=Path)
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
        seed_manifest = json.loads(args.seed_manifest.read_text())
        if not isinstance(requests, list) or not requests:
            raise ValueError("empty reseed requests")
        from sam2.build_sam import build_sam2_video_predictor
        import torch

        predictor = build_sam2_video_predictor(args.config, str(args.checkpoint), device=args.device)
        seed_masks = np.load(args.seed_masks)
        args.output.mkdir(parents=True)
        results = []
        for request in requests:
            start, end, seed = (int(request[key]) for key in ("start_frame", "end_frame", "seed_frame"))
            object_ids = [int(value) for value in request["sam_object_ids"]]
            if not start <= seed <= end or end - start + 1 > 36 or len(object_ids) > 10:
                raise ValueError("invalid bounded reseed request")
            batch = args.output / str(request["batch_id"])
            frames = batch / "frames"; frames.mkdir(parents=True)
            _extract(args.video, start, end, frames)
            state = predictor.init_state(str(frames), offload_video_to_cpu=True)
            predictor.reset_state(state)
            local_seed = seed - start
            for object_id in object_ids:
                key = f"f{seed - int(seed_manifest['start'])}_a{object_id}"
                if key not in seed_masks or not seed_masks[key].any():
                    raise ValueError(f"missing clean seed mask for object {object_id}")
                predictor.add_new_mask(state, local_seed, object_id, seed_masks[key])
            propagated: dict[tuple[int, int], np.ndarray] = {}
            started = time.perf_counter()
            with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
                for frame_idx, ids, logits in predictor.propagate_in_video(
                    state, start_frame_idx=local_seed, max_frame_num_to_track=end - seed,
                ):
                    for index, object_id in enumerate(ids):
                        propagated[(start + int(frame_idx), int(object_id))] = (logits[index, 0] > 0).cpu().numpy()
                if local_seed:
                    for frame_idx, ids, logits in predictor.propagate_in_video(
                        state, start_frame_idx=local_seed, max_frame_num_to_track=local_seed, reverse=True,
                    ):
                        for index, object_id in enumerate(ids):
                            propagated[(start + int(frame_idx), int(object_id))] = (logits[index, 0] > 0).cpu().numpy()
            np.savez_compressed(
                batch / "masks.npz",
                **{f"f{frame}_a{object_id}": mask for (frame, object_id), mask in propagated.items()},
            )
            shutil.rmtree(frames)
            results.append({
                **request,
                "mask_rows": len(propagated),
                "gpu_seconds": time.perf_counter() - started,
                "status": "pending_owner_review",
            })
        (args.output / "manifest.json").write_text(json.dumps({
            "schema_version": 1,
            "advisory_only": True,
            "identity_assignment_allowed": False,
            "test10_opened": False,
            "results": results,
        }, ensure_ascii=False, indent=2) + "\n")
        return 0
    except Exception as error:
        print(f"batched SAM2 reseed failed closed: {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
