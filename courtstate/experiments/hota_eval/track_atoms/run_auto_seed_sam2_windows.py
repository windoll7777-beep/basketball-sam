"""Generate SAM2 window archives from an automatic seed plan.

Runs on the remote GPU box (bb198). For each window in the seed plan: extract
the window's frames, prompt SAM2ImagePredictor with every seed box on the
window's seed frame, then propagate bidirectionally with the SAM2 video
predictor. Writes masks.npz (keys f{local}_a{anon_id}) and a manifest.json
byte-compatible with the boxonly-v2 window schema that run_hold_v18+ loaders
consume.

No silent CPU fallback: requires CUDA. Windows may exceed the 45-frame cap of
run_tracker_box_reseed_sam2.py — these windows run 86-96 frames.
"""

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


def _extract(video: Path, start: int, end: int, output: Path) -> list[np.ndarray]:
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened() or not cap.set(cv2.CAP_PROP_POS_FRAMES, start):
        raise RuntimeError("cannot seek source video")
    frames = []
    try:
        for _local in range(end - start + 1):
            ok, frame = cap.read()
            if not ok or not cv2.imwrite(str(output / f"{_local:05d}.jpg"), frame):
                raise RuntimeError(f"cannot extract frame {start + len(frames)}")
            frames.append(frame)
    finally:
        cap.release()
    return frames


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", required=True, type=Path)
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
        plan = json.loads(args.plan.read_text(encoding="utf-8"))
        if not isinstance(plan, dict) or not plan:
            raise ValueError("empty seed plan")
        import torch

        if args.device.startswith("cuda") and not torch.cuda.is_available():
            raise RuntimeError("cuda required; refusing silent cpu fallback")
        from sam2.build_sam import build_sam2, build_sam2_video_predictor
        from sam2.sam2_image_predictor import SAM2ImagePredictor

        image_predictor = SAM2ImagePredictor(build_sam2(args.config, str(args.checkpoint), device=args.device))
        video_predictor = build_sam2_video_predictor(args.config, str(args.checkpoint), device=args.device)
        args.output.mkdir(parents=True)
        summary = []
        for wid, window in plan.items():
            start, end, seed = int(window["start"]), int(window["end"]), int(window["seed_frame"])
            seeds = window["seeds"]
            if not start <= seed <= end or len(seeds) > 16:
                raise ValueError(f"invalid window {wid}")
            batch = args.output / wid
            frames_dir = batch / "frames"
            frames_dir.mkdir(parents=True)
            frames = _extract(args.video, start, end, frames_dir)
            local_seed = seed - start
            image_predictor.set_image(cv2.cvtColor(frames[local_seed], cv2.COLOR_BGR2RGB))
            fresh_masks = {}
            seed_rows = []
            for row in seeds:
                object_id = int(row["anon_id"])
                box = np.asarray(row["bbox"], dtype=np.float32)
                masks, scores, _ = image_predictor.predict(box=box, multimask_output=True)
                chosen = int(np.argmax(scores))
                fresh_masks[object_id] = masks[chosen]
                seed_rows.append(
                    {
                        "anon_id": object_id,
                        "bbox": [float(v) for v in row["bbox"]],
                        "sam_score": float(scores[chosen]),
                        "source_track": int(row.get("obj_id", -1)),
                    }
                )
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
            np.savez_compressed(
                batch / "masks.npz",
                **{f"f{frame - start}_a{object_id}": mask for (frame, object_id), mask in propagated.items()},
            )
            shutil.rmtree(frames_dir)
            (batch / "manifest.json").write_text(
                json.dumps(
                    {
                        "advisory_only": True,
                        "identity_assignment_allowed": False,
                        "physical_identity_claimed": False,
                        "test10_opened": False,
                        "start": start,
                        "end": end,
                        "seed_frame": seed,
                        "seeds": seed_rows,
                    },
                    indent=2,
                )
                + "\n",
                encoding="utf-8",
            )
            summary.append(
                {
                    "window": wid,
                    "objects": len(seeds),
                    "frames": end - start + 1,
                    "mask_rows": len(propagated),
                    "gpu_seconds": round(time.perf_counter() - started, 2),
                }
            )
        (args.output / "run_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(summary))
        return 0
    except Exception as error:
        print(f"auto-seed SAM2 window generation failed closed: {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
