"""Execute bounded SAM2 occlusion requests and render owner-review videos.

This GPU entry point keeps every output anonymous and advisory.  It deliberately
does not decide whether a propagated identity is correct; the review video is the
effect gate.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

from audit_automatic_identity_benchmark_readiness import _read_json, _read_jsonl, _reject_test10, sha256_file
from sam2_visible_seed_policy import deduplicate_visible_masks


def _write_json(path: Path, value: object) -> None:
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n")


def _binding_map(config: dict) -> dict[str, Path]:
    result = {}
    for row in config.get("videos") or []:
        game, path = str(row.get("game", "")), Path(str(row.get("path", ""))).expanduser().resolve()
        if not game or game in result or not path.is_file() or sha256_file(path) != row.get("sha256"):
            raise ValueError("invalid video binding")
        _reject_test10({"game": game, "path": str(path)}, "SAM2 executor video binding")
        result[game] = path
    return result


def _extract_frames(video: Path, start: int, count: int, output: Path) -> list[np.ndarray]:
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened() or not cap.set(cv2.CAP_PROP_POS_FRAMES, start):
        raise RuntimeError("cannot open or seek source video")
    frames = []
    try:
        for index in range(count):
            ok, frame = cap.read()
            if not ok:
                raise RuntimeError(f"cannot decode requested frame {start + index}")
            frames.append(frame)
            if not cv2.imwrite(str(output / f"{index:05d}.jpg"), frame, [cv2.IMWRITE_JPEG_QUALITY, 95]):
                raise RuntimeError("cannot write SAM2 input frame")
    finally:
        cap.release()
    return frames


def _pose_boxes(result: object, production_bbox: list[float]) -> list[tuple[np.ndarray, float]]:
    rows = []
    for index, box in enumerate(result.boxes.xyxy.cpu().numpy()):
        x1, y1, x2, y2 = map(float, box)
        intersection = max(0.0, min(x2, production_bbox[2]) - max(x1, production_bbox[0])) * max(0.0, min(y2, production_bbox[3]) - max(y1, production_bbox[1]))
        containment = intersection / max(1.0, (x2 - x1) * (y2 - y1))
        visible = int((result.keypoints.conf[index].cpu().numpy() >= 0.25).sum())
        if containment >= 0.35 and visible >= 4:
            rows.append((np.asarray([x1, y1, x2, y2], dtype=np.float32), float(result.boxes.conf[index].cpu())))
    return sorted(rows, key=lambda row: (float(row[0][0]), float(row[0][1])))


def _render_video(path: Path, frames: list[np.ndarray], masks: dict[tuple[int, int], np.ndarray], start_frame: int, game: str, object_count: int) -> None:
    colors = [(40, 220, 60), (220, 70, 220), (40, 190, 240), (240, 120, 30)]
    height, width = frames[0].shape[:2]
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 5, (width, height))
    if not writer.isOpened():
        raise RuntimeError("cannot create owner review video")
    try:
        for frame_index, source in enumerate(frames):
            image = source.copy()
            for object_id in range(1, object_count + 1):
                mask = masks[(frame_index, object_id)]
                color = colors[(object_id - 1) % len(colors)]
                layer = np.zeros_like(image); layer[:] = color
                image[mask] = cv2.addWeighted(image[mask], 0.5, layer[mask], 0.5, 0)
                contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                cv2.drawContours(image, contours, -1, color, 2)
                ys, xs = np.where(mask)
                if len(xs):
                    cv2.putText(image, f"P{object_id}", (int(xs.min()), max(25, int(ys.min()) - 5)), cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)
            cv2.putText(image, f"{game} frame {start_frame + frame_index}", (18, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 3)
            writer.write(image)
    finally:
        writer.release()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--requests", required=True, type=Path)
    parser.add_argument("--request-manifest", required=True, type=Path)
    parser.add_argument("--video-config", required=True, type=Path)
    parser.add_argument("--pose-model", required=True, type=Path)
    parser.add_argument("--sam2-config", default="sam2_hiera_b+.yaml")
    parser.add_argument("--sam2-checkpoint", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args(argv)
    try:
        if args.output.exists():
            raise ValueError("output already exists")
        _reject_test10(args.requests, "SAM2 executor requests")
        request_manifest = _read_json(args.request_manifest, "SAM2 request manifest")
        if (request_manifest.get("outputs") or {}).get("sam2_requests.jsonl") != sha256_file(args.requests):
            raise ValueError("request checksum mismatch")
        videos = _binding_map(_read_json(args.video_config, "SAM2 video config"))
        from ultralytics import YOLO
        import torch
        from sam2.build_sam import build_sam2, build_sam2_video_predictor
        from sam2.sam2_image_predictor import SAM2ImagePredictor
        pose = YOLO(str(args.pose_model))
        image_predictor = SAM2ImagePredictor(build_sam2(args.sam2_config, str(args.sam2_checkpoint), device=args.device))
        video_predictor = build_sam2_video_predictor(args.sam2_config, str(args.sam2_checkpoint), device=args.device)
        args.output.mkdir(parents=True)
        results = []
        for request in _read_jsonl(args.requests, "SAM2 requests"):
            candidate_id, game = str(request["candidate_id"]), str(request["game"])
            event_dir = args.output / candidate_id; frames_dir = event_dir / "frames"; frames_dir.mkdir(parents=True)
            before, after, target = int(request["frames_before"]), int(request["frames_after"]), int(request["target_frame"])
            frames = _extract_frames(videos[game], target - before, before + after + 1, frames_dir)
            result = pose.predict(frames[before], conf=0.10, verbose=False, device=0)[0]
            image_predictor.set_image(cv2.cvtColor(frames[before], cv2.COLOR_BGR2RGB))
            masks, scores = [], []
            for box, pose_score in _pose_boxes(result, request["production_bbox"]):
                candidates, sam_scores, _ = image_predictor.predict(box=box, multimask_output=True)
                best = int(np.argmax(sam_scores)); masks.append(candidates[best]); scores.append(float(sam_scores[best]) * pose_score)
            kept, rejected = deduplicate_visible_masks(masks, scores) if masks else ([], [])
            seeds = [masks[index] for index in kept]
            if len(seeds) < 2:
                results.append({"candidate_id": candidate_id, "game": game, "status": "unavailable", "reason": "insufficient_clean_visible_person_seeds", "seed_count": len(seeds), "rejected_seeds": rejected, "test10_opened": False})
                continue
            state = video_predictor.init_state(str(frames_dir), offload_video_to_cpu=True)
            video_predictor.reset_state(state)
            for object_id, mask in enumerate(seeds, 1):
                video_predictor.add_new_mask(state, before, object_id, mask)
            propagated = {}
            with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
                for frame_index, object_ids, logits in video_predictor.propagate_in_video(state, start_frame_idx=before, max_frame_num_to_track=after):
                    for index, object_id in enumerate(object_ids): propagated[(frame_index, int(object_id))] = (logits[index, 0] > 0).cpu().numpy()
                for frame_index, object_ids, logits in video_predictor.propagate_in_video(state, start_frame_idx=before, max_frame_num_to_track=before, reverse=True):
                    for index, object_id in enumerate(object_ids): propagated[(frame_index, int(object_id))] = (logits[index, 0] > 0).cpu().numpy()
            archive = event_dir / "masks.npz"
            np.savez_compressed(archive, **{f"f{f}_mask{o}": value for (f, o), value in propagated.items()})
            review = event_dir / "owner_review.mp4"
            _render_video(review, frames, propagated, target - before, game, len(seeds))
            results.append({"candidate_id": candidate_id, "game": game, "status": "pending_owner_video_review", "seed_count": len(seeds), "rejected_seeds": rejected, "mask_archive": str(archive), "owner_review_video": str(review), "identity_status": "unknown", "test10_opened": False})
        result_path = args.output / "results.jsonl"
        result_path.write_text("".join(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in results))
        _write_json(args.output / "manifest.json", {"schema_version": 1, "advisory_only": True, "identity_assignment_allowed": False, "production_change_allowed": False, "training_allowed": False, "test10_opened": False, "outputs": {"results.jsonl": sha256_file(result_path)}, "summary": {"requests": len(results), "pending_owner_video_review": sum(row["status"] == "pending_owner_video_review" for row in results), "unavailable": sum(row["status"] == "unavailable" for row in results)}})
        return 0
    except Exception as error:
        print(f"SAM2 occlusion executor failed closed: {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
