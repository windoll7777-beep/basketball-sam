# RF-DETR/BoT-SORT Smoke Result

Date: 2026-06-24 (updated)
Branch: `feat/rfdetr-bytetrack`

## Goal

Validate that the new `tracks_writer.py` output remains compatible with the existing SAM3 consumer contract in `sam3_tracker.py`, AND that a real basketball-fine-tuned RF-DETR runs end-to-end on the 198 GPU host.

## Status: ✅ Real model smoke PASSED (2026-06-24)

Run on `198` (RTX 3060 Ti 8GB, torch 2.5.1+cu121):

- Model: HF `koppolusameer/rfdetr-basketball-player-ball-referee-detection` (RF-DETR Nano, 120MB safetensors), classes `{0: ball, 1: player, 2: referee}`.
- Video: `Basketball_Project/input_video/testing.mp4` (698 frames @ 50fps), limited to 60 frames.
- Tracker: boxmot `BotSort` (frame_rate=50, with_reid=False).
- GPU temp steady 51-52°C, well under the 80C limit.
- Output: `runs/smoke_rfdetr_v2/tracks.jsonl`, 595 rows over 60 frames:
  - `player` 469
  - `referee` 112
  - `ball` 14
- Ball recall low (~23% of frames) — expected: this fine-tune reports low ball mAP; ball is only a few pixels.

Pulled back to local and verified with `sam3_tracker.load_tracks()`:

```
581 Det loaded (first run, no ball) → then 595 with ball alias fix
frames 0-59
score 0.353 - 0.928
player tracks: 10 (BoT-SORT IDs stable; players 2/3/4 tracked all 60 frames)
VALIDATION OK
```

## Command

```bash
# on 198
VISION_VIDEO=input_video/testing.mp4 \
VISION_MODEL=weights/rfdetr_basketball \
VISION_OUT_DIR=runs/smoke_rfdetr_v2 \
VISION_CONF=0.35 VISION_MAX_FRAMES=60 \
VISION_TEMP_LIMIT_C=75 VISION_GPU_TEMP_LIMIT_C=80 \
timeout 360 .venv/bin/python courtstate/consumers/rfdetr_botsort_run.py
```

## What this proves

1. RF-DETR basketball weights + CUDA work on 198 (no CPU fallback).
2. Full pipeline runs: detect → BoT-SORT → `tracks.jsonl` with temperature throttling + progress checkpoint.
3. `tracks.jsonl` is fully compatible with the SAM3 consumer (`sam3_tracker.load_tracks`, `by_track`, `filter_class`, `track_lifespan`).
4. BoT-SORT assigns stable player IDs across frames.

## Earlier blockers (resolved)

1. `Basketball_Project` `.pt` weights not in clone (Git LFS) → switched to HF RF-DETR weights instead.
2. `ultralytics` local install SSL timeout → moved everything to 198 where pip works.
3. 198 default torch was cu130 (driver 535 too old) → reinstalled torch 2.5.1+cu121.
4. boxmot 19 exposes `BotSort` at `boxmot.trackers`, not top-level → fixed import.
5. RF-DETR class name is `ball`, not `basketball` → added `BALL_ALIASES` set.

## Historical: schema-only smoke (pre-198)

Before 198 GPU access, validated schema round-trip only, with synthetic detections:

```text
video: 698 frames @ 50.0fps
wrote 2094 records, loaded 2094 via sam3_tracker.load_tracks, SCHEMA SMOKE: OK
```

Superseded by the real model smoke above.
