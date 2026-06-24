# RF-DETR/BoT-SORT Smoke Result

Date: 2026-06-24
Branch: `feat/rfdetr-bytetrack`

## Goal

Validate that the new `tracks_writer.py` output remains compatible with the existing SAM3 consumer contract in `sam3_tracker.py`.

## Real model smoke status

Blocked before real model inference:

1. `Basketball_Project` reference clone did not include model weights.
   - `/tmp/refs/Basketball_Project/models/weights/` contains only `data.yaml`.
   - The real `last.pt` appears to require Git LFS or was omitted from the public clone.
2. `ultralytics` install failed due PyPI network/SSL timeout.

Attempted:

```bash
.venv/bin/python -m pip install ultralytics
```

Observed:

```text
SSLError(SSLEOFError(8, '[SSL: UNEXPECTED_EOF_WHILE_READING] EOF occurred in violation of protocol'))
```

## Schema smoke fallback

Because detector dependencies were unavailable, ran a dependency-light schema smoke using real video frames and synthetic detections.

Command:

```bash
.venv/bin/python /tmp/smoke_schema.py
```

Input video:

```text
/tmp/refs/Basketball_Project/input_video/testing.mp4
```

Output:

```text
video: 698 frames @ 50.0fps
wrote 2094 records to /tmp/smoke_schema/tracks.jsonl
loaded 2094 Det objects via sam3_tracker.load_tracks
frames: 698, avg dets/frame: 3.0
player tracks: 2
ball detections: 698
('player', 1): frames 0-697, count=698
SCHEMA SMOKE: OK
```

## What passed

- `tracks_writer.TrackRecord` writes the expected fields.
- `sam3_tracker.load_tracks()` reads the generated JSONL with no schema errors.
- `sam3_tracker.by_track()`, `filter_class()`, and `track_lifespan()` work on the generated tracks.
- Frame continuity and bbox sanity assertions passed.

## What remains

Real detector smoke still needs either:

1. A working model weight (`.pt`) for Basketball_Project or our own RF-DETR/RT-DETR model; and
2. Installed runtime deps (`ultralytics`, `boxmot`, or `rfdetr`).

Until then, the reproduction path is validated at the schema/consumer boundary, not at the detector accuracy boundary.
