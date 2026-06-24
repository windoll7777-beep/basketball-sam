# Prior-Art Reproduction Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Preserve the mature GitHub prior-art lessons and reproduce the smallest working RF-DETR/BoT-SORT-style tracking path that writes the existing `tracks.jsonl` schema.

**Architecture:** Keep external repos in `/tmp/refs` as disposable read-only references. Permanently save only our distilled notes and minimal source code. Build one runnable consumer that detects → tracks → writes `tracks.jsonl`, then verify it with existing `sam3_tracker.load_tracks()`.

**Tech Stack:** Python 3.12, OpenCV, NumPy, optional `ultralytics`, optional `boxmot`, existing `courtstate/consumers/sam3_tracker.py` schema.

---

## File Structure

- Create: `docs/refs/basketball-project-prior-art.md`
  - Permanent distilled notes from `Aliayman38/Basketball_Project`.
  - No vendored external code, no copied weights/videos.

- Create: `courtstate/consumers/tracks_writer.py`
  - Tiny shared writer for the existing tracks schema.
  - Keeps RF-DETR/YOLO/BoT-SORT code from duplicating JSONL formatting.

- Create: `courtstate/consumers/rfdetr_botsort_run.py`
  - Runnable reproduction script.
  - Starts with a dependency-light path: supports Ultralytics YOLO/RT-DETR today; RF-DETR hook is explicit and fails with a clear install message until dependency is installed.
  - Writes `tracks.jsonl` compatible with `sam3_tracker.py`.

- Create: `courtstate/consumers/test_tracks_writer.py`
  - Minimal assert-based self-check, no pytest required.

---

## Task 1: Permanent prior-art notes

**Files:**
- Create: `docs/refs/basketball-project-prior-art.md`

- [ ] **Step 1: Write the distilled reference doc**

Create `docs/refs/basketball-project-prior-art.md` with:

```markdown
# Basketball_Project Prior-Art Notes

Source: https://github.com/Aliayman38/Basketball_Project
Read from: /tmp/refs/Basketball_Project
Date: 2026-06-24

## Pipeline

```text
video
→ detection: YOLOv26n or RT-DETR-L
→ tracking: BoT-SORT / OC-SORT + optional OSNet ReID
→ team classification: CLIP + K-Means++ + HSV fallback + temporal voting
→ analytics: shot, possession, speed, distance
→ court: YOLO-pose keypoints → homography → top-down court
```

## Code lessons to copy

1. Detection wrapper selects RT-DETR if filename contains `rtdetr`; else YOLO.
2. Ball detections do not go into BoT-SORT; ball is tracked/interpolated separately.
3. ID manager caps active IDs: players=10, referees=4, net=2.
4. Team crop uses torso band: y=40%..75% of player bbox, x-margin=10%.
5. CLIP threshold is 0.6; low-confidence team reads fall back to HSV/KMeans.
6. Team assignment uses temporal majority vote and locks after enough stable reads.
7. Court module is independent: keypoints → homography, then tracks centers project to feet.

## What basketball-sam will reuse

- Directory boundaries: detection/tracking/team_clustering/analytics.
- BoT-SORT first, ByteTrack only if dependencies are painful.
- Same `tracks.jsonl` contract already consumed by `courtstate/consumers/sam3_tracker.py`.

## What basketball-sam will not reuse yet

- Flask dashboard.
- Shot detection.
- OCR/jersey number recognition.
- Full CLIP team classification.
```
```

- [ ] **Step 2: Verify doc exists**

Run:

```bash
test -s docs/refs/basketball-project-prior-art.md && echo OK
```

Expected:

```text
OK
```

- [ ] **Step 3: Commit**

```bash
git add docs/refs/basketball-project-prior-art.md
git commit -m "docs: preserve Basketball_Project prior-art notes"
```

---

## Task 2: Shared `tracks.jsonl` writer

**Files:**
- Create: `courtstate/consumers/tracks_writer.py`
- Create: `courtstate/consumers/test_tracks_writer.py`

- [ ] **Step 1: Write failing self-check**

Create `courtstate/consumers/test_tracks_writer.py`:

```python
from pathlib import Path
from tempfile import TemporaryDirectory

from tracks_writer import TrackRecord, write_track_record
from sam3_tracker import load_tracks


def test_write_track_record_is_sam3_compatible() -> None:
    with TemporaryDirectory() as td:
        path = Path(td) / "tracks.jsonl"
        with path.open("w") as f:
            write_track_record(
                f,
                TrackRecord(
                    frame_idx=3,
                    obj_id=7,
                    cls="player",
                    x1=10,
                    y1=20,
                    x2=30,
                    y2=60,
                    score=0.9,
                ),
            )

        dets = load_tracks(path)
        assert len(dets) == 1
        assert dets[0].frame_idx == 3
        assert dets[0].obj_id == 7
        assert dets[0].cls == "player"
        assert dets[0].cx == 20.0
        assert dets[0].cy == 40.0
        assert dets[0].area == 800
        assert dets[0].score == 0.9


if __name__ == "__main__":
    test_write_track_record_is_sam3_compatible()
    print("OK")
```

- [ ] **Step 2: Run self-check to verify failure**

Run:

```bash
cd courtstate/consumers
python test_tracks_writer.py
```

Expected failure:

```text
ModuleNotFoundError: No module named 'tracks_writer'
```

- [ ] **Step 3: Implement writer**

Create `courtstate/consumers/tracks_writer.py`:

```python
from __future__ import annotations

import json
from dataclasses import dataclass
from typing import TextIO


@dataclass(frozen=True)
class TrackRecord:
    frame_idx: int
    obj_id: int
    cls: str
    x1: int
    y1: int
    x2: int
    y2: int
    score: float

    @property
    def cx(self) -> float:
        return (self.x1 + self.x2) / 2

    @property
    def cy(self) -> float:
        return (self.y1 + self.y2) / 2

    @property
    def area(self) -> int:
        return max(0, self.x2 - self.x1) * max(0, self.y2 - self.y1)

    def to_json(self) -> dict:
        return {
            "frame_idx": int(self.frame_idx),
            "obj_id": int(self.obj_id),
            "cls": self.cls,
            "cx": float(self.cx),
            "cy": float(self.cy),
            "x1": int(self.x1),
            "y1": int(self.y1),
            "x2": int(self.x2),
            "y2": int(self.y2),
            "area": int(self.area),
            "score": float(self.score),
        }


def write_track_record(f: TextIO, rec: TrackRecord) -> None:
    f.write(json.dumps(rec.to_json(), ensure_ascii=False) + "\n")
```

- [ ] **Step 4: Run self-check to verify pass**

Run:

```bash
cd courtstate/consumers
python test_tracks_writer.py
```

Expected:

```text
OK
```

- [ ] **Step 5: Commit**

```bash
git add courtstate/consumers/tracks_writer.py courtstate/consumers/test_tracks_writer.py
git commit -m "feat: add SAM3-compatible tracks writer"
```

---

## Task 3: Minimal detection/tracking reproduction script

**Files:**
- Create: `courtstate/consumers/rfdetr_botsort_run.py`

- [ ] **Step 1: Write minimal script with clear dependency gates**

Create `courtstate/consumers/rfdetr_botsort_run.py` as a single-file runner with these behaviors:

- Env vars: `VISION_VIDEO`, `VISION_MODEL`, `VISION_OUT_DIR`, `VISION_CONF`.
- Detect using Ultralytics YOLO/RT-DETR first.
- Reserve RF-DETR hook with a clear install error.
- Track player/referee/net through BoT-SORT.
- Write basketball detections as raw `obj_id=0` until ball interpolation exists.
- Write every record through `tracks_writer.TrackRecord`.

- [ ] **Step 2: Syntax check**

Run:

```bash
python -m py_compile courtstate/consumers/rfdetr_botsort_run.py
```

Expected: no output, exit 0.

- [ ] **Step 3: Dependency smoke check**

Run:

```bash
python - <<'PY'
mods = ['cv2', 'numpy']
for m in mods:
    __import__(m)
print('OK')
PY
```

Expected:

```text
OK
```

If `ultralytics` or `boxmot` are missing, install only when execution reaches real video run:

```bash
.venv/bin/pip install ultralytics boxmot
```

- [ ] **Step 4: Commit**

```bash
git add courtstate/consumers/rfdetr_botsort_run.py
git commit -m "feat: add RF-DETR/BoT-SORT reproduction runner"
```

---

## Task 4: End-to-end tiny run

**Files:**
- Read: `/tmp/refs/Basketball_Project/input_video/*.mp4` or user-provided video
- Output ignored by git: `/tmp/rfdetr_botsort_out/tracks.jsonl`

- [ ] **Step 1: Pick a tiny video**

Run:

```bash
python - <<'PY'
from pathlib import Path
candidates = sorted(Path('/tmp/refs/Basketball_Project/input_video').glob('*.mp4'), key=lambda p: p.stat().st_size)
for p in candidates[:5]:
    print(p, p.stat().st_size)
PY
```

Expected: at least one mp4 path.

- [ ] **Step 2: Run reproduction script**

Use the model that exists in the reference repo if present:

```bash
VISION_VIDEO=/tmp/refs/Basketball_Project/input_video/video_1.mp4 \
VISION_MODEL=/tmp/refs/Basketball_Project/models/weights/last.pt \
VISION_OUT_DIR=/tmp/rfdetr_botsort_out \
python courtstate/consumers/rfdetr_botsort_run.py
```

Expected:

```text
tracks -> /tmp/rfdetr_botsort_out/tracks.jsonl
```

If dependency is missing, install the named package and rerun once.

- [ ] **Step 3: Validate existing consumer can load tracks**

Run:

```bash
python - <<'PY'
from courtstate.consumers.sam3_tracker import load_tracks
p = '/tmp/rfdetr_botsort_out/tracks.jsonl'
dets = load_tracks(p)
print(len(dets))
print(dets[:3])
assert all(d.x2 >= d.x1 and d.y2 >= d.y1 for d in dets)
PY
```

Expected: non-zero count and no assertion.

- [ ] **Step 4: Commit result doc only**

Create `docs/research/2026-06-24-rfdetr-botsort-smoke.md` with command, row count, `load_tracks` result, and runtime notes.

Then commit:

```bash
git add docs/research/2026-06-24-rfdetr-botsort-smoke.md
git commit -m "docs: record RF-DETR/BoT-SORT smoke result"
```

---

## Self-Review

- Spec coverage: Prior-art preservation and runnable reproduction are covered by Tasks 1-4.
- Placeholder scan: No TBD/TODO. Task 4 intentionally records runtime-produced row count after execution.
- Type consistency: `TrackRecord` fields match `sam3_tracker.Det.from_json()` exactly.

---

## Execution Options

1. **Subagent-Driven (recommended):** one subagent writes docs/writer, main session reviews; second subagent writes runner; main session tests.
2. **Inline Execution:** do Tasks 1-4 here, stop after each commit.
