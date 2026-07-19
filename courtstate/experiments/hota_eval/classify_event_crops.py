"""Classify jump-event review crops by person presence with a frozen detector.

Ghost tracks (boxes drifting on floor logos/banners) cannot carry identity
evidence, so same/different review only applies where both sides show a
person. This script flags person presence per crop so event outcomes can be
split into person-vs-person (reviewable) and no-person (track-lost evidence).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--events", required=True, type=Path)
    parser.add_argument("--package", required=True, type=Path)
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--conf", type=float, default=0.25)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    from ultralytics import YOLO

    model = YOLO(str(args.model))
    events = [json.loads(line) for line in args.events.read_text().splitlines() if line.strip()]
    crop_paths: list[Path] = []
    index: list[tuple[int, int]] = []
    for event_pos, event in enumerate(events):
        for evidence_pos, evidence in enumerate(event["evidence"]):
            crop_paths.append(args.package / evidence["path"])
            index.append((event_pos, evidence_pos))
    missing = [str(path) for path in crop_paths if not path.exists()]
    if missing:
        raise RuntimeError(f"missing crops: {missing[:5]}")

    results = model.predict([str(path) for path in crop_paths], classes=[0], conf=args.conf, device="cpu", verbose=False)
    for (event_pos, evidence_pos), result in zip(index, results):
        confs = [round(float(box.conf), 4) for box in result.boxes]
        events[event_pos]["evidence"][evidence_pos]["person_detections"] = len(confs)
        events[event_pos]["evidence"][evidence_pos]["person_max_conf"] = max(confs) if confs else 0.0

    for event in events:
        left = [e for e in event["evidence"] if e["side"] == "left"]
        right = [e for e in event["evidence"] if e["side"] == "right"]
        event["left_person_crops"] = sum(1 for e in left if e["person_detections"] > 0)
        event["right_person_crops"] = sum(1 for e in right if e["person_detections"] > 0)
        event["person_presence"] = (
            "both" if event["left_person_crops"] and event["right_person_crops"]
            else "left_only" if event["left_person_crops"]
            else "right_only" if event["right_person_crops"]
            else "neither"
        )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w") as handle:
        for event in events:
            handle.write(json.dumps(event, ensure_ascii=False) + "\n")
    from collections import Counter

    summary = Counter(event["person_presence"] for event in events)
    print(json.dumps({"events": len(events), "crops": len(crop_paths), "presence": dict(summary)}, ensure_ascii=False), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
