"""Score back-facing orientation per ledger observation with yolov8-pose.

Height alone proved a bad readability proxy (tallest frames can be side-view
jump shots — the test8 13→3 regression).  Back-facing score = shoulder
confidence * (1 - face confidence): high when the shoulders are clearly
visible but nose/eyes/ears are not (i.e. the player's back, where the number
lives).  Runs pose on the full person box (head included), not the jersey
band.

Output per game: orientation-scores.jsonl with
{tracklet_key, frame_idx, back_score, height} — consumed by
crop_fullspan_jersey_crops.py --scores.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2


def _load_jsonl(path: Path) -> list[dict]:
    with open(path) as fh:
        return [json.loads(line) for line in fh if line.strip()]


def back_score(kp_conf, box_height: float) -> float:
    """kp_conf: 17 COCO keypoint confidences for the best-matching instance."""
    if kp_conf is None:
        return 0.0
    face = max(kp_conf[0], kp_conf[1], kp_conf[2], kp_conf[3], kp_conf[4])  # nose/eyes/ears
    shoulders = min(kp_conf[5], kp_conf[6])
    if shoulders < 0.3:
        return 0.0
    orientation = shoulders * max(0.0, 1.0 - float(face))
    return round(orientation * box_height, 2)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--game", required=True)
    ap.add_argument("--ledger", required=True, type=Path)
    ap.add_argument("--video", required=True, type=Path)
    ap.add_argument("--output", required=True, type=Path)
    ap.add_argument("--weights", default="yolov8m-pose.pt", type=Path)
    args = ap.parse_args()

    from ultralytics import YOLO  # deferred: heavy import

    model = YOLO(str(args.weights))
    pairs = [p for p in _load_jsonl(args.ledger) if p["game"] == args.game]
    obs_list: list[tuple[str, dict]] = []
    wanted: set[int] = set()
    for pair in pairs:
        for side in ("left", "right"):
            side_key = f"{args.game}::{pair['review_id']}::{side}"
            for ob in pair[side].get("observations", []):
                obs_list.append((side_key, ob))
                wanted.add(ob["frame_idx"])

    cap = cv2.VideoCapture(str(args.video))
    if not cap.isOpened():
        raise RuntimeError(f"cannot open video: {args.video}")
    frames: dict[int, object] = {}
    fi = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if fi in wanted:
            frames[fi] = frame
        fi += 1
    cap.release()

    args.output.parent.mkdir(parents=True, exist_ok=True)
    written = 0
    with args.output.open("w", encoding="utf-8") as out:
        for side_key, ob in obs_list:
            frame = frames.get(ob["frame_idx"])
            if frame is None:
                continue
            x1, y1, x2, y2 = (int(ob["x1"]), int(ob["y1"]), int(ob["x2"]), int(ob["y2"]))
            crop = frame[max(0, y1):y2, max(0, x1):x2]
            if crop.size == 0:
                continue
            results = model.predict(crop, verbose=False, imgsz=320)
            conf = None
            if results and results[0].keypoints is not None and len(results[0].keypoints.conf):
                kps = results[0].keypoints
                areas = [float((b[2] - b[0]) * (b[3] - b[1])) for b in results[0].boxes.xyxy]
                best = max(range(len(areas)), key=lambda i: areas[i])
                conf = kps.conf[best].tolist()
            score = back_score(conf, float(y2 - y1))
            out.write(json.dumps({"tracklet_key": side_key, "frame_idx": ob["frame_idx"],
                                  "back_score": score, "height": y2 - y1}, ensure_ascii=False) + "\n")
            written += 1
            if written % 500 == 0:
                print(f"{written}/{len(obs_list)}", flush=True)
    print(json.dumps({"game": args.game, "scored": written}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
