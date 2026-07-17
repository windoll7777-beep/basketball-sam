"""Extract conservative basketball appearance attributes from clean player crops."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np


REGIONS = {
    "torso": (0.18, 0.52, 0.18, 0.82),
    "shorts": (0.48, 0.70, 0.18, 0.82),
    "socks": (0.70, 0.90, 0.12, 0.88),
    "shoes": (0.86, 1.00, 0.05, 0.95),
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=Path)
    parser.add_argument("--samples", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--min-pixels", type=int, default=80)
    parser.add_argument("--self-test", action="store_true")
    return parser.parse_args()


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def color_name(hsv: np.ndarray) -> str:
    hue, saturation, value = hsv
    if value < 45:
        return "black"
    if saturation < 35 and value > 205:
        return "white"
    if saturation < 45:
        return "gray"
    if hue < 10 or hue >= 170:
        return "red"
    if hue < 25:
        return "orange"
    if hue < 38:
        return "yellow"
    if hue < 85:
        return "green"
    if hue < 130:
        return "blue"
    if hue < 160:
        return "purple"
    return "red"


def region_attribute(image: np.ndarray, mask: np.ndarray, bounds: tuple[float, float, float, float], min_pixels: int) -> dict:
    height, width = image.shape[:2]
    y1, y2, x1, x2 = bounds
    ys = slice(int(height * y1), max(int(height * y1) + 1, int(height * y2)))
    xs = slice(int(width * x1), max(int(width * x1) + 1, int(width * x2)))
    region = image[ys, xs]
    region_mask = mask[ys, xs] > 0
    pixels = region[region_mask]
    if len(pixels) < min_pixels:
        return {"visibility": "unknown", "color": "unknown", "pixels": int(len(pixels)), "vector": None}
    hsv_pixels = cv2.cvtColor(pixels.reshape(-1, 1, 3), cv2.COLOR_BGR2HSV).reshape(-1, 3)
    lab_pixels = cv2.cvtColor(pixels.reshape(-1, 1, 3), cv2.COLOR_BGR2LAB).reshape(-1, 3)
    hsv = np.median(hsv_pixels, axis=0)
    lab = np.median(lab_pixels, axis=0)
    region_area = max(1, region_mask.size)
    visible_ratio = float(len(pixels) / region_area)
    return {
        "visibility": "visible" if visible_ratio >= 0.25 else "partial",
        "color": color_name(hsv),
        "pixels": int(len(pixels)),
        "visible_ratio": round(visible_ratio, 4),
        "vector": np.concatenate([hsv, lab]).astype(np.float32).round(3).tolist(),
    }


def extract_attributes(image: np.ndarray, mask: np.ndarray, min_pixels: int) -> dict:
    colors = {name: region_attribute(image, mask, bounds, min_pixels) for name, bounds in REGIONS.items()}
    return {
        "torso": colors["torso"],
        "shorts": colors["shorts"],
        "shoes": colors["shoes"],
        "socks": colors["socks"],
        "headband": "unknown",
        "hair_length": "unknown",
        "left_arm_sleeve": "unknown",
        "right_arm_sleeve": "unknown",
        "left_leg_sleeve": "unknown",
        "right_leg_sleeve": "unknown",
        "jersey_number_visibility": "unknown",
    }


def self_test() -> int:
    image = np.zeros((200, 100, 3), dtype=np.uint8)
    image[:] = (0, 0, 255)
    mask = np.full((200, 100), 255, dtype=np.uint8)
    attributes = extract_attributes(image, mask, 20)
    assert attributes["torso"]["color"] == "red"
    assert attributes["shoes"]["visibility"] == "visible"
    empty = extract_attributes(image, np.zeros_like(mask), 20)
    assert empty["torso"]["color"] == "unknown"
    print("ok", flush=True)
    return 0


def main() -> int:
    args = parse_args()
    if args.self_test:
        return self_test()
    if args.dataset is None or args.samples is None or args.output is None:
        raise ValueError("--dataset, --samples, and --output required")
    samples = read_jsonl(args.samples)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    written = 0
    visible = {name: 0 for name in REGIONS}
    with args.output.open("w") as target:
        for row in samples:
            image = cv2.imread(str(args.dataset / row["bbox_crop_path"]))
            mask = cv2.imread(str(args.dataset / row["mask_path"]), cv2.IMREAD_GRAYSCALE)
            if image is None or mask is None:
                continue
            if mask.shape != image.shape[:2]:
                mask = cv2.resize(mask, (image.shape[1], image.shape[0]), interpolation=cv2.INTER_NEAREST)
            attributes = extract_attributes(image, mask, args.min_pixels)
            for name in REGIONS:
                visible[name] += attributes[name]["visibility"] != "unknown"
            record = {
                "sample_id": row["sample_id"],
                "frame_idx": row["frame_idx"],
                "shot_id": row["shot_id"],
                "source_tracklet_id": row["source_tracklet_id"],
                "positive_group_key": row["positive_group_key"],
                "attributes": attributes,
            }
            target.write(json.dumps(record, ensure_ascii=False, sort_keys=True) + "\n")
            written += 1
    print(json.dumps({"written": written, "visible": visible}, sort_keys=True), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
