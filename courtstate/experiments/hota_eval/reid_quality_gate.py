"""Classify SAM ReID samples without changing tracking coordinates."""
from __future__ import annotations

import argparse
import json
import statistics
import sys
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=Path)
    parser.add_argument("--tracklets", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--multi-person-ioa", type=float, default=0.25)
    parser.add_argument("--partial-overlap-ioa", type=float, default=0.10)
    parser.add_argument("--heavy-sam-score", type=float, default=0.65)
    parser.add_argument("--heavy-mask-fill", type=float, default=0.20)
    parser.add_argument("--clean-sam-score", type=float, default=0.80)
    parser.add_argument("--clean-mask-fill", type=float, default=0.25)
    parser.add_argument("--bbox-outlier-ratio", type=float, default=1.60)
    parser.add_argument(
        "--overlap-mode",
        choices=("bbox", "sam_mask"),
        default="bbox",
        help="Use bbox IOA (R7 default) or aligned SAM-mask overlap for contamination evidence.",
    )
    parser.add_argument("--self-test", action="store_true")
    return parser.parse_args()


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def intersection_over_area(left: list[int], right: list[int]) -> float:
    x1 = max(left[0], right[0])
    y1 = max(left[1], right[1])
    x2 = min(left[2], right[2])
    y2 = min(left[3], right[3])
    intersection = max(0, x2 - x1) * max(0, y2 - y1)
    area = max(1, (left[2] - left[0]) * (left[3] - left[1]))
    return intersection / area


def mask_intersection_over_area(
    left_bbox: list[int], left_mask: np.ndarray, right_bbox: list[int], right_mask: np.ndarray
) -> float:
    """Intersection of aligned crop masks divided by the target mask area."""
    expected_left = (left_bbox[3] - left_bbox[1], left_bbox[2] - left_bbox[0])
    expected_right = (right_bbox[3] - right_bbox[1], right_bbox[2] - right_bbox[0])
    if left_mask.shape[:2] != expected_left or right_mask.shape[:2] != expected_right:
        raise ValueError("mask shape does not match sample bbox")
    left_binary = left_mask > 0
    right_binary = right_mask > 0
    left_area = int(left_binary.sum())
    if left_area == 0:
        return 0.0
    x1 = max(left_bbox[0], right_bbox[0])
    y1 = max(left_bbox[1], right_bbox[1])
    x2 = min(left_bbox[2], right_bbox[2])
    y2 = min(left_bbox[3], right_bbox[3])
    if x2 <= x1 or y2 <= y1:
        return 0.0
    left_crop = left_binary[y1 - left_bbox[1] : y2 - left_bbox[1], x1 - left_bbox[0] : x2 - left_bbox[0]]
    right_crop = right_binary[
        y1 - right_bbox[1] : y2 - right_bbox[1], x1 - right_bbox[0] : x2 - right_bbox[0]
    ]
    return int(np.logical_and(left_crop, right_crop).sum()) / left_area


def significant_components(mask_path: Path) -> int:
    mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
    if mask is None or not mask.any():
        return 0
    count, _, stats, _ = cv2.connectedComponentsWithStats((mask > 0).astype("uint8"), connectivity=8)
    areas = sorted((int(stats[index, cv2.CC_STAT_AREA]) for index in range(1, count)), reverse=True)
    if not areas:
        return 0
    threshold = max(8, int(areas[0] * 0.02))
    return sum(area >= threshold for area in areas)


def classify(features: dict, args: argparse.Namespace) -> tuple[str, bool, list[str]]:
    reasons = []
    if features["court_region"] == "outside":
        return "non_player", False, ["court_region=outside"]
    if features["max_other_ioa"] >= args.multi_person_ioa:
        return "multi_person", False, [f"max_other_ioa={features['max_other_ioa']:.3f}"]
    if features["bbox_scale_ratio"] >= args.bbox_outlier_ratio:
        return "bad_bbox", False, [f"bbox_scale_ratio={features['bbox_scale_ratio']:.3f}"]
    if features["sam_score"] < args.heavy_sam_score or features["mask_fill"] < args.heavy_mask_fill:
        return "heavy_occlusion", False, [f"sam_score={features['sam_score']:.3f}", f"mask_fill={features['mask_fill']:.3f}"]
    if features["components"] >= 3:
        return "bad_mask", False, [f"components={features['components']}"]
    if features["max_other_ioa"] >= args.partial_overlap_ioa:
        return "partial_occlusion", False, [f"max_other_ioa={features['max_other_ioa']:.3f}"]
    if features["sam_score"] >= args.clean_sam_score and features["mask_fill"] >= args.clean_mask_fill and features["components"] <= 2:
        return "clean", True, []
    reasons.append("quality_uncertain")
    return "partial_occlusion", False, reasons


def build_intervals(rows: list[dict]) -> list[dict]:
    by_group: dict[str, list[dict]] = defaultdict(list)
    for row in rows:
        if not row["appearance_update_allowed"]:
            by_group[row["positive_group_key"]].append(row)
    intervals = []
    for group, group_rows in by_group.items():
        ordered = sorted(group_rows, key=lambda row: row["frame_idx"])
        start = previous = ordered[0]["frame_idx"]
        labels = Counter([ordered[0]["quality_label"]])
        for row in ordered[1:]:
            if row["frame_idx"] > previous + 1:
                intervals.append({"positive_group_key": group, "start_frame": start, "end_frame": previous, "labels": dict(labels)})
                start = row["frame_idx"]
                labels = Counter()
            labels[row["quality_label"]] += 1
            previous = row["frame_idx"]
        intervals.append({"positive_group_key": group, "start_frame": start, "end_frame": previous, "labels": dict(labels)})
    return intervals


def build_review(rows: list[dict], dataset: Path, output: Path) -> int:
    clean = sorted((row for row in rows if row["quality_label"] == "clean"), key=lambda row: (row["sam_score"], row["sample_id"]))[:50]
    rejected = sorted((row for row in rows if row["quality_label"] != "clean"), key=lambda row: (-row["max_other_ioa"], row["sample_id"]))[:50]
    selected = clean + rejected
    review_dir = output / "review"
    review_dir.mkdir(parents=True, exist_ok=True)
    cards = []
    for index, row in enumerate(selected, 1):
        images = [cv2.imread(str(dataset / row[key])) for key in ("frame_crop_path", "bbox_crop_path", "masked_crop_path")]
        height = 260
        panels = []
        for image in images:
            scale = height / image.shape[0]
            panels.append(cv2.resize(image, (max(1, int(image.shape[1] * scale)), height)))
        width = max(panel.shape[1] for panel in panels)
        panels = [cv2.copyMakeBorder(panel, 0, 0, 0, width - panel.shape[1], cv2.BORDER_CONSTANT) for panel in panels]
        canvas = np.hstack(panels)
        path = review_dir / f"{index:03d}_{row['sample_id']}.jpg"
        cv2.imwrite(str(path), canvas, [int(cv2.IMWRITE_JPEG_QUALITY), 90])
        cards.append(
            f'<section data-index="{index - 1}"><h2>#{index} {row["sample_id"]} · predicted={row["quality_label"]}</h2>'
            f'<p>ioa={row["max_other_ioa"]:.3f} sam={row["sam_score"]:.3f} fill={row["mask_fill"]:.3f} components={row["components"]}</p>'
            f'<img src="review/{path.name}"><button onclick="mark(this,\'correct\')">Prediction correct</button>'
            '<button onclick="mark(this,\'dangerous_leak\')">Dangerous leak</button><button onclick="mark(this,\'clean_misdeleted\')">Clean misdeleted</button><p class="status"></p></section>'
        )
    payload = json.dumps([{"sample_id": row["sample_id"], "predicted": row["quality_label"]} for row in selected])
    html = """<!doctype html><meta charset=utf-8><style>body{background:#111;color:#eee;font-family:sans-serif}header{position:sticky;top:0;background:#222;padding:10px}section{border:2px solid #555;margin:14px;padding:10px}img{max-width:100%;max-height:420px}button{font-size:15px;margin:8px;padding:8px}.done{border-color:#2ecc71}</style><header><button onclick="exportRows()">Export quality_review.jsonl</button><span id="progress"></span></header>""" + "".join(cards) + f"""<script>const rows={payload};const result=JSON.parse(localStorage.getItem('qualityReview')||'{{}}');function update(){{document.querySelectorAll('section').forEach(s=>{{const r=rows[+s.dataset.index],v=result[r.sample_id];if(v){{s.classList.add('done');s.querySelector('.status').textContent=v.verdict;}}}});document.getElementById('progress').textContent=' Reviewed '+Object.keys(result).length+'/'+rows.length;localStorage.setItem('qualityReview',JSON.stringify(result));}}function mark(button,verdict){{const s=button.closest('section'),r=rows[+s.dataset.index];result[r.sample_id]={{...r,verdict,reviewer:'human_review'}};update();}}function exportRows(){{const blob=new Blob([Object.values(result).map(x=>JSON.stringify(x)).join('\\n')+'\\n'],{{type:'application/jsonl'}});const a=document.createElement('a');a.href=URL.createObjectURL(blob);a.download='quality_review.jsonl';a.click();}}update();</script>"""
    (output / "review.html").write_text(html)
    return len(selected)


def self_test(args: argparse.Namespace) -> int:
    heavy = {"court_region": "inside", "max_other_ioa": 0.0, "bbox_scale_ratio": 1.0, "sam_score": 0.59, "mask_fill": 0.19, "components": 2}
    crowded = dict(heavy, sam_score=0.9, mask_fill=0.5, max_other_ioa=0.4)
    clean = dict(heavy, sam_score=0.92, mask_fill=0.4, components=1)
    assert classify(heavy, args)[0] == "heavy_occlusion"
    assert classify(crowded, args)[0] == "multi_person"
    assert classify(clean, args)[:2] == ("clean", True)
    print("ok", flush=True)
    return 0


def main() -> int:
    args = parse_args()
    if args.self_test:
        return self_test(args)
    if args.dataset is None or args.tracklets is None or args.output is None:
        raise ValueError("--dataset, --tracklets, and --output required")
    samples = read_jsonl(args.dataset / "samples.jsonl")
    tracklets = read_jsonl(args.tracklets)
    rows_by_frame: dict[int, list[dict]] = defaultdict(list)
    regions = {}
    for row in tracklets:
        rows_by_frame[int(row["frame_idx"])].append(row)
        regions[(int(row["frame_idx"]), int(row.get("shot_id", 0)), int(row.get("tracklet_id", row.get("obj_id"))))] = row.get("court_region", "unknown")
    sizes_by_group: dict[str, list[tuple[int, int]]] = defaultdict(list)
    for sample in samples:
        sizes_by_group[sample["positive_group_key"]].append(tuple(sample["crop_size"]))
    medians = {
        group: (statistics.median(width for width, _ in sizes), statistics.median(height for _, height in sizes))
        for group, sizes in sizes_by_group.items()
    }
    samples_by_key = {
        (int(sample["frame_idx"]), int(sample["shot_id"]), int(sample["source_tracklet_id"])): sample
        for sample in samples
    }
    mask_cache: dict[str, np.ndarray] = {}

    def sample_mask(sample: dict) -> np.ndarray:
        sample_id = sample["sample_id"]
        if sample_id not in mask_cache:
            mask = cv2.imread(str(args.dataset / sample["mask_path"]), cv2.IMREAD_GRAYSCALE)
            if mask is None:
                raise FileNotFoundError(f"missing sample mask: {sample['mask_path']}")
            mask_cache[sample_id] = mask
        return mask_cache[sample_id]

    output_rows = []
    for sample in samples:
        bbox = sample["bbox"]
        effective_overlaps = []
        bbox_overlaps = []
        mask_overlaps = []
        overlap_sources = []
        for row in rows_by_frame[sample["frame_idx"]]:
            key = (int(row.get("shot_id", 0)), int(row.get("tracklet_id", row.get("obj_id"))))
            if key == (sample["shot_id"], sample["source_tracklet_id"]):
                continue
            other_bbox = [int(row[k]) for k in ("x1", "y1", "x2", "y2")]
            bbox_overlap = intersection_over_area(bbox, other_bbox)
            bbox_overlaps.append(bbox_overlap)
            other_sample = samples_by_key.get((sample["frame_idx"], key[0], key[1]))
            if args.overlap_mode == "sam_mask" and other_sample is not None:
                mask_overlap = mask_intersection_over_area(
                    bbox,
                    sample_mask(sample),
                    other_sample["bbox"],
                    sample_mask(other_sample),
                )
                effective_overlaps.append(mask_overlap)
                mask_overlaps.append(mask_overlap)
                overlap_sources.append("sam_mask")
            else:
                # Fail closed when the other player has no usable SAM mask.
                effective_overlaps.append(bbox_overlap)
                overlap_sources.append("bbox_fallback" if args.overlap_mode == "sam_mask" else "bbox")
        median_width, median_height = medians[sample["positive_group_key"]]
        width, height = sample["crop_size"]
        features = {
            "court_region": regions.get((sample["frame_idx"], sample["shot_id"], sample["source_tracklet_id"]), "unknown"),
            "max_other_ioa": max(effective_overlaps, default=0.0),
            "max_other_bbox_ioa": max(bbox_overlaps, default=0.0),
            "max_other_mask_ioa": max(mask_overlaps, default=0.0) if mask_overlaps else None,
            "overlap_evidence": (
                overlap_sources[max(range(len(effective_overlaps)), key=effective_overlaps.__getitem__)]
                if effective_overlaps
                else args.overlap_mode
            ),
            "bbox_scale_ratio": max(width / median_width, median_width / width, height / median_height, median_height / height),
            "sam_score": float(sample["sam_score"]),
            "mask_fill": float(sample["mask_fill"]),
            "components": significant_components(args.dataset / sample["mask_path"]),
        }
        label, allowed, reasons = classify(features, args)
        output_rows.append(sample | features | {"quality_label": label, "appearance_update_allowed": allowed, "quality_reasons": reasons})

    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / "samples_quality.jsonl").open("w") as target:
        for row in output_rows:
            target.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
    clean_rows = [row for row in output_rows if row["appearance_update_allowed"]]
    with (args.output / "clean_samples.jsonl").open("w") as target:
        for row in clean_rows:
            target.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
    intervals = build_intervals(output_rows)
    with (args.output / "freeze_intervals.jsonl").open("w") as target:
        for row in intervals:
            target.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
    counts = Counter(row["quality_label"] for row in output_rows)
    stats = {"samples": len(output_rows), "clean_samples": len(clean_rows), "appearance_frozen": len(output_rows) - len(clean_rows), "labels": dict(counts), "freeze_intervals": len(intervals)}
    stats["review_samples"] = build_review(output_rows, args.dataset, args.output)
    (args.output / "manifest.json").write_text(json.dumps({"parameters": vars(args) | {"dataset": str(args.dataset), "tracklets": str(args.tracklets), "output": str(args.output)}, "stats": stats}, ensure_ascii=False, indent=2, sort_keys=True) + "\n")
    print(json.dumps(stats, ensure_ascii=False, sort_keys=True), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
