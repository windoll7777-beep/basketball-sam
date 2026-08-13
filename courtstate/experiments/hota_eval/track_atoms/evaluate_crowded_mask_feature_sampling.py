"""A/B crowded appearance sampling: visible bbox versus exact SAM2 mask."""

from __future__ import annotations

import argparse, collections, json, statistics, sys
from pathlib import Path

import cv2
import numpy as np

from audit_automatic_identity_benchmark_readiness import _read_json, _read_jsonl, _reject_test10, sha256_file


def hsv_histogram(frame: np.ndarray, bbox: list[int], mask: np.ndarray | None) -> np.ndarray:
    x1, y1, x2, y2 = bbox
    crop = frame[y1:y2, x1:x2]
    if crop.size == 0:
        raise ValueError("empty feature crop")
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    crop_mask = None if mask is None else np.asarray(mask[y1:y2, x1:x2], dtype=np.uint8)
    if crop_mask is not None and not crop_mask.any():
        raise ValueError("empty feature mask")
    value = cv2.calcHist([hsv], [0, 1, 2], crop_mask, [12, 4, 4], [0, 180, 0, 256, 0, 256])
    return cv2.normalize(value, None, alpha=1.0, norm_type=cv2.NORM_L1).reshape(-1)


def distance(left: np.ndarray, right: np.ndarray) -> float:
    return float(cv2.compareHist(left.astype(np.float32), right.astype(np.float32), cv2.HISTCMP_BHATTACHARYYA))


def evaluate(advisory: Path, config: Path) -> tuple[list[dict], dict]:
    _reject_test10(advisory, "crowded mask feature advisory")
    rows = _read_jsonl(advisory, "crowded mask feature advisory")
    cfg = _read_json(config, "crowded mask feature video config")
    videos = {str(x["game"]): Path(str(x["path"])).expanduser().resolve() for x in cfg.get("videos") or []}
    if not rows or set(str(row["game"]) for row in rows) - set(videos):
        raise ValueError("missing crowded feature video binding")
    grouped = collections.defaultdict(list)
    for row in rows:
        if row.get("identity_status") != "unknown" or row.get("advisory_only") is not True:
            raise ValueError("unsafe crowded feature row")
        grouped[str(row["game"])].append(row)
    details, raw_temporal, masked_temporal, raw_between, masked_between, outside = [], [], [], [], [], []
    archives = {}
    try:
        for game, game_rows in sorted(grouped.items()):
            cap = cv2.VideoCapture(str(videos[game]))
            if not cap.isOpened(): raise RuntimeError(f"cannot open {game} video")
            by_frame = collections.defaultdict(list); by_person = collections.defaultdict(list)
            for row in game_rows: by_frame[int(row["frame_idx"])].append(row)
            for frame_idx in sorted(by_frame):
                cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx); ok, frame = cap.read()
                if not ok: raise RuntimeError(f"cannot decode {game} frame {frame_idx}")
                frame_features = []
                for row in sorted(by_frame[frame_idx], key=lambda value: str(value["anonymous_local_id"])):
                    path = Path(str(row["mask_archive"])).resolve()
                    if path not in archives: archives[path] = np.load(path, allow_pickle=False)
                    mask = np.asarray(archives[path][str(row["mask_key"])], dtype=bool)
                    bbox = [int(x) for x in row["visible_bbox_xyxy"]]
                    raw, masked = hsv_histogram(frame, bbox, None), hsv_histogram(frame, bbox, mask)
                    box_area = (bbox[2] - bbox[0]) * (bbox[3] - bbox[1])
                    outside_fraction = 1.0 - int(mask[bbox[1]:bbox[3], bbox[0]:bbox[2]].sum()) / box_area
                    outside.append(outside_fraction)
                    item = (str(row["anonymous_local_id"]), raw, masked); frame_features.append(item); by_person[item[0]].append((frame_idx, raw, masked))
                    details.append({"anonymous_local_id": item[0], "bbox_outside_mask_fraction": round(outside_fraction, 6), "frame_idx": frame_idx, "game": game})
                for i, (_, raw_a, mask_a) in enumerate(frame_features):
                    for _, raw_b, mask_b in frame_features[i + 1:]:
                        raw_between.append(distance(raw_a, raw_b)); masked_between.append(distance(mask_a, mask_b))
            cap.release()
            for samples in by_person.values():
                samples.sort()
                for left, right in zip(samples, samples[1:]):
                    raw_temporal.append(distance(left[1], right[1])); masked_temporal.append(distance(left[2], right[2]))
    finally:
        for archive in archives.values(): archive.close()
    def mean(values): return round(statistics.fmean(values), 6) if values else None
    report = {
        "schema_version": 1, "events": len({row["source_candidate_id"] for row in rows}), "observations": len(rows),
        "bbox_sampling": {"mean_consecutive_same_atom_distance": mean(raw_temporal), "mean_same_frame_other_person_distance": mean(raw_between)},
        "sam2_mask_sampling": {"mean_consecutive_same_atom_distance": mean(masked_temporal), "mean_same_frame_other_person_distance": mean(masked_between)},
        "mean_bbox_pixels_outside_person_mask": mean(outside),
        "temporal_stability_change_percent": round(100 * (mean(raw_temporal) - mean(masked_temporal)) / mean(raw_temporal), 2),
        "different_person_separation_change_percent": round(100 * (mean(masked_between) - mean(raw_between)) / mean(raw_between), 2),
        "separation_to_temporal_noise_ratio": {
            "bbox": round(mean(raw_between) / mean(raw_temporal), 6),
            "sam2_mask": round(mean(masked_between) / mean(masked_temporal), 6),
            "change_percent": round(100 * ((mean(masked_between) / mean(masked_temporal)) / (mean(raw_between) / mean(raw_temporal)) - 1), 2),
        },
        "advisory_only": True, "production_change_allowed": False, "test10_opened": False,
    }
    return details, report


def main(argv=None) -> int:
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--advisory',required=True,type=Path);parser.add_argument('--video-config',required=True,type=Path);parser.add_argument('--output',required=True,type=Path);args=parser.parse_args(argv)
    try:
        if args.output.exists(): raise ValueError("output already exists")
        details,report=evaluate(args.advisory.resolve(),args.video_config.resolve());args.output.mkdir(parents=True)
        dp=args.output/'observations.jsonl';dp.write_text(''.join(json.dumps(x,sort_keys=True)+'\n' for x in details));rp=args.output/'report.json';rp.write_text(json.dumps(report,indent=2,sort_keys=True)+'\n')
        (args.output/'manifest.json').write_text(json.dumps({'schema_version':1,'advisory_only':True,'production_change_allowed':False,'training_allowed':False,'test10_opened':False,'inputs':{'advisory':{'path':str(args.advisory.resolve()),'sha256':sha256_file(args.advisory.resolve())},'video_config':{'path':str(args.video_config.resolve()),'sha256':sha256_file(args.video_config.resolve())}},'outputs':{'observations.jsonl':sha256_file(dp),'report.json':sha256_file(rp)}},indent=2,sort_keys=True)+'\n');print(json.dumps(report,sort_keys=True));return 0
    except Exception as error: print(f"crowded mask feature A/B failed closed: {error}",file=sys.stderr);return 2


if __name__=='__main__':sys.exit(main())
