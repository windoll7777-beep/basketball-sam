"""Build deterministic ReID identity pair candidates and review assets."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np


SCHEMA_VERSION = 1


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--video", required=True, type=Path)
    parser.add_argument("--tracklets", required=True, type=Path)
    parser.add_argument("--summaries", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--same-team-overlap", type=int, default=60)
    parser.add_argument("--cross-team-overlap", type=int, default=30)
    parser.add_argument("--cross-shot-candidates", type=int, default=80)
    parser.add_argument("--same-shot-fragments", type=int, default=30)
    parser.add_argument("--fragment-controls", type=int, default=20)
    parser.add_argument("--review-frames", type=int, default=3)
    return parser.parse_args()


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def cosine(left: list[float] | None, right: list[float] | None) -> float | None:
    if not left or not right:
        return None
    a = np.asarray(left, dtype=np.float32)
    b = np.asarray(right, dtype=np.float32)
    denominator = float(np.linalg.norm(a) * np.linalg.norm(b))
    return float(np.dot(a, b) / denominator) if denominator else None


def endpoint_distance(left: dict, right: dict) -> float | None:
    values = (left.get("court_x_last"), left.get("court_y_last"), right.get("court_x_first"), right.get("court_y_first"))
    if any(value is None for value in values):
        return None
    return math.hypot(float(values[0]) - float(values[2]), float(values[1]) - float(values[3]))


def pair_row(left: dict, right: dict, stratum: str) -> dict:
    overlap = max(0, min(left["end_frame"], right["end_frame"]) - max(left["start_frame"], right["start_frame"]) + 1)
    if left["end_frame"] < right["start_frame"]:
        gap = right["start_frame"] - left["end_frame"] - 1
        earlier, later = left, right
    elif right["end_frame"] < left["start_frame"]:
        gap = left["start_frame"] - right["end_frame"] - 1
        earlier, later = right, left
    else:
        gap = None
        earlier, later = left, right
    appearance = cosine(left.get("appearance_emb"), right.get("appearance_emb"))
    return {
        "pair_id": f"{left['tracklet_key']}__{right['tracklet_key']}",
        "left_tracklet_key": left["tracklet_key"],
        "right_tracklet_key": right["tracklet_key"],
        "stratum": stratum,
        "same_team": left.get("team_id") is not None and left.get("team_id") == right.get("team_id"),
        "cross_shot": left["shot_id"] != right["shot_id"],
        "left_team": left.get("team_id"),
        "right_team": right.get("team_id"),
        "overlap_frames": overlap,
        "gap_frames": gap,
        "appearance_cosine": appearance,
        "court_endpoint_distance": endpoint_distance(earlier, later) if gap is not None else None,
        "suggested_label": "different" if overlap > 0 else None,
        "label": None,
        "validity": None,
        "reviewer": None,
        "confidence": None,
        "evidence_frames": [],
        "notes": "",
    }


def select_pairs(summaries: list[dict], args: argparse.Namespace) -> list[dict]:
    overlap_same: list[dict] = []
    overlap_cross: list[dict] = []
    cross_shot: list[dict] = []
    same_shot: list[dict] = []
    controls: list[dict] = []
    for index, left in enumerate(summaries):
        for right in summaries[index + 1 :]:
            base = pair_row(left, right, "")
            similarity = base["appearance_cosine"] if base["appearance_cosine"] is not None else -1.0
            if base["overlap_frames"] > 0:
                base["stratum"] = "same_team_overlap_hard_negative" if base["same_team"] else "cross_team_overlap_negative"
                (overlap_same if base["same_team"] else overlap_cross).append(base)
            elif base["same_team"]:
                base["stratum"] = "cross_shot_identity_candidate" if base["cross_shot"] else "same_shot_fragment_candidate"
                (cross_shot if base["cross_shot"] else same_shot).append(base)
                control = dict(base)
                control["stratum"] = "same_team_fragment_control"
                controls.append(control)
    overlap_same.sort(key=lambda row: (-(row["appearance_cosine"] or -1.0), -row["overlap_frames"], row["pair_id"]))
    overlap_cross.sort(key=lambda row: (-(row["appearance_cosine"] or -1.0), -row["overlap_frames"], row["pair_id"]))
    cross_shot.sort(key=lambda row: (-(row["appearance_cosine"] or -1.0), row["pair_id"]))
    same_shot.sort(key=lambda row: (-(row["appearance_cosine"] or -1.0), row["gap_frames"], row["pair_id"]))
    controls.sort(key=lambda row: ((row["appearance_cosine"] or -1.0), row["gap_frames"], row["pair_id"]))
    selected = (
        overlap_same[: args.same_team_overlap]
        + overlap_cross[: args.cross_team_overlap]
        + cross_shot[: args.cross_shot_candidates]
        + same_shot[: args.same_shot_fragments]
        + controls[: args.fragment_controls]
    )
    seen = set()
    output = []
    for row in selected:
        if row["pair_id"] not in seen:
            seen.add(row["pair_id"])
            output.append(row)
    by_stratum: dict[str, list[dict]] = defaultdict(list)
    for row in output:
        by_stratum[row["stratum"]].append(row)
    for rows in by_stratum.values():
        rows.sort(key=lambda row: row["pair_id"])
        for index, row in enumerate(rows):
            row["split"] = "test" if index % 5 == 0 else "validation" if index % 5 == 1 else "train"
    return output


def sample_frames(rows: list[dict], count: int) -> list[dict]:
    ordered = sorted(rows, key=lambda row: row["frame_idx"])
    if len(ordered) <= count:
        return ordered
    indexes = np.linspace(0, len(ordered) - 1, count).astype(int)
    return [ordered[index] for index in indexes]


def crop_frame(cap: cv2.VideoCapture, row: dict, output: Path) -> None:
    cap.set(cv2.CAP_PROP_POS_FRAMES, int(row["frame_idx"]))
    ok, frame = cap.read()
    if not ok:
        raise RuntimeError(f"cannot read frame {row['frame_idx']}")
    height, width = frame.shape[:2]
    x1 = max(0, int(row["x1"]) - 24)
    y1 = max(0, int(row["y1"]) - 24)
    x2 = min(width, int(row["x2"]) + 24)
    y2 = min(height, int(row["y2"]) + 24)
    crop = frame[y1:y2, x1:x2].copy()
    cv2.rectangle(crop, (int(row["x1"]) - x1, int(row["y1"]) - y1), (int(row["x2"]) - x1, int(row["y2"]) - y1), (0, 255, 0), 2)
    cv2.putText(crop, f"f{row['frame_idx']}", (5, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)
    output.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(output), crop):
        raise RuntimeError(f"cannot write {output}")


def build_review_assets(video: Path, tracklets: list[dict], pairs: list[dict], output: Path, count: int) -> None:
    by_key: dict[str, list[dict]] = defaultdict(list)
    for row in tracklets:
        by_key[f"{row['shot_id']}:{row['tracklet_id']}"].append(row)
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise RuntimeError(f"cannot open {video}")
    for pair in pairs:
        pair_dir = output / "review" / pair["pair_id"].replace(":", "-")
        evidence = []
        for side, key in (("left", pair["left_tracklet_key"]), ("right", pair["right_tracklet_key"])):
            for index, row in enumerate(sample_frames(by_key[key], count), 1):
                relative = Path("review") / pair_dir.name / f"{side}_{index}_f{row['frame_idx']}.jpg"
                crop_frame(cap, row, output / relative)
                evidence.append({"side": side, "frame_idx": row["frame_idx"], "path": str(relative)})
        pair["evidence_frames"] = evidence
    cap.release()


def write_review_html(pairs: list[dict], output: Path) -> None:
    priority = {"cross_shot_identity_candidate": 0, "same_shot_fragment_candidate": 1, "same_team_fragment_control": 2}
    pairs = sorted(pairs, key=lambda pair: (priority.get(pair["stratum"], 3), -(pair["appearance_cosine"] or -1.0), pair["pair_id"]))
    cards = []
    for index, pair in enumerate(pairs):
        left = "".join(f'<img src="{item["path"]}">' for item in pair["evidence_frames"] if item["side"] == "left")
        right = "".join(f'<img src="{item["path"]}">' for item in pair["evidence_frames"] if item["side"] == "right")
        cards.append(
            f'<section id="pair-{index}" data-index="{index}"><h2>#{index + 1} · {pair["pair_id"]} · {pair["stratum"]}</h2>'
            f'<p>team={pair["left_team"]}/{pair["right_team"]} overlap={pair["overlap_frames"]} gap={pair["gap_frames"]} appearance={pair["appearance_cosine"]}</p>'
            f'<div class="pair"><div>{left}</div><div>{right}</div></div>'
            '<div class="buttons"><button onclick="labelPair(this,\'same\')">Same</button><button onclick="labelPair(this,\'different\')">Different</button>'
            '<button onclick="labelPair(this,\'uncertain\')">Uncertain</button><button onclick="labelPair(this,\'exclude\')">Exclude bad track</button></div>'
            '<p class="status">Unreviewed</p></section>'
        )
    payload = json.dumps(pairs, ensure_ascii=False).replace("</", "<\\/")
    html = """<!doctype html><meta charset=utf-8><style>body{background:#111;color:#eee;font-family:sans-serif}header{position:sticky;top:0;background:#222;padding:10px;z-index:2}section{border:2px solid #555;margin:16px;padding:12px}.pair{display:grid;grid-template-columns:1fr 1fr;gap:12px}.pair div{display:flex;gap:6px;align-items:start}.pair img{max-width:31%;max-height:260px;object-fit:contain;background:#000}h2{font-size:18px}button{font-size:16px;margin:8px;padding:8px 14px}.reviewed{border-color:#2ecc71}.status{color:#ffd166}</style><header><button onclick="exportLabels()">Export labels.jsonl</button><span id="progress"></span></header>""" + "".join(cards) + f"""<script>const pairs={payload};const labels=JSON.parse(localStorage.getItem('reidLabels')||'{{}}');function update(){{document.querySelectorAll('section').forEach(s=>{{const p=pairs[+s.dataset.index],v=labels[p.pair_id];if(v){{s.classList.add('reviewed');s.querySelector('.status').textContent='Label: '+(v.label||v.validity);}}}});document.getElementById('progress').textContent=' Reviewed '+Object.keys(labels).length+'/'+pairs.length;localStorage.setItem('reidLabels',JSON.stringify(labels));}}function labelPair(button,label){{const s=button.closest('section'),p=pairs[+s.dataset.index];labels[p.pair_id]={{pair_id:p.pair_id,label:label==='exclude'?null:label,validity:label==='exclude'?'exclude':'player_pair',reviewer:'human_review',confidence:label==='uncertain'?'low':'high',evidence_frames:p.evidence_frames,notes:''}};update();document.getElementById('pair-'+Math.min(pairs.length-1,+s.dataset.index+1)).scrollIntoView({{behavior:'smooth'}});}}function exportLabels(){{const blob=new Blob([Object.values(labels).map(x=>JSON.stringify(x)).join('\\n')+'\\n'],{{type:'application/jsonl'}});const a=document.createElement('a');a.href=URL.createObjectURL(blob);a.download='tracklet_links_gt.labels.jsonl';a.click();}}update();</script>"""
    (output / "review.html").write_text(html)


def main() -> int:
    args = parse_args()
    summaries = read_jsonl(args.summaries)
    tracklets = read_jsonl(args.tracklets)
    args.output.mkdir(parents=True, exist_ok=True)
    pairs = select_pairs(summaries, args)
    build_review_assets(args.video, tracklets, pairs, args.output, args.review_frames)
    with (args.output / "pairs.jsonl").open("w") as target:
        for row in pairs:
            target.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
    write_review_html(pairs, args.output)
    strata = defaultdict(int)
    for pair in pairs:
        strata[pair["stratum"]] += 1
    manifest = {
        "schema_version": SCHEMA_VERSION,
        "video": str(args.video),
        "video_sha256": sha256(args.video),
        "tracklets": str(args.tracklets),
        "tracklets_sha256": sha256(args.tracklets),
        "summaries": str(args.summaries),
        "summaries_sha256": sha256(args.summaries),
        "pair_count": len(pairs),
        "strata": dict(strata),
        "splits": {split: sum(row["split"] == split for row in pairs) for split in ("train", "validation", "test")},
        "review_frames_per_side": args.review_frames,
    }
    (args.output / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True) + "\n")
    print(json.dumps(manifest, ensure_ascii=False, sort_keys=True), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
