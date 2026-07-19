"""Build anonymous pre/post jump-event identity review material.

Reads the frozen tracklet rows and the overlap churn diagnostics emitted by
analyze_overlap_track_churn.py, extracts clean pre/post crops for every
``normalized_jump`` event, and writes a blind reviewer package that mirrors
the R9 blind-review conventions (review.html + review_items.jsonl + crops/
with per-file SHA-256). The private events.jsonl keeps the event-level
mapping for later GT freezing; the blind package must not leak it.
"""
from __future__ import annotations

import argparse
import bisect
import hashlib
import html
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from analyze_overlap_track_churn import symmetric_ioa

SCHEMA_VERSION = 1
CROP_PADDING = 24
EVENT_KIND = "normalized_jump"
# Blind material must stay anonymous: no tracklet/shot/frame/variant metadata.
FORBIDDEN_BLIND_TOKENS = (
    "tracklet",
    "shot_id",
    "frame_idx",
    "variant",
    "normalized_jump",
    "crowd_start",
    "crowd_end",
    "jump_height",
    "overlap",
    "source_frame",
    "video_frame",
)

PAGE_TEMPLATE = """<!doctype html><meta charset=utf-8><title>R9 event review</title><style>body{background:#111;color:#eee;font-family:sans-serif}header{position:sticky;top:0;background:#222;padding:10px}.pair{display:grid;grid-template-columns:1fr 1fr;gap:12px}.pair div{display:flex;gap:6px}.pair img{max-width:32%;max-height:300px}section{border:2px solid #555;margin:16px;padding:12px}button,input{font-size:16px;margin:8px;padding:8px}</style><header>Reviewer <input id=reviewer><button onclick=exportLabels()>Export</button><span id=progress></span></header>__CARDS__<script>const cases=__PAYLOAD__,ids=new Set(cases.map(c=>c.review_id)),labelKey='r9evlabels:__NS__',whoKey='r9evwho:__NS__',stored=JSON.parse(localStorage.getItem(labelKey)||'{}'),labels=Object.fromEntries(Object.entries(stored).filter(([id])=>ids.has(id))),starts={},who=document.getElementById('reviewer');who.value=localStorage.getItem(whoKey)||'';function current(){return Object.values(labels).filter(row=>ids.has(row.review_id));}function update(){document.getElementById('progress').textContent=' Reviewed '+current().length+'/'+cases.length;localStorage.setItem(labelKey,JSON.stringify(labels));}function mark(button,label){if(!who.value.trim()){alert('Enter reviewer');return;}localStorage.setItem(whoKey,who.value.trim());const s=button.closest('section'),c=cases[+s.dataset.index];labels[c.review_id]={...c,label,reviewer:who.value.trim(),review_seconds:Math.max(1,Math.round((Date.now()-(starts[c.review_id]||Date.now()))/1000))};s.querySelector('p').textContent='Reviewed: '+label;update();}function exportLabels(){const a=document.createElement('a'),text=current().map(JSON.stringify).join('\\n')+'\\n';a.href=URL.createObjectURL(new Blob([text],{type:'application/jsonl'}));a.download='r9_event_labels.jsonl';a.click();}const observer=new IntersectionObserver(es=>es.forEach(e=>{if(e.isIntersecting)starts[cases[+e.target.dataset.index].review_id]??=Date.now();}),{threshold:.5});document.querySelectorAll('section').forEach(s=>observer.observe(s));update();</script>"""

CARD_TEMPLATE = (
    '<section data-index="{index}"><h2>Case {number}</h2><div class="pair"><div>{left}</div><div>{right}</div></div>'
    '<button onclick="mark(this,\'same\')">Same</button><button onclick="mark(this,\'different\')">Different</button>'
    '<button onclick="mark(this,\'uncertain\')">Uncertain</button><p>Unreviewed</p></section>'
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--video", required=True, type=Path)
    parser.add_argument("--tracklets", required=True, type=Path)
    parser.add_argument("--churn", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--frames-per-side", type=int, default=3)
    parser.add_argument("--overlap-ioa", type=float, default=0.25)
    parser.add_argument("--scan-limit", type=int, default=15)
    return parser.parse_args()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def build_frame_index(rows: list[dict]) -> dict[tuple[int, int], list[dict]]:
    by_frame: dict[tuple[int, int], list[dict]] = {}
    for row in rows:
        key = (int(row.get("shot_id", 0)), int(row["frame_idx"]))
        by_frame.setdefault(key, []).append(row)
    return by_frame


def is_clean(row: dict, by_frame: dict[tuple[int, int], list[dict]], overlap_ioa: float) -> bool:
    """A row is clean when no other detection in the same frame crowds it.

    Uses the same symmetric IoA and threshold as analyze_overlap_track_churn.py
    (keep the two in sync) but applies them per row instead of per frame.
    """
    key = (int(row.get("shot_id", 0)), int(row["frame_idx"]))
    for other in by_frame.get(key, []):
        if other is row:
            continue
        if symmetric_ioa(row, other) >= overlap_ioa:
            return False
    return True


def pick_side(
    ordered_rows: list[dict],
    count: int,
    by_frame: dict[tuple[int, int], list[dict]],
    overlap_ioa: float,
    scan_limit: int,
) -> tuple[list[tuple[dict, bool]], bool]:
    """Pick up to ``count`` nearest clean rows, filling with nearest rows when scarce.

    Returns (picked rows with per-row clean flags, fallback_used). Fallback is
    true when fewer than ``count`` clean rows existed inside the scan limit.
    """
    picked: list[tuple[dict, bool]] = []
    for scanned, row in enumerate(ordered_rows):
        if len(picked) >= count or scanned >= scan_limit:
            break
        if is_clean(row, by_frame, overlap_ioa):
            picked.append((row, True))
    fallback = len(picked) < count
    if fallback:
        chosen = {id(row) for row, _ in picked}
        for row in ordered_rows:
            if len(picked) >= count:
                break
            if id(row) not in chosen:
                picked.append((row, is_clean(row, by_frame, overlap_ioa)))
    return picked, fallback or any(not clean for _, clean in picked)


def review_id_for(binding_sha: str, shot_id: int, tracklet_id: int, frame_idx: int) -> str:
    return "ev-" + hashlib.sha256(f"{binding_sha}\x1f{shot_id}\x1f{tracklet_id}\x1f{frame_idx}".encode()).hexdigest()[:16]


def render_page(blind: list[dict], binding_sha: str) -> str:
    cards = []
    for index, row in enumerate(blind):
        left = "".join(f'<img src="{html.escape(item["path"], quote=True)}">' for item in row["evidence"] if item["side"] == "left")
        right = "".join(f'<img src="{html.escape(item["path"], quote=True)}">' for item in row["evidence"] if item["side"] == "right")
        cards.append(CARD_TEMPLATE.format(index=index, number=index + 1, left=left, right=right))
    payload = json.dumps(blind, ensure_ascii=False, separators=(",", ":")).replace("</", "<\\/")
    return PAGE_TEMPLATE.replace("__CARDS__", "".join(cards)).replace("__PAYLOAD__", payload).replace("__NS__", binding_sha[:16])


def assert_blind(blind: list[dict], page: str) -> None:
    serialized = json.dumps(blind, sort_keys=True) + page
    for token in FORBIDDEN_BLIND_TOKENS:
        if token in serialized:
            raise AssertionError(f"blind material leaks private audit metadata: {token}")


def crop_row(cap, row: dict, output: Path) -> None:
    """Write a padded crop with the detection box outlined, mirroring the R9
    blind-review crop conventions (24px padding, 2px green rectangle, JPEG)."""
    import cv2

    cap.set(cv2.CAP_PROP_POS_FRAMES, int(row["frame_idx"]))
    ok, frame = cap.read()
    if not ok:
        raise RuntimeError(f"cannot decode video frame {row['frame_idx']}")
    height, width = frame.shape[:2]
    x1, y1 = max(0, int(row["x1"]) - CROP_PADDING), max(0, int(row["y1"]) - CROP_PADDING)
    x2, y2 = min(width, int(row["x2"]) + CROP_PADDING), min(height, int(row["y2"]) + CROP_PADDING)
    if x2 <= x1 or y2 <= y1:
        raise ValueError(f"empty crop at frame {row['frame_idx']}")
    image = frame[y1:y2, x1:x2].copy()
    cv2.rectangle(image, (int(row["x1"]) - x1, int(row["y1"]) - y1), (int(row["x2"]) - x1, int(row["y2"]) - y1), (0, 255, 0), 2)
    output.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(output), image):
        raise RuntimeError(f"cannot write crop {output}")


def main() -> int:
    args = parse_args()
    if args.frames_per_side < 1:
        raise ValueError("frames per side must be positive")

    rows = read_jsonl(args.tracklets)
    churn = json.loads(args.churn.read_text())
    script_sha = sha256_file(Path(__file__).resolve())
    inputs = {
        "video": {"path": str(args.video), "sha256": sha256_file(args.video)},
        "tracklets": {"path": str(args.tracklets), "sha256": sha256_file(args.tracklets)},
        "churn": {"path": str(args.churn), "sha256": sha256_file(args.churn)},
    }
    binding_core = {
        "schema_version": SCHEMA_VERSION,
        "script": {"path": "courtstate/experiments/hota_eval/build_overlap_jump_review.py", "sha256": script_sha},
        "inputs": inputs,
        "params": {
            "event_kind": EVENT_KIND,
            "frames_per_side": args.frames_per_side,
            "overlap_ioa": args.overlap_ioa,
            "scan_limit": args.scan_limit,
        },
    }
    binding_sha = hashlib.sha256(json.dumps(binding_core, sort_keys=True).encode()).hexdigest()

    events = sorted(
        (event for event in churn.get("diagnostic_events", []) if event["kind"] == EVENT_KIND),
        key=lambda event: (event["shot_id"], event["tracklet_id"], event["frame_idx"]),
    )
    if not events:
        raise ValueError(f"no {EVENT_KIND} events in {args.churn}")

    by_frame = build_frame_index(rows)
    by_track: dict[tuple[int, int], list[dict]] = {}
    for row in rows:
        key = (int(row.get("shot_id", 0)), int(row.get("tracklet_id", row["obj_id"])))
        by_track.setdefault(key, []).append(row)
    for track_rows in by_track.values():
        track_rows.sort(key=lambda row: int(row["frame_idx"]))

    import cv2

    cap = cv2.VideoCapture(str(args.video))
    if not cap.isOpened():
        raise RuntimeError(f"cannot open bound video {args.video}")
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    package = args.output / "reviewer-package"
    blind: list[dict] = []
    private: list[dict] = []
    skipped: list[dict] = []
    try:
        for order, event in enumerate(events, 1):
            shot_id = int(event["shot_id"])
            tracklet_id = int(event["tracklet_id"])
            frame_idx = int(event["frame_idx"])
            if frame_idx >= frame_count:
                skipped.append({**event, "reason": f"frame beyond video length {frame_count}"})
                continue
            track_rows = by_track.get((shot_id, tracklet_id))
            if not track_rows:
                skipped.append({**event, "reason": "tracklet rows missing"})
                continue
            frames = [int(row["frame_idx"]) for row in track_rows]
            landing = bisect.bisect_left(frames, frame_idx)
            if landing == 0:
                skipped.append({**event, "reason": "no pre-event rows"})
                continue
            left_rows, left_fallback = pick_side(
                list(reversed(track_rows[:landing])), args.frames_per_side, by_frame, args.overlap_ioa, args.scan_limit
            )
            right_rows, right_fallback = pick_side(
                track_rows[landing:], args.frames_per_side, by_frame, args.overlap_ioa, args.scan_limit
            )
            review_id = review_id_for(binding_sha, shot_id, tracklet_id, frame_idx)
            visible_evidence, private_evidence = [], []
            for side, picked in (("left", left_rows), ("right", right_rows)):
                for index, (row, clean) in enumerate(picked, 1):
                    relative = Path("crops") / review_id / f"{side}_{index:02d}.jpg"
                    crop_row(cap, row, package / relative)
                    visible_evidence.append({"side": side, "path": relative.as_posix()})
                    private_evidence.append(
                        {
                            "side": side,
                            "path": relative.as_posix(),
                            "frame_idx": int(row["frame_idx"]),
                            "clean": clean,
                            "crop_sha256": sha256_file(package / relative),
                        }
                    )
            blind.append(
                {
                    "review_id": review_id,
                    "review_order": order,
                    "evidence": visible_evidence,
                    "label": None,
                    "reviewer": None,
                    "review_seconds": None,
                    "notes": "",
                }
            )
            private.append(
                {
                    **event,
                    "review_id": review_id,
                    "review_order": order,
                    "jump_pair": {"previous_frame_idx": frames[landing - 1], "landing_frame_idx": frames[landing]},
                    "left_fallback": left_fallback,
                    "right_fallback": right_fallback,
                    "evidence": private_evidence,
                }
            )
    finally:
        cap.release()

    if not blind:
        raise RuntimeError("no reviewable events after skips")

    page = render_page(blind, binding_sha)
    assert_blind(blind, page)

    package.mkdir(parents=True, exist_ok=True)
    (package / "review.html").write_text(page)
    items_text = "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in blind)
    (package / "review_items.jsonl").write_text(items_text)

    sha_lines = []
    for path in sorted(package.rglob("*")):
        if path.is_file():
            sha_lines.append(f"{sha256_file(path)}  {path}")
    (args.output / "reviewer-package.sha256").write_text("\n".join(sha_lines) + "\n")

    binding = {
        **binding_core,
        "binding_sha256": binding_sha,
        "events_total": len(events),
        "events_packaged": len(blind),
        "events_skipped": skipped,
        "excluded_kinds": sorted({event["kind"] for event in churn.get("diagnostic_events", []) if event["kind"] != EVENT_KIND}),
    }
    (args.output / "binding.json").write_text(json.dumps(binding, ensure_ascii=False, indent=2) + "\n")
    with (args.output / "events.jsonl").open("w") as handle:
        for row in private:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")

    for line in sha_lines:
        digest, _, path = line.partition("  ")
        if sha256_file(Path(path)) != digest:
            raise RuntimeError(f"post-write checksum mismatch: {path}")
    (args.output / "stage.done").write_text(json.dumps({"binding_sha256": binding_sha, "events_packaged": len(blind)}) + "\n")
    print(json.dumps({"binding_sha256": binding_sha, "events_packaged": len(blind), "events_skipped": len(skipped)}, ensure_ascii=False), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
