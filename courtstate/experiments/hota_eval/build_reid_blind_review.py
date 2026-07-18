"""Build deterministic, checksum-bound multi-game R9 blind review material."""
from __future__ import annotations

import argparse
import hashlib
import html
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import cv2

SCHEMA_VERSION = 2
INVARIANT_FIELDS = (
    "allowed", "hard_rejection", "gap_frames", "evidence_mode",
    "evidence_cost", "temporal_gap_cost",
)
DECISIONS = {"accepted", "uncertain", "different", "rejected"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binding-manifest", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--seed", type=int, default=20260719)
    parser.add_argument("--continuation-count", type=int, default=100)
    parser.add_argument("--rejection-count", type=int, default=100)
    parser.add_argument("--review-frames-per-side", type=int, default=3)
    return parser.parse_args()


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows = []
    for number, line in enumerate(path.read_text().splitlines(), 1):
        if not line.strip():
            continue
        row = json.loads(line)
        if not isinstance(row, dict):
            raise ValueError(f"{path}:{number}: row must be an object")
        rows.append(row)
    if not rows:
        raise ValueError(f"{path}: no records")
    return rows


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    with path.open("w") as target:
        for row in rows:
            target.write(json.dumps(row, ensure_ascii=False, sort_keys=True, separators=(",", ":")) + "\n")


def resolve_bound_file(root: Path, spec: dict[str, Any], label: str) -> Path:
    if set(spec) < {"path", "sha256"}:
        raise ValueError(f"{label}: binding requires path and sha256")
    path = Path(str(spec["path"]))
    path = path if path.is_absolute() else root / path
    path = path.resolve()
    if not path.is_file():
        raise FileNotFoundError(f"{label}: {path}")
    if sha256(path) != str(spec["sha256"]):
        raise ValueError(f"{label}: checksum mismatch")
    return path


def validate_normalization(
    root: Path,
    game_id: str,
    tracklets_path: Path,
    provenance_path: Path,
) -> list[dict[str, Any]]:
    provenance = json.loads(provenance_path.read_text())
    mapping = provenance.get("mapping")
    if provenance.get("schema_version") != 1 or provenance.get("game_id") != game_id:
        raise ValueError(f"{game_id}: invalid normalization provenance")
    if mapping != {"source_frame_idx": "frame_idx", "video_frame_idx": "frame_idx"}:
        raise ValueError(f"{game_id}: unsupported normalization mapping")
    input_path = resolve_bound_file(root, provenance.get("input", {}), f"{game_id}/normalization-input")
    declared_output = resolve_bound_file(root, provenance.get("output", {}), f"{game_id}/normalization-output")
    if declared_output != tracklets_path.resolve():
        raise ValueError(f"{game_id}: normalization output path mismatch")
    raw_rows = read_jsonl(input_path)
    normalized_rows = read_jsonl(tracklets_path)
    if int(provenance.get("row_count", -1)) != len(raw_rows) or len(normalized_rows) != len(raw_rows):
        raise ValueError(f"{game_id}: normalization row-count mismatch")
    for index, (raw, normalized) in enumerate(zip(raw_rows, normalized_rows), 1):
        try:
            expected = {
                **raw,
                "game_id": game_id,
                "source_frame_idx": int(raw[mapping["source_frame_idx"]]),
                "video_frame_idx": int(raw[mapping["video_frame_idx"]]),
            }
        except KeyError as error:
            raise ValueError(f"{game_id}: normalization input row {index} lacks {error.args[0]}") from error
        if normalized != expected:
            raise ValueError(f"{game_id}: normalization replay mismatch at row {index}")
    return normalized_rows


def tracklet_key(row: dict[str, Any]) -> str:
    if row.get("tracklet_key") is not None:
        return str(row["tracklet_key"])
    if row.get("shot_id") is None or row.get("tracklet_id") is None:
        raise ValueError("tracklet lacks tracklet_key or shot_id/tracklet_id")
    return f"{row['shot_id']}:{row['tracklet_id']}"


def reviewed_ranges(game: dict[str, Any]) -> dict[str, tuple[int, int, int, int]]:
    ranges: dict[str, tuple[int, int, int, int]] = {}
    for row in game.get("reviewed_shot_ranges", []):
        shot = str(row["shot_id"])
        if shot in ranges:
            raise ValueError(f"{game['game_id']}: duplicate reviewed shot {shot}")
        source_start, source_end = int(row["start_source_frame_idx"]), int(row["end_source_frame_idx"])
        video_start, video_end = int(row["start_video_frame_idx"]), int(row["end_video_frame_idx"])
        if source_end < source_start or video_end < video_start or video_start < 0:
            raise ValueError(f"{game['game_id']}: invalid reviewed range {shot}")
        ranges[shot] = (source_start, source_end, video_start, video_end)
    if not ranges:
        raise ValueError(f"{game['game_id']}: no reviewed shot ranges")
    return ranges


def index_tracklets(rows: list[dict[str, Any]], game_id: str, ranges: dict[str, tuple[int, int, int, int]]) -> dict[str, list[dict[str, Any]]]:
    indexed: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        key, shot = tracklet_key(row), str(row.get("shot_id"))
        if row.get("game_id") != game_id:
            raise ValueError(f"{game_id}: tracklet {key} has wrong/missing game_id")
        if shot not in ranges:
            raise ValueError(f"{game_id}: tracklet {key} is outside reviewed shots")
        for field in ("source_frame_idx", "video_frame_idx", "x1", "y1", "x2", "y2"):
            if field not in row:
                raise ValueError(f"{game_id}: tracklet {key} lacks {field}")
        source_frame = int(row["source_frame_idx"])
        video_frame = int(row["video_frame_idx"])
        if not ranges[shot][0] <= source_frame <= ranges[shot][1]:
            raise ValueError(f"{game_id}: tracklet {key} frame outside reviewed range")
        if not ranges[shot][2] <= video_frame <= ranges[shot][3]:
            raise ValueError(f"{game_id}: tracklet {key} video frame outside reviewed range")
        if float(row["x2"]) <= float(row["x1"]) or float(row["y2"]) <= float(row["y1"]):
            raise ValueError(f"{game_id}: tracklet {key} has invalid box")
        indexed[key].append(row)
    for key, values in indexed.items():
        values.sort(key=lambda row: int(row["source_frame_idx"]))
        coordinates = [(int(row["source_frame_idx"]), int(row["video_frame_idx"])) for row in values]
        if len(coordinates) != len(set(coordinates)):
            raise ValueError(f"{game_id}: tracklet {key} has duplicate coordinates")
    return dict(indexed)


def pair_identity(row: dict[str, Any]) -> tuple[str, str, str]:
    try:
        left, right = str(row["left_tracklet_key"]), str(row["right_tracklet_key"])
    except KeyError as error:
        raise ValueError(f"edge lacks {error.args[0]}") from error
    if left == right:
        raise ValueError(f"self edge {left}")
    return str(row.get("pair_key", f"{left}\x1f{right}")), left, right


def index_edges(rows: list[dict[str, Any]], tracklets: dict[str, list[dict[str, Any]]], game_id: str, variant: str) -> dict[str, dict[str, Any]]:
    output: dict[str, dict[str, Any]] = {}
    for row in rows:
        key, left, right = pair_identity(row)
        if key in output:
            raise ValueError(f"{game_id}/{variant}: duplicate pair_key {key}")
        if left not in tracklets or right not in tracklets:
            raise ValueError(f"{game_id}/{variant}: missing referenced tracklet")
        if row.get("game_id") not in (None, game_id):
            raise ValueError(f"{game_id}/{variant}: edge game mismatch")
        if not isinstance(row.get("allowed"), bool):
            raise ValueError(f"{game_id}/{variant}: allowed must be boolean")
        if str(row.get("decision", "")) not in DECISIONS:
            raise ValueError(f"{game_id}/{variant}: missing/unsupported decision")
        left_shot = str(tracklets[left][0]["shot_id"])
        right_shot = str(tracklets[right][0]["shot_id"])
        if left_shot != right_shot:
            if row["allowed"] is not False or row.get("hard_rejection") != "cross_shot_reset":
                raise ValueError(f"{game_id}/{variant}: unsafe cross-shot pair {key}")
        output[key] = row
    return output


def invariant_value(row: dict[str, Any], field: str) -> Any:
    value = row.get(field)
    return float(value) if isinstance(value, (int, float)) and not isinstance(value, bool) else value


def paired_edges(a_rows: list[dict[str, Any]], b_rows: list[dict[str, Any]], tracklets: dict[str, list[dict[str, Any]]], game_id: str) -> list[tuple[str, dict[str, Any], dict[str, Any]]]:
    a_index = index_edges(a_rows, tracklets, game_id, "A")
    b_index = index_edges(b_rows, tracklets, game_id, "B")
    if set(a_index) != set(b_index):
        raise ValueError(f"{game_id}: A/B pair-key mismatch")
    pairs = []
    for key in sorted(a_index):
        a_row, b_row = a_index[key], b_index[key]
        if pair_identity(a_row)[1:] != pair_identity(b_row)[1:]:
            raise ValueError(f"{game_id}: A/B endpoint direction mismatch for {key}")
        for field in INVARIANT_FIELDS:
            if invariant_value(a_row, field) != invariant_value(b_row, field):
                raise ValueError(f"{game_id}: frozen invariant drift for {key}: {field}")
        _, left, right = pair_identity(a_row)
        if str(tracklets[left][0]["shot_id"]) != str(tracklets[right][0]["shot_id"]):
            # Reset evidence is fully paired and validated above, then excluded
            # from the within-shot identity review candidate pool.
            continue
        pairs.append((key, a_row, b_row))
    return pairs


def quality_flags(rows: list[dict[str, Any]], game_id: str) -> dict[str, set[str]]:
    flags: dict[str, set[str]] = defaultdict(set)
    for row in rows:
        if row.get("game_id") not in (None, game_id):
            raise ValueError(f"{game_id}: quality sample game mismatch")
        key = str(row.get("tracklet_key", ""))
        if not key and row.get("positive_group_key"):
            # Current SAM quality artifacts use ``shotN:trackletM``.
            key = str(row["positive_group_key"]).replace("shot", "").replace("tracklet", "")
        if not key and row.get("shot_id") is not None and row.get("source_tracklet_id") is not None:
            key = f"{row['shot_id']}:{row['source_tracklet_id']}"
        if not key:
            raise ValueError(f"{game_id}: quality sample lacks a tracklet identity")
        labels = row.get("quality_labels", row.get("labels", row.get("quality_label", [])))
        if isinstance(labels, str):
            labels = [labels]
        for label in labels if isinstance(labels, list) else []:
            normalized = str(label).lower().replace("-", "_")
            if "occlu" in normalized:
                flags[key].add("occlusion")
            if "multi" in normalized or "crowd" in normalized:
                flags[key].add("multi_person")
    return flags


def reliable_team(rows: list[dict[str, Any]]) -> str | None:
    if len(rows) < 5:
        return None
    votes = []
    for row in rows:
        value = row.get("team_id") or row.get("team")
        if value not in (None, "") and float(row.get("team_confidence", 1.0)) >= 0.8:
            votes.append(str(value))
    if not votes:
        return None
    team, count = Counter(votes).most_common(1)[0]
    return team if count / len(votes) >= 0.8 else None


def has_internal_gap(rows: list[dict[str, Any]]) -> bool:
    frames = [int(row["source_frame_idx"]) for row in rows]
    return any(right - left > 1 for left, right in zip(frames, frames[1:]))


def boundary_transition(rows: list[dict[str, Any]]) -> bool:
    states = []
    for row in rows:
        state = row.get("court_inside")
        if state is None and row.get("court_region") in {"inside", "outside"}:
            state = row["court_region"] == "inside"
        if state is not None:
            states.append(bool(state))
    return bool(states and states[0] != states[-1]) or any(bool(row.get("court_boundary")) for row in rows)


def candidate_flags(a_row: dict[str, Any], left: list[dict[str, Any]], right: list[dict[str, Any]], quality: dict[str, set[str]], fps: float, long_gap_seconds: float) -> list[str]:
    left_key, right_key = tracklet_key(left[0]), tracklet_key(right[0])
    flags = set(quality.get(left_key, set())) | set(quality.get(right_key, set()))
    if has_internal_gap(left) or has_internal_gap(right):
        flags.add("occlusion")
    left_team, right_team = reliable_team(left), reliable_team(right)
    if not bool(a_row["allowed"]) and left_team is not None and left_team == right_team:
        flags.add("hard_same_team")
    left_end, right_start = int(left[-1]["source_frame_idx"]), int(right[0]["source_frame_idx"])
    overlap = right_start <= left_end or str(a_row.get("hard_rejection")) in {"time_order", "overlap"}
    if overlap:
        flags.add("overlap_time_order")
    # Hard-rejected edges often return before serializing gap_frames. Derive the
    # immutable interval from the bound tracklet coordinates instead.
    gap_seconds = max(0, right_start - left_end) / fps
    flags.add("long_gap" if gap_seconds >= long_gap_seconds else "short_gap")
    def court_state(row: dict[str, Any]) -> bool | None:
        if row.get("court_inside") is not None:
            return bool(row["court_inside"])
        if row.get("court_region") in {"inside", "outside"}:
            return row["court_region"] == "inside"
        return None

    endpoint_states = (court_state(left[-1]), court_state(right[0]))
    if boundary_transition(left) or boundary_transition(right) or (None not in endpoint_states and endpoint_states[0] != endpoint_states[1]):
        flags.add("court_boundary")
    return sorted(flags)


def build_game_pool(game_id: str, fps: float, pairs: list[tuple[str, dict[str, Any], dict[str, Any]]], tracklets: dict[str, list[dict[str, Any]]], quality: dict[str, set[str]], long_gap_seconds: float) -> list[dict[str, Any]]:
    pool = []
    for pair_key, a_row, b_row in pairs:
        _, left_key, right_key = pair_identity(a_row)
        flags = candidate_flags(a_row, tracklets[left_key], tracklets[right_key], quality, fps, long_gap_seconds)
        kind = "continuation" if bool(a_row["allowed"]) else "rejection"
        immutable_stratum = kind + ":" + ("+".join(flags) or "plain")
        pool.append({
            "game_id": game_id, "source_fps": fps, "pair_key": pair_key,
            "left_tracklet_key": left_key, "right_tracklet_key": right_key,
            "review_kind": kind, "candidate_flags": flags,
            "selection_stratum": immutable_stratum,
            "a_decision": a_row["decision"], "b_decision": b_row["decision"],
        })
    return pool


def rank(seed: int, namespace: str, row: dict[str, Any]) -> str:
    return hashlib.sha256(f"{seed}\x1f{namespace}\x1f{row['game_id']}\x1f{row['pair_key']}".encode()).hexdigest()


def select(pool: list[dict[str, Any]], kind: str, count: int, seed: int) -> list[dict[str, Any]]:
    candidates = [row for row in pool if row["review_kind"] == kind]
    if len(candidates) < count:
        raise ValueError(f"{kind}: need {count}, found {len(candidates)}")
    strata: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in candidates:
        key = f"{row['game_id']}|{row['source_fps']:.6g}|{row['selection_stratum']}"
        strata[key].append(row)
    for rows in strata.values():
        rows.sort(key=lambda row: rank(seed, kind, row))
    selected = []
    while len(selected) < count:
        for name in sorted(strata):
            if strata[name] and len(selected) < count:
                selected.append(strata[name].pop(0))
    return selected


def coverage_tags(row: dict[str, Any]) -> set[str]:
    tags = set(row["candidate_flags"])
    tags |= {f"game:{row['game_id']}", f"fps:{row['source_fps']:.6g}", f"kind:{row['review_kind']}"}
    return tags


def validate_required_coverage(selected: list[dict[str, Any]], requirements: dict[str, Any]) -> dict[str, int]:
    counts: Counter[str] = Counter()
    for row in selected:
        counts.update(coverage_tags(row))
    for tag, minimum in requirements.items():
        if counts[str(tag)] < int(minimum):
            raise ValueError(f"required stratum {tag!r}: need {minimum}, selected {counts[str(tag)]}")
    return dict(sorted(counts.items()))


def sample_endpoint(rows: list[dict[str, Any]], count: int, side: str) -> list[dict[str, Any]]:
    if count < 1:
        raise ValueError("review frames per side must be positive")
    return rows[-count:] if side == "left" else rows[:count]


def crop(cap: cv2.VideoCapture, row: dict[str, Any], output: Path) -> None:
    cap.set(cv2.CAP_PROP_POS_FRAMES, int(row["video_frame_idx"]))
    ok, frame = cap.read()
    if not ok:
        raise RuntimeError("cannot decode bound video frame")
    height, width = frame.shape[:2]
    x1, y1 = max(0, int(row["x1"]) - 24), max(0, int(row["y1"]) - 24)
    x2, y2 = min(width, int(row["x2"]) + 24), min(height, int(row["y2"]) + 24)
    if x2 <= x1 or y2 <= y1:
        raise ValueError("empty crop")
    image = frame[y1:y2, x1:x2].copy()
    cv2.rectangle(image, (int(row["x1"]) - x1, int(row["y1"]) - y1), (int(row["x2"]) - x1, int(row["y2"]) - y1), (0, 255, 0), 2)
    output.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(output), image):
        raise RuntimeError("cannot write crop")


def render(selected: list[dict[str, Any]], contexts: dict[str, dict[str, Any]], output: Path, count: int, binding_sha: str) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    blind, private = [], []
    caps: dict[str, cv2.VideoCapture] = {}
    try:
        for order, row in enumerate(selected, 1):
            context = contexts[row["game_id"]]
            if row["game_id"] not in caps:
                caps[row["game_id"]] = cv2.VideoCapture(str(context["video"]))
            cap = caps[row["game_id"]]
            if not cap.isOpened():
                raise RuntimeError(f"cannot open bound video for {row['game_id']}")
            review_id = "r9-" + hashlib.sha256(f"{binding_sha}\x1f{row['game_id']}\x1f{row['pair_key']}".encode()).hexdigest()[:16]
            visible_evidence, private_evidence = [], []
            for side, key in (("left", row["left_tracklet_key"]), ("right", row["right_tracklet_key"])):
                for index, sample in enumerate(sample_endpoint(context["tracklets"][key], count, side), 1):
                    relative = Path("crops") / review_id / f"{side}_{index:02d}.jpg"
                    crop(cap, sample, output / relative)
                    visible_evidence.append({"side": side, "path": relative.as_posix()})
                    private_evidence.append({"side": side, "path": relative.as_posix(), "source_frame_idx": int(sample["source_frame_idx"]), "video_frame_idx": int(sample["video_frame_idx"])})
            blind.append({"review_id": review_id, "review_order": order, "evidence": visible_evidence, "label": None, "reviewer": None, "review_seconds": None, "notes": ""})
            private.append({**row, "review_id": review_id, "review_order": order, "evidence": private_evidence})
    finally:
        for cap in caps.values():
            cap.release()
    return blind, private


def write_html(rows: list[dict[str, Any]], output: Path, binding_sha: str) -> None:
    cards = []
    for index, row in enumerate(rows):
        left = "".join(f'<img src="{html.escape(item["path"], quote=True)}">' for item in row["evidence"] if item["side"] == "left")
        right = "".join(f'<img src="{html.escape(item["path"], quote=True)}">' for item in row["evidence"] if item["side"] == "right")
        cards.append(f'<section data-index="{index}"><h2>Case {index + 1}</h2><div class="pair"><div>{left}</div><div>{right}</div></div><button onclick="mark(this,\'same\')">Same</button><button onclick="mark(this,\'different\')">Different</button><button onclick="mark(this,\'uncertain\')">Uncertain</button><p>Unreviewed</p></section>')
    payload = json.dumps(rows, ensure_ascii=False, separators=(",", ":")).replace("</", "<\\/")
    namespace = binding_sha[:16]
    page = """<!doctype html><meta charset=utf-8><title>R9 blind review</title><style>body{background:#111;color:#eee;font-family:sans-serif}header{position:sticky;top:0;background:#222;padding:10px}.pair{display:grid;grid-template-columns:1fr 1fr;gap:12px}.pair div{display:flex;gap:6px}.pair img{max-width:32%;max-height:300px}section{border:2px solid #555;margin:16px;padding:12px}button,input{font-size:16px;margin:8px;padding:8px}</style><header>Reviewer <input id=reviewer><button onclick=exportLabels()>Export</button><span id=progress></span></header>""" + "".join(cards) + f"""<script>const cases={payload},ids=new Set(cases.map(c=>c.review_id)),labelKey='r9labels:{namespace}',whoKey='r9who:{namespace}',stored=JSON.parse(localStorage.getItem(labelKey)||'{{}}'),labels=Object.fromEntries(Object.entries(stored).filter(([id])=>ids.has(id))),starts={{}},who=document.getElementById('reviewer');who.value=localStorage.getItem(whoKey)||'';function current(){{return Object.values(labels).filter(row=>ids.has(row.review_id));}}function update(){{document.getElementById('progress').textContent=' Reviewed '+current().length+'/'+cases.length;localStorage.setItem(labelKey,JSON.stringify(labels));}}function mark(button,label){{if(!who.value.trim()){{alert('Enter reviewer');return;}}localStorage.setItem(whoKey,who.value.trim());const s=button.closest('section'),c=cases[+s.dataset.index];labels[c.review_id]={{...c,label,reviewer:who.value.trim(),review_seconds:Math.max(1,Math.round((Date.now()-(starts[c.review_id]||Date.now()))/1000))}};s.querySelector('p').textContent='Reviewed: '+label;update();}}function exportLabels(){{const a=document.createElement('a'),text=current().map(JSON.stringify).join('\\n')+'\\n';a.href=URL.createObjectURL(new Blob([text],{{type:'application/jsonl'}}));a.download='r9_blind_labels.jsonl';a.click();}}const observer=new IntersectionObserver(es=>es.forEach(e=>{{if(e.isIntersecting)starts[cases[+e.target.dataset.index].review_id]??=Date.now();}}),{{threshold:.5}});document.querySelectorAll('section').forEach(s=>observer.observe(s));update();</script>"""
    (output / "review.html").write_text(page)


def assert_blind(rows: list[dict[str, Any]], page: str) -> None:
    forbidden = ("pair_key", "game_id", "source_fps", "source_frame", "video_frame", "decision", "candidate_flags", "selection_stratum", "allowed", "hard_rejection")
    serialized = json.dumps(rows, sort_keys=True) + page
    if any(token in serialized for token in forbidden):
        raise AssertionError("blind material leaks private audit metadata")
    if any(any(char.isdigit() for char in Path(item["path"]).stem.split("_")[-1]) and "_f" in Path(item["path"]).stem for row in rows for item in row["evidence"]):
        raise AssertionError("crop filename leaks source coordinates")


def load_binding(path: Path) -> tuple[dict[str, Any], dict[str, dict[str, Any]], list[dict[str, Any]]]:
    manifest = json.loads(path.read_text())
    if manifest.get("schema_version") != SCHEMA_VERSION:
        raise ValueError(f"binding schema_version must be {SCHEMA_VERSION}")
    contract = manifest.get("frame_coordinate_contract")
    if contract != {"source": "source_frame_idx", "video": "video_frame_idx", "scope": "same_game_same_shot"}:
        raise ValueError("unsupported frame coordinate contract")
    if "long_gap_seconds" not in manifest or float(manifest["long_gap_seconds"]) <= 0:
        raise ValueError("binding must freeze a positive long_gap_seconds")
    requirements = manifest.get("required_strata_minimums")
    if not isinstance(requirements, dict) or not requirements:
        raise ValueError("binding must declare non-empty required_strata_minimums")
    if any(int(value) < 0 for value in requirements.values()):
        raise ValueError("required strata minimums must be non-negative")
    root, contexts, pool = path.parent, {}, []
    for game in manifest.get("games", []):
        game_id, fps = str(game["game_id"]), float(game["source_fps"])
        if game_id in contexts or fps <= 0:
            raise ValueError("duplicate game_id or invalid fps")
        video = resolve_bound_file(root, game["video"], f"{game_id}/video")
        tracklets_path = resolve_bound_file(root, game["tracklets"], f"{game_id}/tracklets")
        provenance_path = resolve_bound_file(root, game["normalization_provenance"], f"{game_id}/normalization")
        normalized_rows = validate_normalization(root, game_id, tracklets_path, provenance_path)
        a_path = resolve_bound_file(root, game["edge_evidence_a"], f"{game_id}/A")
        b_path = resolve_bound_file(root, game["edge_evidence_b"], f"{game_id}/B")
        ranges = reviewed_ranges(game)
        tracklets = index_tracklets(normalized_rows, game_id, ranges)
        quality: dict[str, set[str]] = {}
        quality_path = None
        if game.get("quality_samples"):
            quality_path = resolve_bound_file(root, game["quality_samples"], f"{game_id}/quality")
            quality = quality_flags(read_jsonl(quality_path), game_id)
        pairs = paired_edges(read_jsonl(a_path), read_jsonl(b_path), tracklets, game_id)
        contexts[game_id] = {"video": video, "tracklets": tracklets, "fps": fps, "ranges": ranges, "paths": {"tracklets": tracklets_path, "normalization": provenance_path, "A": a_path, "B": b_path, "quality": quality_path}}
        pool.extend(build_game_pool(game_id, fps, pairs, tracklets, quality, float(manifest["long_gap_seconds"])))
    if len(contexts) < 2:
        raise ValueError("combined binding requires at least two games")
    return manifest, contexts, pool


def main() -> int:
    args = parse_args()
    if args.output.exists() and any(args.output.iterdir()):
        raise FileExistsError(f"output is not empty: {args.output}")
    binding_sha = sha256(args.binding_manifest)
    manifest, contexts, pool = load_binding(args.binding_manifest)
    args.output.mkdir(parents=True, exist_ok=True)
    selected = select(pool, "continuation", args.continuation_count, args.seed) + select(pool, "rejection", args.rejection_count, args.seed)
    selected.sort(key=lambda row: rank(args.seed, "review-order", row))
    coverage = validate_required_coverage(selected, manifest.get("required_strata_minimums", {}))
    blind, private = render(selected, contexts, args.output, args.review_frames_per_side, binding_sha)
    write_jsonl(args.output / "candidate_pool.audit.jsonl", pool)
    write_jsonl(args.output / "selection.audit.jsonl", private)
    write_jsonl(args.output / "review_items.jsonl", blind)
    write_html(blind, args.output, binding_sha)
    assert_blind(blind, (args.output / "review.html").read_text())
    crops = {p.relative_to(args.output).as_posix(): sha256(p) for p in sorted((args.output / "crops").rglob("*.jpg"))}
    result = {
        "schema_version": SCHEMA_VERSION, "binding_manifest": str(args.binding_manifest.resolve()), "binding_manifest_sha256": binding_sha,
        "seed": args.seed, "selection_rule": "round-robin game+fps+immutable-stratum; SHA256 rank and review order",
        "long_gap_seconds": float(manifest["long_gap_seconds"]),
        "requested": {"continuation": args.continuation_count, "rejection": args.rejection_count},
        "candidate_count": len(pool), "selected_count": len(selected), "required_strata_minimums": manifest.get("required_strata_minimums", {}), "selected_coverage": coverage,
        "game_distribution": dict(sorted(Counter(row["game_id"] for row in selected).items())),
        "fps_distribution": dict(sorted(Counter(f"{row['source_fps']:.6g}" for row in selected).items())),
        "selected_kind_distribution": dict(sorted(Counter(row["review_kind"] for row in selected).items())),
        "blind_contract": {"private_metadata_exposed": False, "labels": ["same", "different", "uncertain"], "required_fields": ["reviewer", "review_seconds"]},
        "crop_checksums": crops,
        "outputs": {name: sha256(args.output / name) for name in ("candidate_pool.audit.jsonl", "selection.audit.jsonl", "review_items.jsonl", "review.html")},
    }
    (args.output / "manifest.json").write_text(json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True) + "\n")
    print(json.dumps(result, ensure_ascii=False, sort_keys=True), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
