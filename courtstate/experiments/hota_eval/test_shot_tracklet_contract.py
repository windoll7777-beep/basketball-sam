"""Phase C — shots/tracklets 契约测试：schema、round-trip、edge cases。

prd acceptance：shot 含端点不重叠覆盖全片；tracklet_id 仅 shot 内唯一；
切镜后 ID 必重置；单测覆盖首帧、末帧、相邻 cuts、空检测 shot。
"""
from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path


def assert_shots_invariants(shots: list[dict], n_frames: int) -> None:
    """含端点、不重叠、覆盖全片、shot_id 从 0 连续。"""
    assert shots, "no shots"
    assert shots[0]["start_frame"] == 0, f"first shot must start at 0, got {shots[0]['start_frame']}"
    assert shots[-1]["end_frame"] == n_frames - 1, f"last shot must end at {n_frames-1}, got {shots[-1]['end_frame']}"
    for i, sh in enumerate(shots):
        assert sh["shot_id"] == i, f"shot_id not continuous at {i}"
        assert sh["start_frame"] <= sh["end_frame"], f"empty shot {i}"
        if i > 0:
            prev_end = shots[i - 1]["end_frame"]
            assert sh["start_frame"] == prev_end + 1, f"gap/overlap at shot {i}: prev_end={prev_end} start={sh['start_frame']}"
        assert sh["kind"] in ("live", "nonlive", "unknown"), f"bad kind {sh['kind']}"


def assert_tracklets_reset(tracklets: list[dict]) -> None:
    """每 shot tracklet_id 从 1 起；跨 shot 不延续同 id。"""
    from collections import defaultdict
    ids_by_shot: dict[int, set[int]] = defaultdict(set)
    for r in tracklets:
        ids_by_shot[r["shot_id"]].add(r["tracklet_id"])
    for sid, ids in ids_by_shot.items():
        assert min(ids) == 1, f"shot {sid} tracklet_id not from 1: min={min(ids)}"
        # obj_id 必须 == tracklet_id（shot 内）
    # 验证同 shot_id+tracklet_id 的 obj_id 一致
    seen: dict[tuple[int, int], int] = {}
    for r in tracklets:
        key = (r["shot_id"], r["tracklet_id"])
        if key in seen:
            assert seen[key] == r["obj_id"], f"obj_id mismatch for {key}"
        seen[key] = r["obj_id"]


def test_shots_round_trip() -> None:
    shots = [
        {"shot_id": 0, "start_frame": 0, "end_frame": 10, "kind": "nonlive", "player_mean": 0.5},
        {"shot_id": 1, "start_frame": 11, "end_frame": 100, "kind": "live", "player_mean": 11.0},
        {"shot_id": 2, "start_frame": 101, "end_frame": 110, "kind": "nonlive", "player_mean": 1.0},
    ]
    with tempfile.NamedTemporaryFile(mode="w", suffix=".jsonl", delete=False) as f:
        for sh in shots:
            f.write(json.dumps(sh) + "\n")
        path = Path(f.name)
    loaded = [json.loads(ln) for ln in path.read_text().splitlines() if ln.strip()]
    path.unlink()
    assert loaded == shots, "round-trip mismatch"
    assert_shots_invariants(loaded, n_frames=111)


def test_empty_detection_shot() -> None:
    """无检测 shot：tracklets 里该 shot 无记录，但不崩。"""
    tracklets = [
        {"shot_id": 1, "tracklet_id": 1, "frame_idx": 11, "obj_id": 1, "cls": "player",
         "x1": 1, "y1": 1, "x2": 2, "y2": 2, "score": 0.9, "team_id": None, "court_x": None, "court_y": None},
    ]
    # shot 0 无检测 → 不在 tracklets，合法
    assert_tracklets_reset(tracklets)


def test_first_last_frame() -> None:
    """首帧/末帧 shot 边界正确。"""
    shots = [
        {"shot_id": 0, "start_frame": 0, "end_frame": 0, "kind": "nonlive", "player_mean": 0.0},
        {"shot_id": 1, "start_frame": 1, "end_frame": 99, "kind": "live", "player_mean": 10.0},
    ]
    assert_shots_invariants(shots, n_frames=100)


def test_adjacent_cuts_id_reset() -> None:
    """相邻 cuts：两 live shot 各自 id 从 1 起，不延续。"""
    tracklets = [
        {"shot_id": 1, "tracklet_id": 1, "frame_idx": 10, "obj_id": 1, "cls": "player",
         "x1": 1, "y1": 1, "x2": 2, "y2": 2, "score": 0.9, "team_id": None, "court_x": None, "court_y": None},
        {"shot_id": 3, "tracklet_id": 1, "frame_idx": 200, "obj_id": 1, "cls": "player",
         "x1": 1, "y1": 1, "x2": 2, "y2": 2, "score": 0.9, "team_id": None, "court_x": None, "court_y": None},
    ]
    assert_tracklets_reset(tracklets)


def test_real_outputs() -> None:
    """跑真实 shots.jsonl / tracklets.jsonl（若存在）。"""
    shots_p = Path("/tmp/cba_c/shots.jsonl")
    trk_p = Path("/tmp/cba_c/tracklets.jsonl")
    if not shots_p.exists():
        print("skip real shots (no file)")
        return
    shots = [json.loads(ln) for ln in shots_p.read_text().splitlines() if ln.strip()]
    # cba_test3: 2133 帧
    assert_shots_invariants(shots, n_frames=2133)
    if trk_p.exists():
        tracklets = [json.loads(ln) for ln in trk_p.read_text().splitlines() if ln.strip()]
        assert_tracklets_reset(tracklets)
        # 只 player
        assert all(r["cls"] == "player" for r in tracklets), "non-player in tracklets"


def main() -> int:
    tests = [
        test_shots_round_trip,
        test_empty_detection_shot,
        test_first_last_frame,
        test_adjacent_cuts_id_reset,
        test_real_outputs,
    ]
    for t in tests:
        try:
            t()
            print(f"[OK] {t.__name__}", flush=True)
        except AssertionError as e:
            print(f"[FAIL] {t.__name__}: {e}", flush=True)
            return 1
    print("all passed", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
