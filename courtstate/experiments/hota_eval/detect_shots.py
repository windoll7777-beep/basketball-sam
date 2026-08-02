"""Phase C — 切镜检测 + live/非live 分类 → shots.jsonl。

两步法：
1. PySceneDetect ContentDetector 找全部视觉 cut
2. 每 shot 用 RF-DETR player 数分类（player_mean >= LIVE_MIN_PLAYER → live）
3. 合并相邻同类 shot（连续 live 段内的 FP cut 不重置 ID）

输出 shots.jsonl：
  {"shot_id":0,"start_frame":0,"end_frame":24,"kind":"unknown","confidence":...,"player_mean":...}

start_frame/end_frame 含端点，shot 不重叠覆盖全片。

Env:
  SHOT_VIDEO        input video
  SHOT_DETECTIONS   detections.jsonl（含 player cls）
  SHOT_OUT          shots.jsonl 输出
  SHOT_THRESHOLD    ContentDetector threshold, default 27
  SHOT_LIVE_MIN     live 段 player_mean 下限, default 8
  SHOT_MIN_SCENE_LN shot 最小帧数, default 15
  SHOT_MERGE_ADJACENT 1=合并相邻同类 shot（历史默认）；0=保留所有 cut
"""
from __future__ import annotations

import json
import os
import sys
from collections import Counter
from pathlib import Path

VIDEO = Path(os.environ.get("SHOT_VIDEO", "input_video/cba_test3.mp4"))
DETECTIONS = Path(os.environ.get("SHOT_DETECTIONS", "/tmp/cba_c/det/cba_test3_detections.jsonl"))
OUT = Path(os.environ.get("SHOT_OUT", "/tmp/cba_c/shots.jsonl"))
THRESHOLD = float(os.environ.get("SHOT_THRESHOLD", "27"))
LIVE_MIN = float(os.environ.get("SHOT_LIVE_MIN", "8"))
MIN_SCENE_LN = int(os.environ.get("SHOT_MIN_SCENE_LN", "15"))
MERGE_ADJACENT = os.environ.get("SHOT_MERGE_ADJACENT", "1") in ("1", "true", "True")


def player_counts(detections: Path, n_frames: int) -> list[int]:
    """逐帧 player 数。"""
    cnt: Counter[int] = Counter()
    for line in detections.read_text().splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        if r.get("cls") == "player":
            cnt[int(r["frame_idx"])] += 1
    return [cnt.get(f, 0) for f in range(n_frames)]


def detect_scenes(video: Path) -> list[tuple[int, int]]:
    """PySceneDetect → [(start_frame, end_frame), ...]，含端点、不重叠、覆盖全片。"""
    from scenedetect import open_video, ContentDetector, SceneManager
    v = open_video(str(video))
    sm = SceneManager()
    sm.add_detector(ContentDetector(threshold=THRESHOLD, min_scene_len=MIN_SCENE_LN))
    sm.detect_scenes(video=v)
    scenes = sm.get_scene_list()
    if not scenes:
        # 全片无切点(如按 shot 边界预剪的单段素材):整片视为一个 scene。
        return [(0, v.duration.get_frames() - 1)]
    out = []
    for s, e in scenes:
        start = max(0, s.get_frames())
        end = min(e.get_frames() - 1, v.duration.get_frames() - 1)
        if end < start:
            continue
        out.append((start, end))
    return out


def classify(scenes: list[tuple[int, int]], player_by_frame: list[int]) -> list[dict]:
    """每 shot 算 player_mean → kind。"""
    out = []
    for sid, (s, e) in enumerate(scenes):
        cnts = player_by_frame[s : e + 1]
        mean = sum(cnts) / len(cnts) if cnts else 0
        kind = "live" if mean >= LIVE_MIN else "nonlive"
        out.append({
            "shot_id": sid,
            "start_frame": s,
            "end_frame": e,
            "kind": kind,
            "player_mean": round(mean, 2),
        })
    return out


def merge_adjacent(shots: list[dict]) -> list[dict]:
    """合并相邻同类 shot（连续 live / 连续 nonlive 各拼一段）。

    合并后 shot_id 重排，kind 保留，player_mean 加权平均。
    """
    merged: list[dict] = []
    for sh in shots:
        if merged and merged[-1]["kind"] == sh["kind"]:
            last = merged[-1]
            n1 = last["end_frame"] - last["start_frame"] + 1
            n2 = sh["end_frame"] - sh["start_frame"] + 1
            last["end_frame"] = sh["end_frame"]
            last["player_mean"] = round(
                (last["player_mean"] * n1 + sh["player_mean"] * n2) / (n1 + n2), 2
            )
        else:
            merged.append(dict(sh))
    for sid, sh in enumerate(merged):
        sh["shot_id"] = sid
    return merged


def main() -> int:
    if not VIDEO.exists():
        raise FileNotFoundError(f"video not found: {VIDEO}")
    if not DETECTIONS.exists():
        raise FileNotFoundError(f"detections not found: {DETECTIONS}")

    scenes = detect_scenes(VIDEO)
    from scenedetect import open_video  # noqa
    video = open_video(str(VIDEO))
    n_frames = video.duration.get_frames()
    fps = float(video.frame_rate)
    player_by_frame = player_counts(DETECTIONS, n_frames)
    shots = classify(scenes, player_by_frame)
    output_shots = merge_adjacent(shots) if MERGE_ADJACENT else shots

    OUT.parent.mkdir(parents=True, exist_ok=True)
    with OUT.open("w") as f:
        for sh in output_shots:
            f.write(json.dumps(sh, ensure_ascii=False) + "\n")

    print(
        f"scenes={len(scenes)} output_shots={len(output_shots)} "
        f"merge_adjacent={MERGE_ADJACENT} -> {OUT}",
        flush=True,
    )
    for sh in output_shots:
        print(f"  shot{sh['shot_id']} f{sh['start_frame']}-{sh['end_frame']} "
              f"({sh['start_frame']/fps:.1f}-{sh['end_frame']/fps:.1f}s) {sh['kind']} "
              f"player_mean={sh['player_mean']}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
