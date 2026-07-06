"""pose_team_tuned —— tracker 框固定，YOLO-pose 只做躯干 crop，按 obj_id 多数投票定队。

公平对比用：旧 v2 和本脚本都画同一批 tracks_window 框，只比较 crop 判色方法。

Env:
    PTT_VIDEO      输入视频，默认 /tmp/hota_annot/clip1_clip_clean.mp4
    PTT_TRACKS     tracks_window.json，默认 /tmp/hota_annot/clip1_tracks_window.json
    PTT_OUT        输出 review mp4，默认 /tmp/hota_annot/pose_tuned_clip1_review.mp4
    PTT_MODEL      pose 模型，默认 yolov8n-pose.pt
    PTT_IOU        tracker 框与 pose 框匹配阈值，默认 0.15
    PTT_SELFTEST=1 self-check
"""
from __future__ import annotations

import json
import os
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

VIDEO = Path(os.environ.get("PTT_VIDEO", "/tmp/hota_annot/clip1_clip_clean.mp4"))
TRACKS = Path(os.environ.get("PTT_TRACKS", "/tmp/hota_annot/clip1_tracks_window.json"))
OUT = Path(os.environ.get("PTT_OUT", "/tmp/hota_annot/pose_tuned_clip1_review.mp4"))
MODEL = os.environ.get("PTT_MODEL", "yolov8n-pose.pt")
IOU_THRESH = float(os.environ.get("PTT_IOU", "0.15"))
SELFTEST = os.environ.get("PTT_SELFTEST", "0") in {"1", "true", "True"}
DUMP = os.environ.get("PTT_DUMP", "")  # 非空则把 obj 映射写到此路径

COLOR_A = (0, 0, 255)
COLOR_B = (255, 0, 0)
COLOR_UNKNOWN = (0, 255, 255)


@dataclass(frozen=True)
class Row:
    video_frame: int
    clip_frame: int
    obj_id: int
    box: tuple[int, int, int, int]
    prior_team: str


def box_iou(a: tuple[int, int, int, int], b: tuple[int, int, int, int]) -> float:
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = max(0, ix2 - ix1), max(0, iy2 - iy1)
    inter = iw * ih
    if inter == 0:
        return 0.0
    area_a = max(0, ax2 - ax1) * max(0, ay2 - ay1)
    area_b = max(0, bx2 - bx1) * max(0, by2 - by1)
    return inter / max(1, area_a + area_b - inter)


def best_pose_match(
    box: tuple[int, int, int, int],
    pose_boxes: list[tuple[int, int, int, int]],
    pose_kpts: list[np.ndarray],
) -> np.ndarray | None:
    best_i, best = -1, 0.0
    for i, pbox in enumerate(pose_boxes):
        score = box_iou(box, pbox)
        if score > best:
            best_i, best = i, score
    return pose_kpts[best_i] if best_i >= 0 and best >= IOU_THRESH else None


def fallback_crop(frame: np.ndarray, bbox: tuple[int, int, int, int]) -> np.ndarray:
    bx1, by1, bx2, by2 = bbox
    ty1 = int(by1 + 0.15 * (by2 - by1))
    ty2 = int(by1 + 0.60 * (by2 - by1))
    tx1 = int(bx1 + 0.32 * (bx2 - bx1))
    tx2 = int(bx1 + 0.68 * (bx2 - bx1))
    crop = frame[ty1:ty2, tx1:tx2]
    return feature(crop) if crop.size else np.zeros(6, dtype=np.float32)


def torso_feature(
    frame: np.ndarray,
    kpts: np.ndarray | None,
    bbox: tuple[int, int, int, int],
) -> np.ndarray:
    if kpts is None:
        return fallback_crop(frame, bbox)
    h, w = frame.shape[:2]
    pts = [kpts[i] for i in (5, 6, 12, 11)]
    valid = [p for p in pts if not (p[0] == 0 and p[1] == 0)]
    if len(valid) < 3:
        return fallback_crop(frame, bbox)
    xs = [p[0] for p in valid]
    ys = [p[1] for p in valid]
    x1 = int(max(0, min(xs) - 5))
    x2 = int(min(w, max(xs) + 5))
    y1 = int(max(0, min(ys) - 5))
    y2 = int(min(h, max(ys) + 5))
    if x2 - x1 < 4 or y2 - y1 < 4:
        return fallback_crop(frame, bbox)
    return feature(frame[y1:y2, x1:x2])


def feature(crop: np.ndarray) -> np.ndarray:
    if crop.size == 0:
        return np.zeros(6, dtype=np.float32)
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    lab = cv2.cvtColor(crop, cv2.COLOR_BGR2LAB)
    sat = hsv[:, :, 1].astype(np.float32)
    colourful = sat > 40
    hue_mean = hsv[:, :, 0].astype(np.float32)[colourful].mean() if colourful.any() else 0.0
    return np.array(
        [
            hue_mean,
            sat.mean(),
            hsv[:, :, 2].astype(np.float32).mean(),
            lab[:, :, 0].mean(),
            lab[:, :, 1].mean(),
            lab[:, :, 2].mean(),
        ],
        dtype=np.float32,
    )


def fit_centroids(feats: list[np.ndarray]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    from sklearn.cluster import KMeans

    X = np.stack(feats)
    mean = X.mean(axis=0)
    std = X.std(axis=0) + 1e-6
    Xs = (X - mean) / std
    best, best_inertia = None, np.inf
    for seed in range(5):
        km = KMeans(n_clusters=2, random_state=seed, n_init=1).fit(Xs)
        if km.inertia_ < best_inertia:
            best, best_inertia = km, km.inertia_
    if best is None:
        raise RuntimeError("KMeans failed")
    return best.cluster_centers_, mean, std


def nearest(centroids: np.ndarray, mean: np.ndarray, std: np.ndarray, feat: np.ndarray) -> int:
    fs = (feat - mean) / std
    return int(np.argmin(np.linalg.norm(centroids - fs, axis=1)))


def load_rows(path: Path, cap: cv2.VideoCapture) -> list[Row]:
    data = json.load(path.open())
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    frame_count = len(data.get("frames", []))
    clip_mode = total <= frame_count + 5
    rows: list[Row] = []
    for fr in data["frames"]:
        clip_frame = int(fr.get("clip_frame", fr["frame_idx"] - data.get("start_frame", 0)))
        video_frame = clip_frame if clip_mode else int(fr["frame_idx"])
        for r in fr.get("rows", []):
            rows.append(
                Row(
                    video_frame=video_frame,
                    clip_frame=clip_frame,
                    obj_id=int(r["obj_id"]),
                    box=(int(r["x1"]), int(r["y1"]), int(r["x2"]), int(r["y2"])),
                    prior_team=str(r.get("team", "")),
                )
            )
    return rows


def read_frame(cap: cv2.VideoCapture, frame_idx: int) -> np.ndarray:
    cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
    ok, frame = cap.read()
    if not ok:
        raise RuntimeError(f"cannot read frame {frame_idx}")
    return frame


def pose_for_frame(model, frame: np.ndarray) -> tuple[list[tuple[int, int, int, int]], list[np.ndarray]]:
    res = model(frame, verbose=False)[0]
    if res.boxes is None or res.keypoints is None:
        return [], []
    boxes = [tuple(map(int, b.tolist())) for b in res.boxes.xyxy.cpu().numpy()]
    kpts = [k for k in res.keypoints.xy.cpu().numpy()]
    return boxes, kpts


def cluster_to_team(rows: list[Row], clusters: list[int]) -> dict[int, str]:
    votes: dict[int, Counter[str]] = {0: Counter(), 1: Counter()}
    for row, cluster in zip(rows, clusters):
        if row.prior_team in {"A", "B"}:
            votes[cluster][row.prior_team] += 1
    if votes[0] and votes[1]:
        c0 = votes[0].most_common(1)[0][0]
        c1 = "B" if c0 == "A" else "A"
        return {0: c0, 1: c1}
    return {0: "A", 1: "B"}


def obj_team(rows: list[Row], frame_teams: list[str]) -> dict[int, tuple[str, int, int]]:
    votes: dict[int, Counter[str]] = defaultdict(Counter)
    for row, team in zip(rows, frame_teams):
        votes[row.obj_id][team] += 1
    out = {}
    for obj_id, counter in votes.items():
        team, n = counter.most_common(1)[0]
        out[obj_id] = (team, n, sum(counter.values()))
    return out


def _self_check() -> None:
    assert box_iou((0, 0, 10, 10), (5, 5, 15, 15)) == 25 / 175
    k = best_pose_match((0, 0, 10, 10), [(100, 100, 120, 120), (1, 1, 11, 11)], [np.zeros((17, 2)), np.ones((17, 2))])
    assert k is not None and float(k[0, 0]) == 1.0
    rows = [Row(0, 0, 7, (0, 0, 1, 1), "A"), Row(1, 1, 7, (0, 0, 1, 1), "A"), Row(2, 2, 7, (0, 0, 1, 1), "B")]
    assert obj_team(rows, ["A", "A", "B"])[7] == ("A", 2, 3)
    feats_a = [np.array([10, 200, 100, 100, 150, 150], dtype=np.float32) for _ in range(8)]
    feats_b = [np.array([200, 50, 200, 200, 100, 100], dtype=np.float32) for _ in range(8)]
    c, m, s = fit_centroids(feats_a + feats_b)
    assert nearest(c, m, s, feats_a[0]) != nearest(c, m, s, feats_b[0])


def main() -> int:
    if SELFTEST:
        _self_check()
        print("self-check passed", flush=True)
        return 0

    from ultralytics import YOLO

    cap = cv2.VideoCapture(str(VIDEO))
    if not cap.isOpened():
        raise RuntimeError(f"cannot open {VIDEO}")
    rows = load_rows(TRACKS, cap)
    if not rows:
        raise RuntimeError("no rows loaded")

    model = YOLO(MODEL)
    print(f"collect features: {len(rows)} boxes from {TRACKS.name}", flush=True)
    by_frame: dict[int, list[int]] = defaultdict(list)
    for i, row in enumerate(rows):
        by_frame[row.video_frame].append(i)

    feats: list[np.ndarray] = [np.zeros(6, dtype=np.float32) for _ in rows]
    pose_hit = 0
    for n, frame_idx in enumerate(sorted(by_frame)):
        frame = read_frame(cap, frame_idx)
        pose_boxes, pose_kpts = pose_for_frame(model, frame)
        for i in by_frame[frame_idx]:
            kpts = best_pose_match(rows[i].box, pose_boxes, pose_kpts)
            pose_hit += int(kpts is not None)
            feats[i] = torso_feature(frame, kpts, rows[i].box)
        if (n + 1) % 20 == 0:
            print(f"  frames {n + 1}/{len(by_frame)} pose_hit={pose_hit}", flush=True)

    centroids, mean, std = fit_centroids(feats)
    clusters = [nearest(centroids, mean, std, feat) for feat in feats]
    c2team = cluster_to_team(rows, clusters)
    frame_teams = [c2team[c] for c in clusters]
    obj = obj_team(rows, frame_teams)
    print(f"pose_hit={pose_hit}/{len(rows)} objs={len(obj)} cluster_map={c2team}", flush=True)
    if DUMP:
        import json as _json

        payload = {
            "model": MODEL,
            "iou": IOU_THRESH,
            "pose_hit": pose_hit,
            "total": len(rows),
            "objs": {str(oid): {"team": t, "agree": a, "total": tot} for oid, (t, a, tot) in obj.items()},
        }
        Path(DUMP).write_text(_json.dumps(payload, ensure_ascii=False))
        print(f"dumped {DUMP}", flush=True)

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    OUT.parent.mkdir(parents=True, exist_ok=True)
    vw = cv2.VideoWriter(str(OUT), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))

    for frame_idx in sorted(by_frame):
        frame = read_frame(cap, frame_idx)
        for i in by_frame[frame_idx]:
            row = rows[i]
            team, agree, total = obj[row.obj_id]
            color = COLOR_A if team == "A" else COLOR_B if team == "B" else COLOR_UNKNOWN
            x1, y1, x2, y2 = row.box
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 3)
            label = f"{team}{row.obj_id} {agree}/{total}"
            cv2.rectangle(frame, (x1, max(y1 - 24, 0)), (x1 + min(120, max(48, 9 * len(label))), y1), color, -1)
            cv2.putText(frame, label, (x1 + 4, max(y1 - 7, 12)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 2, cv2.LINE_AA)
        a_objs = sum(1 for t, _, _ in obj.values() if t == "A")
        b_objs = sum(1 for t, _, _ in obj.values() if t == "B")
        cv2.putText(frame, f"pose tuned hit={pose_hit}/{len(rows)} objA={a_objs} objB={b_objs}", (12, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2, cv2.LINE_AA)
        vw.write(frame)

    vw.release()
    cap.release()
    print(f"wrote {OUT}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
