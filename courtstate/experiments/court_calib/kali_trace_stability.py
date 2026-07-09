"""kali_trace_stability —— Kali H 真实轨迹稳定性验证。

逐帧算 Kali H，把真实 tracker 脚底坐标投到战术板，画每个 id 的跨帧轨迹，
量化 H 成功率/轨迹抖动/场内率。决定坐标投影路线可行性。

复用 kali_tactics_demo.KaliCourtDetector 检测逻辑（960×540 small 图算 H）。
tracks 框基于原视频尺寸，脚底坐标按比例缩到 small 系再投影。

Env:
    KTS_VIDEO      输入视频
    KTS_TRACKS     tracks_window.json 或 tracks.jsonl
    KTS_OUT        输出目录（轨迹图 + 指标 json）
    KTS_KALI_ROOT  KaliCalib pkg 路径（含 kalicalib/）
    KTS_MODEL      model_test.pth 路径
    KTS_KP_CONF    关键点 conf 阈值，默认 0.5
    KTS_MINFRAMES  id 最小帧数（<此值不画轨迹），默认 5
    KTS_DETECTOR_W / KTS_DETECTOR_H  small 图尺寸，默认 960/540
    KTS_POSE       tracks_pose.jsonl（含 keypoints），优先用脚踝中点作脚底；缺失回退框底边
"""
from __future__ import annotations

import json
import os
import sys
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
import torch
import torchvision.transforms as transforms

VIDEO = os.environ.get("KTS_VIDEO", "")
TRACKS = os.environ.get("KTS_TRACKS", "")
POSE_JSONL = os.environ.get("KTS_POSE", "")
OUT = Path(os.environ.get("KTS_OUT", "/tmp/kali_trace"))
KALI_ROOT = os.environ.get("KTS_KALI_ROOT", "/tmp/KaliCalib")
MODEL_PATH = os.environ.get("KTS_MODEL", "/tmp/KaliCalib/models/model_test.pth")
KP_CONF_MIN = float(os.environ.get("KTS_KP_CONF", "0.5"))
MIN_FRAMES = int(os.environ.get("KTS_MINFRAMES", "5"))
DET_W = int(os.environ.get("KTS_DETECTOR_W", "960"))
DET_H = int(os.environ.get("KTS_DETECTOR_H", "540"))

# FIBA 全场（cm）
FL, FW = 2800, 1500
PX_PER_CM = 1 / 3.0
CANVAS_W = int(FL * PX_PER_CM)
CANVAS_H = int(FW * PX_PER_CM)

sys.path.insert(0, KALI_ROOT)
from kalicalib.model_resnet import makeModel  # noqa: E402


def field_pts() -> np.ndarray:
    pts, r, u, s = [], 30, 175, 0
    for _ in range(7):
        for i in range(13):
            pts.append([i * FL / 12, FW - s, 0])
        s += u
        u += r
    bxs = 120 + 15 + 45 / 2
    pts.append([bxs, FW / 2, -305])
    pts.append([FL - bxs, FW / 2, -305])
    return np.array(pts, dtype=float)


COURT = field_pts()[:-2][:, :2]


class KaliDetector:
    """逐帧算 H（world→img）。复用 demo 检测逻辑。"""

    def __init__(self, model_path: str):
        self.dev = "cuda" if torch.cuda.is_available() else "cpu"
        self.model = makeModel().to(self.dev)
        self.model.load_state_dict(torch.load(model_path, map_location=self.dev))
        self.model.eval()
        self.tf = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ])

    def compute_h(self, frame: np.ndarray) -> tuple[np.ndarray | None, dict]:
        small = cv2.resize(frame, (DET_W, DET_H))
        with torch.no_grad():
            hm = self.model(self.tf(small).to(self.dev).unsqueeze(0))
        out = hm[0].cpu().numpy()
        pix = np.swapaxes(out, 0, 2)
        pixmax = np.max(pix, axis=2, keepdims=True)
        pmap = np.swapaxes((pix == pixmax).astype(np.uint8), 0, 2)
        det = {}
        for i in range(91):
            peak = float(out[i].max())
            if peak < KP_CONF_MIN:
                continue
            M = cv2.moments(pmap[i])
            if M["m00"] == 0:
                continue
            det[i] = (M["m10"] / M["m00"] * 4, M["m01"] / M["m00"] * 4, peak)
        meta = {"n_kp": len(det), "small_shape": small.shape[:2]}
        if len(det) < 4:
            return None, meta
        src = np.array([COURT[i] for i in det], dtype=np.float32)
        dst = np.array([[x, y] for x, y, _ in det.values()], dtype=np.float32)
        H, mask = cv2.findHomography(src, dst, cv2.RANSAC, 35.0, maxIters=2000)
        if H is None:
            return None, meta
        meta["n_inliers"] = int(mask.sum()) if mask is not None else len(det)
        return H, meta  # world(cm) → small-img(px)


def world_to_canvas(x_cm: float, y_cm: float) -> tuple[int, int]:
    return int(x_cm * PX_PER_CM), int((FW - y_cm) * PX_PER_CM)


def draw_fiba_full_court(canvas: np.ndarray) -> None:
    canvas[:] = (95, 110, 70)
    cy = FW / 2

    def W(x, y):
        return world_to_canvas(x, y)

    cv2.rectangle(canvas, W(0, FW), W(FL, 0), (255, 255, 255), 2)
    cv2.line(canvas, W(FL / 2, 0), W(FL / 2, FW), (255, 255, 255), 2)
    cv2.circle(canvas, W(FL / 2, cy), int(180 * PX_PER_CM), (255, 255, 255), 2)
    KEY_W, KEY_L, FT_R = 490, 580, 180
    for kx in (0, FL - KEY_L):
        p1, p2 = W(kx, cy - KEY_W / 2), W(kx + KEY_L, cy + KEY_W / 2)
        cv2.rectangle(canvas, p1, p2, (255, 255, 255), 2)
    for fx in (KEY_L, FL - KEY_L):
        cv2.circle(canvas, W(fx, cy), int(FT_R * PX_PER_CM), (255, 255, 255), 2)
    for bx in (157.5, FL - 157.5):
        cv2.line(canvas, W(bx, cy - 90), W(bx, cy + 90), (255, 255, 0), 3)
        cv2.circle(canvas, W(bx, cy), int(675 * PX_PER_CM), (255, 255, 255), 1)


def load_pose(path: Path) -> dict[tuple[int, int], list]:
    """(frame_idx, obj_id) → keypoints 列表（17 个 [x,y] 或 None）。"""
    out = {}
    if not path or not Path(path).exists():
        return out
    for line in Path(path).open():
        line = line.strip()
        if not line:
            continue
        d = json.loads(line)
        out[(int(d["frame_idx"]), int(d["obj_id"]))] = d.get("pose", {}).get("keypoints", [None] * 17)
    return out


def foot_point(kpts: list, box: tuple[int, int, int, int]) -> tuple[float, float, str]:
    """脚底坐标（原图系）。
    x：两脚踝中点（真实左右脚中心），缺失回退框中心 x。
    y：框底边 y2（脚踝偏高约框高16%，框底边才是脚踩地的下沿）。
    返回 (fx, fy, src)。"""
    ank_l = kpts[15] if len(kpts) > 15 and kpts[15] else None
    ank_r = kpts[16] if len(kpts) > 16 and kpts[16] else None
    xs = [float(a[0]) for a in (ank_l, ank_r) if a is not None]
    x1, y1, x2, y2 = box
    fx = float(np.mean(xs)) if xs else (x1 + x2) / 2
    fy = float(y2)  # 始终用框底边 y（脚踝偏高）
    return fx, fy, "ankle_x" if xs else "box_bottom"


def load_tracks(path: Path) -> list[dict]:
    """返回 [{frame_idx, obj_id, x1,y1,x2,y2}]，frame_idx 已转为视频帧号。"""
    rows = []
    if path.suffix == ".jsonl":
        for line in path.open():
            line = line.strip()
            if not line:
                continue
            d = json.loads(line)
            if d.get("cls") not in (None, "player"):
                continue
            rows.append({**d, "team": ""})
        return rows
    data = json.load(path.open())
    for fr in data.get("frames", []):
        for r in fr.get("rows", []):
            rows.append({
                "frame_idx": int(fr["frame_idx"]),
                "clip_frame": int(fr.get("clip_frame", fr["frame_idx"] - data.get("start_frame", 0))),
                "obj_id": int(r["obj_id"]),
                "x1": int(r["x1"]), "y1": int(r["y1"]),
                "x2": int(r["x2"]), "y2": int(r["y2"]),
                "team": r.get("team", ""),
            })
    return rows


# 轨迹配色（HSV 等分）
def color_for(i: int) -> tuple[int, int, int]:
    h = int(i * 47 % 180)
    arr = np.uint8([[[h, 220, 220]]])
    return tuple(int(v) for v in cv2.cvtColor(arr, cv2.COLOR_HSV2BGR)[0][0])


def main() -> int:
    if not VIDEO or not TRACKS:
        print("set KTS_VIDEO / KTS_TRACKS", file=sys.stderr)
        return 2

    cap = cv2.VideoCapture(VIDEO)
    if not cap.isOpened():
        raise RuntimeError(f"cannot open {VIDEO}")
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    src_w, src_h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    sx, sy = DET_W / src_w, DET_H / src_h  # small 缩放比

    rows = load_tracks(Path(TRACKS))
    if not rows:
        raise RuntimeError("no tracks")
    # clip json frame_idx 可能是绝对帧号 → 转 clip 偏移
    if total_frames and max(r["frame_idx"] for r in rows) >= total_frames:
        data = json.load(Path(TRACKS).open())
        start = int(data.get("start_frame", 0)) if Path(TRACKS).suffix == ".json" else 0
        for r in rows:
            r["frame_idx"] = r["frame_idx"] - start
    # pose keypoints（frame_idx 已与 tracks 同系，tracks 偏移后需对齐）
    pose_map = load_pose(Path(POSE_JSONL)) if POSE_JSONL else {}
    # pose jsonl 的 frame_idx 若也是绝对帧号，需同步偏移
    if pose_map and total_frames and max(f for f, _ in pose_map) >= total_frames:
        data = json.load(Path(TRACKS).open()) if Path(TRACKS).suffix == ".json" else None
        start = int(data.get("start_frame", 0)) if data else 0
        pose_map = {(f - start, o): v for (f, o), v in pose_map.items()}
    src_count = {"ankle_x": 0, "box_bottom": 0}
    by_frame: dict[int, list[dict]] = defaultdict(list)
    for r in rows:
        by_frame[r["frame_idx"]].append(r)

    detector = KaliDetector(MODEL_PATH)
    print(f"dev={detector.dev} src={src_w}x{src_h} small={DET_W}x{DET_H} tracks={len(rows)}", flush=True)

    # id → 世界坐标序列
    id_world: dict[int, list[tuple[float, float]]] = defaultdict(list)
    h_ok = 0
    h_fail = 0
    n_kp_list = []
    frame_idxs = sorted(by_frame)
    for n, fidx in enumerate(frame_idxs):
        cap.set(cv2.CAP_PROP_POS_FRAMES, fidx)
        ok, frame = cap.read()
        if not ok:
            continue
        H, meta = detector.compute_h(frame)
        n_kp_list.append(meta["n_kp"])
        if H is None:
            h_fail += 1
            continue
        h_ok += 1
        H_inv = np.linalg.inv(H)  # small-img(px) → world(cm)
        for r in by_frame[fidx]:
            kpts = pose_map.get((r["frame_idx"], r["obj_id"]), [None] * 17)
            fx, fy, src = foot_point(kpts, (r["x1"], r["y1"], r["x2"], r["y2"]))
            src_count[src] += 1
            fx_s, fy_s = fx * sx, fy * sy  # 原图系 → small 系
            wp = cv2.perspectiveTransform(
                np.array([[[fx_s, fy_s]]], dtype=np.float32), H_inv.astype(np.float32)
            )[0][0]
            id_world[int(r["obj_id"])].append((float(wp[0]), float(wp[1])))
        if (n + 1) % 20 == 0:
            print(f"  frames {n + 1}/{len(frame_idxs)} H_ok={h_ok} H_fail={h_fail}", flush=True)
    cap.release()

    # 量化指标
    # 1. 抖动：每 id 相邻帧世界位移的 std
    jitter = []
    in_court_n = 0
    total_pts = 0
    for oid, pts in id_world.items():
        if len(pts) < 2:
            continue
        pts_arr = np.array(pts)
        steps = np.linalg.norm(np.diff(pts_arr, axis=0), axis=1)
        jitter.append(float(np.std(steps)))
        in_court_n += int(((pts_arr[:, 0] >= 0) & (pts_arr[:, 0] <= FL) &
                           (pts_arr[:, 1] >= 0) & (pts_arr[:, 1] <= FW)).sum())
        total_pts += len(pts)

    # 画轨迹图
    canvas = np.zeros((CANVAS_H, CANVAS_W, 3), dtype=np.uint8)
    draw_fiba_full_court(canvas)
    stable_ids = [oid for oid, pts in id_world.items() if len(pts) >= MIN_FRAMES]
    stable_ids.sort(key=lambda o: -len(id_world[o]))
    for i, oid in enumerate(stable_ids):
        pts = id_world[oid]
        col = color_for(i)
        for x, y in pts:
            px, py = world_to_canvas(x, y)
            if 0 <= px < CANVAS_W and 0 <= py < CANVAS_H:
                cv2.circle(canvas, (px, py), 2, col, -1)
        # 起点圈 + id
        x0, y0 = pts[0]
        px, py = world_to_canvas(x0, y0)
        cv2.circle(canvas, (px, py), 6, col, 2)
        cv2.putText(canvas, str(oid), (px + 8, py - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.5, col, 1, cv2.LINE_AA)
    # 战术板上下翻转（世界 y 向上）
    canvas = cv2.flip(canvas, 0)

    # 抽一个 id 的轨迹叠加到视频帧：三种脚底对比（红=框底边 黄=脚踝 绿=融合）
    cap = cv2.VideoCapture(VIDEO)
    # 取 cx 最接近画面中心的 stable_id（看得清脚）
    cx_med = src_w / 2
    sample_oid = None
    if stable_ids:
        cx_by_id = {oid: np.mean([(r["x1"] + r["x2"]) / 2 for r in rows if r["obj_id"] == oid])
                    for oid in stable_ids}
        sample_oid = min(cx_by_id, key=lambda o: abs(cx_by_id[o] - cx_med))
    sample_frames = []
    if sample_oid is not None:
        oid_rows = [r for r in rows if r["obj_id"] == sample_oid][:6]
        for r in oid_rows:
            cap.set(cv2.CAP_PROP_POS_FRAMES, r["frame_idx"])
            ok, f = cap.read()
            if ok:
                cv2.rectangle(f, (r["x1"], r["y1"]), (r["x2"], r["y2"]), (0, 255, 0), 2)
                kpts = pose_map.get((r["frame_idx"], sample_oid), [None] * 17)
                an = [kpts[i] for i in (15, 16) if len(kpts) > i and kpts[i]]
                ank_y = float(np.mean([a[1] for a in an])) if an else None
                ank_x = float(np.mean([a[0] for a in an])) if an else None
                box_cx = (r["x1"] + r["x2"]) / 2
                # 红=框底边中心(cx,y2) 黄=脚踝中点(ank_x,ank_y) 绿=融合(ank_x,y2)
                cv2.drawMarker(f, (int(box_cx), r["y2"]), (0, 0, 255), cv2.MARKER_CROSS, 22, 2)  # 红 框底
                if ank_y is not None:
                    cv2.drawMarker(f, (int(ank_x), int(ank_y)), (0, 255, 255), cv2.MARKER_DIAMOND, 18, 2)  # 黄 脚踝
                fxr, fyr, _ = foot_point(kpts, (r["x1"], r["y1"], r["x2"], r["y2"]))
                cv2.drawMarker(f, (int(fxr), int(fyr)), (0, 255, 0), cv2.MARKER_TRIANGLE_UP, 20, 2)  # 绿 融合
                cv2.putText(f, f"id{sample_oid} f{r['frame_idx']} red=框底 黄=脚踝 绿=融合", (10, 25),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1, cv2.LINE_AA)
                sample_frames.append(f)
    cap.release()

    OUT.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(OUT / "trace_board.jpg"), canvas, [cv2.IMWRITE_JPEG_QUALITY, 92])
    if sample_frames:
        # 拼接最多 3x2
        h, w = sample_frames[0].shape[:2]
        grid = np.zeros((h * 2, w * 3, 3), np.uint8)
        for idx, f in enumerate(sample_frames[:6]):
            r, c = idx // 3, idx % 3
            grid[r * h:(r + 1) * h, c * w:(c + 1) * w] = f
        cv2.imwrite(str(OUT / "trace_sample_frames.jpg"), grid, [cv2.IMWRITE_JPEG_QUALITY, 85])

    metrics = {
        "total_track_frames": len(rows),
        "frames_processed": len(frame_idxs),
        "H_ok": h_ok, "H_fail": h_fail,
        "H_success_rate": round(h_ok / max(1, len(frame_idxs)), 4),
        "median_n_keypoints": float(np.median(n_kp_list)) if n_kp_list else 0,
        "n_ids_total": len(id_world),
        "n_ids_stable": len(stable_ids),
        "in_court_rate": round(in_court_n / max(1, total_pts), 4),
        "jitter_std_cm": {
            "median": float(np.median(jitter)) if jitter else 0,
            "p90": float(np.percentile(jitter, 90)) if jitter else 0,
            "mean": float(np.mean(jitter)) if jitter else 0,
        },
        "stable_id_frame_counts": {str(oid): len(id_world[oid]) for oid in stable_ids},
        "foot_source": src_count,
    }
    # 每 id 抖动拆分 + 轨迹点 dump（诊断长尾来源）
    per_id = {}
    for oid, pts in id_world.items():
        if len(pts) < 2:
            continue
        pts_arr = np.array(pts)
        steps = np.linalg.norm(np.diff(pts_arr, axis=0), axis=1)
        in_court = bool(((pts_arr[:, 0] >= 0) & (pts_arr[:, 0] <= FL) &
                         (pts_arr[:, 1] >= 0) & (pts_arr[:, 1] <= FW)).mean() > 0.5)
        per_id[str(oid)] = {
            "n": len(pts),
            "step_std_cm": float(np.std(steps)),
            "step_max_cm": float(steps.max()),
            "step_p50_cm": float(np.percentile(steps, 50)),
            "in_court": in_court,
        }
    metrics["per_id"] = per_id
    # 抖动判据：篮球一步移动 ~60-100cm/帧（跑动），静止应 <20cm。
    # 若 jitter median 远超真实步幅或 jitter≈步幅（纯随机跳），说明 H 不稳。
    jm = metrics["jitter_std_cm"]["median"]
    if jm < 30:
        metrics["verdict"] = f"H 轨迹稳（抖动 {jm:.0f}cm < 30），可进入 tracks_court 实现"
    elif jm < 80:
        metrics["verdict"] = f"H 轨迹中等抖动（{jm:.0f}cm），需 H 时序平滑后再用"
    else:
        metrics["verdict"] = f"H 轨迹抖动大（{jm:.0f}cm ≥ 80），不稳，需重新评估标定方案"

    (OUT / "metrics.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=2))
    print("\n=== H 轨迹稳定性指标 ===", flush=True)
    print(f"H 成功率: {h_ok}/{len(frame_idxs)} = {metrics['H_success_rate'] * 100:.1f}%", flush=True)
    print(f"关键点中位数: {metrics['median_n_keypoints']:.0f}", flush=True)
    print(f"场内率: {metrics['in_court_rate'] * 100:.1f}%  稳定id数: {len(stable_ids)}", flush=True)
    print(f"脚底来源: 脚踝x={src_count['ankle_x']} 框中心x回退={src_count['box_bottom']}", flush=True)
    print(f"相邻帧位移抖动(std) cm: median={jm:.0f} p90={metrics['jitter_std_cm']['p90']:.0f} mean={metrics['jitter_std_cm']['mean']:.0f}", flush=True)
    print(f"结论: {metrics['verdict']}", flush=True)
    print(f"-> {OUT}/trace_board.jpg + metrics.json", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
