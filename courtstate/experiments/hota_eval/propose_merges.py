"""起草 id 归并方案：按时空衔接 + 球衣色相似度，提议哪些 id 可能是同一球员。

候选条件（同 clip 内 id_a -> id_b）:
1. id_a 末帧与 id_b 首帧间隔 <= GAP_TOL 帧（时间衔接）
2. 末帧/首帧 bbox 中心距离 <= DIST_TOL px（位置接近）
3. 球衣色直方图（HSV hue）相似度 >= COLOR_SIM

输出候选清单供人工 confirm。颜色直方图从 clip_clean.mp4 抽帧裁剪 bbox 计算。
不自动归并 — 只提议。
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).parent
GAP_TOL = int(os.environ.get("MERGE_GAP_TOL", "12"))   # 帧间隔容差
DIST_TOL = float(os.environ.get("MERGE_DIST_TOL", "80"))  # bbox 中心 px
COLOR_SIM = float(os.environ.get("MERGE_COLOR_SIM", "0.75"))  # hue 相关


def load(c: str) -> dict:
    return json.loads((ROOT / f"{c}_tracks_window.json").read_text())


def id_spans(payload: dict) -> dict[int, dict]:
    """obj_id -> {frames:[cf...], first:{cf,row}, last:{cf,row}}."""
    spans: dict[int, dict] = {}
    for fr in payload["frames"]:
        cf = int(fr["clip_frame"])
        for r in fr["rows"]:
            oid = int(r["obj_id"])
            d = spans.setdefault(oid, {"frames": []})
            d["frames"].append((cf, r))
    out = {}
    for oid, d in spans.items():
        d["frames"].sort()
        out[oid] = {
            "first_cf": d["frames"][0][0], "first_row": d["frames"][0][1],
            "last_cf": d["frames"][-1][0], "last_row": d["frames"][-1][1],
            "life": len(d["frames"]),
        }
    return out


def center(row: dict) -> tuple[float, float]:
    return ((float(row["x1"]) + float(row["x2"])) / 2,
            (float(row["y1"]) + float(row["y2"])) / 2)


def extract_frame(mp4: Path, cf: int, dst: Path) -> bool:
    r = subprocess.run(
        ["ffmpeg", "-y", "-i", str(mp4), "-vf", f"select=eq(n\\,{cf})",
         "-vsync", "vfr", "-frames:v", "1", str(dst)],
        capture_output=True,
    )
    return dst.exists()


def color_hist(mp4: Path, cf: int, row: dict, tmp: Path) -> np.ndarray | None:
    """bbox 裁剪的 HSV hue 直方图（归一化）。"""
    from PIL import Image
    if not extract_frame(mp4, cf, tmp):
        return None
    img = Image.open(tmp).convert("RGB")
    x1 = max(0, int(float(row["x1"])))
    y1 = max(0, int(float(row["y1"])))
    x2 = min(img.width, int(float(row["x2"])))
    y2 = min(img.height, int(float(row["y2"])))
    if x2 <= x1 or y2 <= y1:
        return None
    crop = img.crop((x1, y1, x2, y2))
    arr = np.array(crop).astype(float) / 255.0
    # RGB -> HSV 手算 hue
    mx = arr.max(2)
    mn = arr.min(2)
    delta = mx - mn
    hue = np.zeros_like(mx)
    nz = delta > 0
    rc = (mx == arr[:, :, 0]) & nz
    gc = (mx == arr[:, :, 1]) & nz
    bc = (mx == arr[:, :, 2]) & nz
    hue[rc] = ((arr[:, :, 1][rc] - arr[:, :, 2][rc]) / delta[rc]) % 6
    hue[gc] = 2 + (arr[:, :, 2][gc] - arr[:, :, 0][gc]) / delta[gc]
    hue[bc] = 4 + (arr[:, :, 0][bc] - arr[:, :, 1][bc]) / delta[bc]
    hue = (hue / 6.0 * 180).astype(np.uint8)  # 0-180
    # 只取饱和度足够的像素（排除背景）
    sat = np.where(nz, delta / np.maximum(mx, 1e-6), 0)
    mask = sat.flatten() > 0.25
    h = hue.flatten()[mask]
    if len(h) < 20:
        return None
    hist, _ = np.histogram(h, bins=18, range=(0, 180))
    hist = hist.astype(float)
    return hist / (hist.sum() + 1e-6)


def corr(a: np.ndarray, b: np.ndarray) -> float:
    a = a - a.mean()
    b = b - b.mean()
    denom = (np.sqrt((a ** 2).sum()) * np.sqrt((b ** 2).sum())) + 1e-9
    return float((a * b).sum() / denom)


def main() -> int:
    for clip in ["clip1", "clip2", "clip3"]:
        payload = load(clip)
        mp4 = ROOT / f"{clip}_clip_clean.mp4"
        spans = id_spans(payload)
        ids = sorted(spans.keys())
        tmp = Path(f"/tmp/_c_{clip}.png")
        # 预算每个 id 首末帧色直方图
        first_hist = {}
        last_hist = {}
        for oid in ids:
            first_hist[oid] = color_hist(mp4, spans[oid]["first_cf"], spans[oid]["first_row"], tmp)
            last_hist[oid] = color_hist(mp4, spans[oid]["last_cf"], spans[oid]["last_row"], tmp)
        tmp.unlink(missing_ok=True)

        print(f"\n=== {clip} 归并候选 (gap<={GAP_TOL} dist<={DIST_TOL} color>={COLOR_SIM}) ===")
        cands = []
        for a in ids:
            la = spans[a]["last_cf"]
            ca = center(spans[a]["last_row"])
            for b in ids:
                if a == b:
                    continue
                fb = spans[b]["first_cf"]
                gap = fb - la
                if gap < 1 or gap > GAP_TOL:
                    continue
                cb = center(spans[b]["first_row"])
                dist = ((ca[0] - cb[0]) ** 2 + (ca[1] - cb[1]) ** 2) ** 0.5
                if dist > DIST_TOL:
                    continue
                ha, hb = last_hist.get(a), first_hist.get(b)
                csim = corr(ha, hb) if ha is not None and hb is not None else 0.0
                if csim < COLOR_SIM:
                    continue
                cands.append((a, b, gap, round(dist), round(csim, 2),
                              spans[a]["life"], spans[b]["life"]))
        cands.sort(key=lambda x: -x[4])  # 按色相似度降序
        if not cands:
            print("  (无候选)")
        for a, b, gap, dist, csim, la, lb in cands:
            print(f"  id {a}(life{la}) -> id {b}(life{lb})  gap={gap}f dist={dist}px color={csim}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
