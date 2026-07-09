"""多帧交叉验证近底线点：用远端+中场高置信点求干净 H，反推近底线理论位置 vs 模型检测。

相机固定 → 同一世界点真值画面坐标恒定。对每帧：
1. 用 peak>=KP_CONF_MIN 且 world_y < FAR_ONLY（远端+中场）的点求 H
2. 对近底线 idx（world_y >= NEAR_Y），用 H 投影理论画面坐标
3. 算理论 vs 模型质心偏差

跨帧统计每个近底线 idx 的偏差，筛出模型真正认对的子集。
"""
from __future__ import annotations
import os, sys, glob, json, csv
from collections import defaultdict
import numpy as np, cv2, torch
import torchvision.transforms as transforms

KALI_ROOT = os.environ.get("KALI_ROOT", "/tmp/kali_pkg")
FRAMES_DIR = os.environ.get("FRAMES_DIR", "/tmp/cba_multi")
MODEL_PATH = os.environ.get("KALI_MODEL", "/tmp/kali_repo_models/model_test.pth")
KALI_OUT = os.environ.get("KALI_OUT", "/tmp/kali_crossval")
KP_CONF_MIN = float(os.environ.get("KP_CONF_MIN", "0.5"))
FAR_ONLY = float(os.environ.get("FAR_ONLY", "1000"))   # 求H只用 world_y < 1000（远端+中场）
NEAR_Y = float(os.environ.get("NEAR_Y", "1000"))       # 评估 world_y >= 1000（近端）

sys.path.insert(0, KALI_ROOT)
from kalicalib.model_resnet import makeModel  # noqa: E402


def field_pts() -> np.ndarray:
    FL, FW = 2800, 1500
    pts, r, u, s = [], 30, 175, 0
    for _ in range(7):
        for i in range(13):
            pts.append([i * FL / 12, FW - s, 0])
        s += u; u += r
    bxs = 120 + 15 + 45 / 2
    pts.append([bxs, FW / 2, -305])
    pts.append([FL - bxs, FW / 2, -305])
    return np.array(pts, dtype=float)


COURT = field_pts()[:-2][:, :2]  # 91 点

dev = "mps" if torch.backends.mps.is_available() else "cpu"
print(f"[xval] dev={dev} KP_CONF_MIN={KP_CONF_MIN} FAR_ONLY<{FAR_ONLY} NEAR_Y>={NEAR_Y}", flush=True)
model = makeModel().to(dev)
model.load_state_dict(torch.load(MODEL_PATH, map_location=dev))
model.eval()
tf = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])

frames = sorted(glob.glob(f"{FRAMES_DIR}/f*.jpg"))
# 跨帧收集：近底线每个 idx 的 (理论x, 理论y, 检测x, 检测y, 偏差, peak, 帧数)
near_stats = defaultdict(list)  # idx -> [(dx, dy, err, peak), ...]
h_quality = []  # 每帧 H 的 inlier err

for fp in frames:
    ori = cv2.imread(fp)
    small = cv2.resize(ori, (960, 540))
    with torch.no_grad():
        hm = model(tf(small).to(dev).unsqueeze(0))
    out = hm[0].cpu().numpy()
    nbp = out.shape[0] - 1 - 2
    pix = np.swapaxes(out, 0, 2)
    pixmax = np.max(pix, axis=2, keepdims=True)
    pmap = np.swapaxes((pix == pixmax).astype(np.uint8), 0, 2)

    detected = {}
    for i in range(nbp):
        peak = float(out[i].max())
        M = cv2.moments(pmap[i])
        if M["m00"] == 0 or peak < KP_CONF_MIN:
            continue
        cy = M["m01"] / M["m00"]; cx = M["m10"] / M["m00"]
        detected[i] = (cx * 4, cy * 4, peak)

    # 1. 用远端+中场点（world_y < FAR_ONLY）求 H
    far_src, far_dst = [], []
    for i, (px, py, pk) in detected.items():
        if COURT[i][1] < FAR_ONLY:
            far_src.append(COURT[i]); far_dst.append([px, py])
    if len(far_src) < 6:
        continue
    far_src = np.array(far_src, dtype=np.float32)
    far_dst = np.array(far_dst, dtype=np.float32)
    H, mask = cv2.findHomography(far_src, far_dst, cv2.RANSAC, 15.0, maxIters=2000)
    if H is None:
        continue
    inlier_errs = []
    if mask is not None:
        proj_far = cv2.perspectiveTransform(far_src.reshape(1, -1, 2), H)[0]
        inl = mask.ravel().astype(bool)
        inlier_errs = [np.linalg.norm(proj_far[k] - far_dst[k]) for k in range(len(far_src)) if inl[k]]
    h_quality.append({
        "frame": os.path.basename(fp),
        "n_far": len(far_src), "n_inlier": int(mask.sum()) if mask is not None else 0,
        "inlier_err": round(float(np.median(inlier_errs)), 1) if inlier_errs else None,
    })

    # 2. 近底线点：H 投影理论位置 vs 检测质心
    near_idx = [i for i in range(nbp) if COURT[i][1] >= NEAR_Y and i in detected]
    proj_near = cv2.perspectiveTransform(COURT.reshape(1, -1, 2).astype(np.float32), H)[0]
    for i in near_idx:
        px, py, pk = detected[i]
        tx, ty = proj_near[i]
        err = float(np.hypot(tx - px, ty - py))
        near_stats[i].append({
            "tx": round(float(tx), 0), "ty": round(float(ty), 0),
            "det_x": round(px, 0), "det_y": round(py, 0),
            "err": round(err, 0), "peak": round(pk, 3),
        })

# 汇总
os.makedirs(KALI_OUT, exist_ok=True)
summary = []
for idx, recs in sorted(near_stats.items()):
    errs = [r["err"] for r in recs]
    peaks = [r["peak"] for r in recs]
    summary.append({
        "idx": idx, "world_x": round(float(COURT[idx][0]), 1), "world_y": round(float(COURT[idx][1]), 1),
        "n_frames": len(recs),
        "err_median": round(float(np.median(errs)), 0), "err_std": round(float(np.std(errs)), 0),
        "err_min": round(min(errs), 0), "err_max": round(max(errs), 0),
        "peak_mean": round(float(np.mean(peaks)), 3),
        "verdict": "usable" if np.median(errs) < 80 else ("borderline" if np.median(errs) < 200 else "reject"),
    })
summary.sort(key=lambda r: r["err_median"])

with open(f"{KALI_OUT}/near_crossval.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(summary[0].keys())); w.writeheader(); w.writerows(summary)
json.dump({"n_frames": len(frames), "n_h_valid": len(h_quality), "h_quality": h_quality,
           "near_summary": summary},
          open(f"{KALI_OUT}/near_crossval.json", "w"), indent=2, ensure_ascii=False)

usable = [r for r in summary if r["verdict"] == "usable"]
border = [r for r in summary if r["verdict"] == "borderline"]
reject = [r for r in summary if r["verdict"] == "reject"]
print(f"[xval] {len(frames)}帧跑完，{len(h_quality)}帧H有效（远端inlier err "
      f"中位 {np.median([h['inlier_err'] for h in h_quality if h['inlier_err']]):.1f}px）", flush=True)
print(f"[xval] 近底线点：usable {len(usable)} | borderline {len(border)} | reject {len(reject)}", flush=True)
print(f"[xval] usable idx: {[r['idx'] for r in usable]}", flush=True)
print(f"[xval] -> {KALI_OUT}/near_crossval.{{csv,json}}", flush=True)
