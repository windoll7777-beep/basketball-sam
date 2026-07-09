"""可视化 H：把 91 个世界模板点投到画面，对照 heatmap 质心，输出逐点偏差表。

用途：手动检查 H 在哪些区域映射偏了，定位罚球线等区域偏差来源。
- 红圈+编号：91 个 COURT_PTS 经 H 投到画面的位置（系统认为该点在画面哪）
- 绿点：模型 heatmap 检测到的该点画面质心（模型实际认到哪）
- 红绿重合 = H 与模型一致；红绿偏离 = 该点是 RANSAC outlier（H 与模型不一致）

输出：
  {tag}_H_inspect.jpg  叠加可视化
  {tag}_H_inspect.csv  idx, world_x, world_y, proj_px, proj_py, det_px, det_py, err_px, inlier
  {tag}_H_inspect.json 同上 + H 矩阵 + 统计
"""
from __future__ import annotations
import os, sys, json, csv
import numpy as np, cv2, torch
import torchvision.transforms as transforms

KALI_ROOT = os.environ.get("KALI_ROOT", "/tmp/kali_pkg")
KALI_IMG = os.environ["KALI_IMG"]
KALI_OUT = os.environ.get("KALI_OUT", "/tmp/kali_inspect")
MODEL_PATH = os.environ.get("KALI_MODEL", "/tmp/kali_repo_models/model_test.pth")
IMG_W, IMG_H = 960, 540

sys.path.insert(0, KALI_ROOT)
from kalicalib.model_resnet import makeModel  # noqa: E402


def get_field_points() -> np.ndarray:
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


COURT_PTS = get_field_points()[:-2][:, :2]  # 91 on-plane points (idx 0..90)

dev = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
print(f"[inspect] dev={dev} img={KALI_IMG}", flush=True)
model = makeModel().to(dev)
model.load_state_dict(torch.load(MODEL_PATH, map_location=dev))
model.eval()
tf = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])

ori = cv2.imread(KALI_IMG)
small = cv2.resize(ori, (IMG_W, IMG_H))
with torch.no_grad():
    hm = model(tf(small).to(dev).unsqueeze(0))
out = hm[0].cpu().numpy()
nbp = out.shape[0] - 1 - 2
pix = np.swapaxes(out, 0, 2)
pixmax = np.max(pix, axis=2, keepdims=True)
pmap = np.swapaxes((pix == pixmax).astype(np.uint8), 0, 2)

# 全部 91 点的 heatmap 质心（不做筛选，看原始）
detected = []  # (idx, px, py, peak)
for i in range(nbp):
    M = cv2.moments(pmap[i])
    if M["m00"] == 0:
        detected.append((i, None, None, float(out[i].max())))
        continue
    cy = M["m01"] / M["m00"]; cx = M["m10"] / M["m00"]
    detected.append((i, cx * 4, cy * 4, float(out[i].max())))  # ×4 还原原图分辨率

# 求解 H：取本帧 peak 最高的 N 个点（KALI_TOPN，默认 25），点数足 + 按当前帧真实响应选点
KP_CONF_MIN = float(os.environ.get("KP_CONF_MIN", "0.3"))
TOPN = int(os.environ.get("KALI_TOPN", "25"))
cands = [(i, px, py, peak) for i, px, py, peak in detected
         if px is not None and peak >= KP_CONF_MIN]
cands.sort(key=lambda c: -c[3])  # 按 peak 降序
cands = cands[:TOPN]
src, dst, valid_idx = [], [], []
for i, px, py, peak in cands:
    src.append(COURT_PTS[i]); dst.append([px, py]); valid_idx.append(i)
print(f"[inspect] TOPN={TOPN} KP_CONF_MIN={KP_CONF_MIN} → {len(src)} 个最高 peak 点喂 H", flush=True)
src = np.array(src, dtype=np.float32)
dst = np.array(dst, dtype=np.float32)
H, mask = cv2.findHomography(src, dst, cv2.RANSAC, 35.0, maxIters=2000)
inlier_set = set()
if mask is not None:
    for k, keep in enumerate(mask.ravel().astype(bool)):
        if keep:
            inlier_set.add(valid_idx[k])

# 把 91 个世界点用 H 投到画面
proj = cv2.perspectiveTransform(COURT_PTS.reshape(1, -1, 2).astype(np.float32), H)[0]

# 叠加可视化
vis = small.copy()
for i in range(nbp):
    dpx, dpy = detected[i][1], detected[i][2]
    ppx, ppy = int(proj[i][0]), int(proj[i][1])
    inl = i in inlier_set
    # H 投影：红圈+编号（inlier 实心红，outliner 红圈空心）
    if inl:
        cv2.circle(vis, (ppx, ppy), 7, (0, 0, 255), 1)
    else:
        cv2.circle(vis, (ppx, ppy), 8, (0, 0, 255), 2)
    cv2.putText(vis, str(i), (ppx + 6, ppy - 6), cv2.FONT_HERSHEY_PLAIN, 0.9, (0, 0, 255), 1)
    # heatmap 质心：按 peak 置信度着色（HSV 色相：peak 0=红, 0.5=黄, 1.0=绿）
    if dpx is not None:
        peak = detected[i][3]
        if peak < 0.05:
            continue  # 纯噪声（peak≈0，质心退化到原点），不画
        t = max(0.0, min(1.0, peak))  # 全 0~1 映射，不再偏移
        # HSV: H=0(红)→60(黄)→120(绿)，随 peak 线性
        hsv = np.array([[[int(t * 120), 220, 255]]], dtype=np.uint8)
        bgr = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)[0][0]
        gcol = (int(bgr[0]), int(bgr[1]), int(bgr[2]))
        radius = 3 + int(4 * t)  # 高 peak 点更大
        cv2.circle(vis, (int(dpx), int(dpy)), radius, gcol, -1)
        cv2.putText(vis, str(i), (int(dpx) + 5, int(dpy) + 12), cv2.FONT_HERSHEY_PLAIN, 0.9, (0, 200, 0), 1)
        # outlier 连一条黄线显示偏差
        if not inl:
            cv2.line(vis, (ppx, ppy), (int(dpx), int(dpy)), (0, 255, 255), 1)

tag = os.path.splitext(os.path.basename(KALI_IMG))[0]
os.makedirs(KALI_OUT, exist_ok=True)
cv2.imwrite(os.path.join(KALI_OUT, f"{tag}_H_inspect.jpg"), vis, [cv2.IMWRITE_JPEG_QUALITY, 92])

# 逐点表
rows = []
errs_all = []
for i in range(nbp):
    dpx, dpy = detected[i][1], detected[i][2]
    if dpx is None:
        rows.append({
            "idx": i, "world_x": COURT_PTS[i][0], "world_y": COURT_PTS[i][1],
            "proj_px": round(proj[i][0], 1), "proj_py": round(proj[i][1], 1),
            "det_px": None, "det_py": None, "err_px": None,
            "inlier": 0, "peak": round(detected[i][3], 3),
        })
        continue
    err = float(np.hypot(proj[i][0] - dpx, proj[i][1] - dpy))
    errs_all.append(err)
    rows.append({
        "idx": i, "world_x": COURT_PTS[i][0], "world_y": COURT_PTS[i][1],
        "proj_px": round(proj[i][0], 1), "proj_py": round(proj[i][1], 1),
        "det_px": round(dpx, 1), "det_py": round(dpy, 1), "err_px": round(err, 1),
        "inlier": 1 if i in inlier_set else 0, "peak": round(detected[i][3], 3),
    })

csv_path = os.path.join(KALI_OUT, f"{tag}_H_inspect.csv")
with open(csv_path, "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
    w.writeheader(); w.writerows(rows)

n_in = len(inlier_set)
# inlier err（参与求 H 且 RANSAC 留下的点）+ 未参与强响应点 err（外推预测能力）
in_h = [float(r["err_px"]) for r in rows if r["idx"] in inlier_set and r["err_px"]]
not_in_h = [r for r in rows if int(r["idx"]) not in set(valid_idx)
            and float(r["peak"]) >= KP_CONF_MIN and r["err_px"]]
not_in_h_errs = [float(r["err_px"]) for r in not_in_h]
med = float(np.median(in_h)) if in_h else float("nan")
ext_med = float(np.median(not_in_h_errs)) if not_in_h_errs else float("nan")
json.dump({
    "img": KALI_IMG, "mode": f"top{TOPN}_peak",
    "n_H_points": len(valid_idx), "n_inliers": n_in,
    "inlier_median_err": round(med, 2),
    "n_strong_not_in_H": len(not_in_h),
    "not_in_H_strong_median_err": round(ext_med, 2),
    "H": H.tolist(),
    "outliers_idx": sorted([i for i in range(nbp) if i not in inlier_set]),
}, open(os.path.join(KALI_OUT, f"{tag}_H_inspect.json"), "w"), indent=2, ensure_ascii=False)

print(f"[inspect] H用{len(valid_idx)}点 | inlier{n_in}中位err={med:.1f}px | "
      f"未参与强响应{len(not_in_h)}点中位err={ext_med:.1f}px", flush=True)
print(f"[inspect] outliers idx: {sorted([i for i in range(nbp) if i not in inlier_set])}", flush=True)
print(f"[inspect] -> {KALI_OUT}/{tag}_H_inspect.{{jpg,csv,json}}", flush=True)
