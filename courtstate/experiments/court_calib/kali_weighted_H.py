"""加权求 H：远端+中场主权重，近底线 usable 辅助。

DLT 加权最小二乘解单应矩阵：
  对每个点对，权 w_i 缩放其 DLT 行，SVD 取最小奇异值对应向量。
"""
from __future__ import annotations
import os, sys, csv, json
import numpy as np, cv2, torch
import torchvision.transforms as transforms

KALI_ROOT = os.environ.get("KALI_ROOT", "/tmp/kali_pkg")
KALI_IMG = os.environ["KALI_IMG"]
KALI_OUT = os.environ.get("KALI_OUT", "/tmp/kali_weighted")
MODEL_PATH = os.environ.get("KALI_MODEL", "/tmp/kali_repo_models/model_test.pth")
CROSSVAL_CSV = os.environ.get("CROSSVAL_CSV", "/tmp/kali_crossval/near_crossval.csv")
KP_CONF_MIN = float(os.environ.get("KP_CONF_MIN", "0.5"))
# 权重表（按区域）
W_FAR = float(os.environ.get("W_FAR", "1.0"))      # 远端+中场 y<1000
W_USABLE = float(os.environ.get("W_USABLE", "0.5"))  # 近底线 usable
W_BORDER = float(os.environ.get("W_BORDER", "0.2"))  # 近底线 borderline
# W_REJECT = 0 丢弃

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
    pts.append([bxs, FW / 2, -305]); pts.append([FL - bxs, FW / 2, -305])
    return np.array(pts, dtype=float)


COURT = field_pts()[:-2][:, :2]
verdict = {}  # idx -> 'usable'|'borderline'|'reject'
if os.path.isfile(CROSSVAL_CSV):
    for r in csv.DictReader(open(CROSSVAL_CSV)):
        verdict[int(r["idx"])] = r["verdict"]

dev = "mps" if torch.backends.mps.is_available() else "cpu"
print(f"[wH] dev={dev} 权重: far={W_FAR} usable={W_USABLE} border={W_BORDER} reject=0", flush=True)
model = makeModel().to(dev)
model.load_state_dict(torch.load(MODEL_PATH, map_location=dev))
model.eval()
tf = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])

ori = cv2.imread(KALI_IMG)
small = cv2.resize(ori, (960, 540))
with torch.no_grad():
    hm = model(tf(small).to(dev).unsqueeze(0))
out = hm[0].cpu().numpy()
nbp = out.shape[0] - 1 - 2
pix = np.swapaxes(out, 0, 2)
pixmax = np.max(pix, axis=2, keepdims=True)
pmap = np.swapaxes((pix == pixmax).astype(np.uint8), 0, 2)

# 收集点 + 权重
pairs = []  # (world_x, world_y, img_x, img_y, weight, idx, region)
for i in range(nbp):
    peak = float(out[i].max())
    M = cv2.moments(pmap[i])
    if M["m00"] == 0 or peak < KP_CONF_MIN:
        continue
    cx = M["m10"] / M["m00"]; cy = M["m01"] / M["m00"]
    wx, wy = COURT[i]
    if wy < 1000:
        w, region = W_FAR, "far"
    else:
        v = verdict.get(i)
        if v == "usable":
            w, region = W_USABLE, "near_usable"
        elif v == "borderline":
            w, region = W_BORDER, "near_border"
        else:
            w, region = 0.0, "near_reject"  # reject 或无验证记录的近底线点丢弃
    if w <= 0:
        continue
    pairs.append((wx, wy, cx * 4, cy * 4, w, i, region))

n_far = sum(1 for p in pairs if p[6] == "far")
n_usable = sum(1 for p in pairs if p[6] == "near_usable")
n_border = sum(1 for p in pairs if p[6] == "near_border")
print(f"[wH] 喂 H：far={n_far} usable={n_usable} border={n_border} 共 {len(pairs)} 点", flush=True)


def solve_weighted_H(pairs):
    """加权 DLT：每个点对贡献两行（缩放后），SVD 解。"""
    A = []
    for wx, wy, ix, iy, w, _, _ in pairs:
        # 归一化提升数值稳定性（Hartley）
        row1 = w * np.array([-wx, -wy, -1, 0, 0, 0, ix * wx, ix * wy, ix])
        row2 = w * np.array([0, 0, 0, -wx, -wy, -1, iy * wx, iy * wy, iy])
        A.append(row1); A.append(row2)
    A = np.array(A)
    _, _, Vt = np.linalg.svd(A)
    H = Vt[-1].reshape(3, 3)
    return H / H[2, 2]


def solve_weighted_H_normalized(pairs):
    """Hartley 归一化 + 加权 DLT（数值更稳）。"""
    pts_w = np.array([[p[0], p[1]] for p in pairs], dtype=np.float64)
    pts_i = np.array([[p[2], p[3]] for p in pairs], dtype=np.float64)
    ws = np.array([p[4] for p in pairs], dtype=np.float64)

    def normalize(pts):
        c = pts.mean(axis=0)
        d = np.linalg.norm(pts - c, axis=1).mean() or 1.0
        s = np.sqrt(2) / d
        T = np.array([[s, 0, -s * c[0]], [0, s, -s * c[1]], [0, 0, 1]])
        pts_n = (pts - c) * s
        return pts_n, T

    pts_w_n, T_w = normalize(pts_w)
    pts_i_n, T_i = normalize(pts_i)

    A = []
    for i in range(len(pairs)):
        x, y = pts_w_n[i]; xp, yp = pts_i_n[i]; w = ws[i]
        row1 = w * np.array([-x, -y, -1, 0, 0, 0, xp * x, xp * y, xp])
        row2 = w * np.array([0, 0, 0, -x, -y, -1, yp * x, yp * y, yp])
        A.append(row1); A.append(row2)
    A = np.array(A)
    _, _, Vt = np.linalg.svd(A)
    Hn = Vt[-1].reshape(3, 3)
    H = np.linalg.inv(T_i) @ Hn @ T_w
    return H / H[2, 2]


# 两阶段：先 RANSAC（far 点主导）剔离群，再加权 DLT 只用 inlier
far_src = np.array([[p[0], p[1]] for p in pairs if p[6] == "far"], dtype=np.float32)
far_dst = np.array([[p[2], p[3]] for p in pairs if p[6] == "far"], dtype=np.float32)
H_init, mask = cv2.findHomography(far_src, far_dst, cv2.RANSAC, 15.0, maxIters=2000)
if mask is None:
    H_init, _ = cv2.findHomography(far_src, far_dst, 0)
    mask = np.ones((len(far_src), 1), dtype=np.uint8)

# far inlier 索引（在 pairs 中的位置）
far_indices = [k for k, p in enumerate(pairs) if p[6] == "far"]
keep = set(far_indices[k] for k in range(len(far_src)) if mask.ravel().astype(bool)[k])
# 近底线 usable/border 全保留（跨帧验证过的）
keep.update(k for k, p in enumerate(pairs) if p[6] in ("near_usable", "near_border"))
pairs_inlier = [pairs[k] for k in sorted(keep)]
n_far_inl = sum(1 for p in pairs_inlier if p[6] == "far")
print(f"[wH] RANSAC 预筛：far inlier {n_far_inl}/{len(far_src)}，总喂入 {len(pairs_inlier)} 点", flush=True)

H = solve_weighted_H_normalized(pairs_inlier)
# 用 inlier pairs 重算 errs_by_region 的数据来源
pairs = pairs_inlier

# 评估：所有喂入点的重投影 err，按区域分组
proj = cv2.perspectiveTransform(COURT.reshape(1, -1, 2).astype(np.float32), H.astype(np.float32))[0]
from collections import defaultdict
errs_by_region = defaultdict(list)
rows_out = []
for wx, wy, ix, iy, w, idx, region in pairs:
    px, py = proj[idx]
    err = float(np.hypot(px - ix, py - iy))
    errs_by_region[region].append(err)
    rows_out.append({"idx": idx, "region": region, "weight": w,
                     "proj_px": round(px, 1), "proj_py": round(py, 1),
                     "det_px": round(ix, 1), "det_py": round(iy, 1), "err_px": round(err, 1)})

tag = os.path.splitext(os.path.basename(KALI_IMG))[0]
os.makedirs(KALI_OUT, exist_ok=True)
with open(f"{KALI_OUT}/{tag}_weighted_H.csv", "w", newline="") as f:
    w_csv = csv.DictWriter(f, fieldnames=list(rows_out[0].keys())); w_csv.writeheader(); w_csv.writerows(rows_out)

med_all = float(np.median([e for es in errs_by_region.values() for e in es]))
print(f"[wH] 加权 H 求解完成，全部喂入点中位 err {med_all:.1f}px", flush=True)
for region in ["far", "near_usable", "near_border"]:
    es = errs_by_region.get(region, [])
    if es:
        print(f"  {region}: n={len(es)} 中位err={np.median(es):.1f}px max={max(es):.1f}px", flush=True)

# 画可视化
vis = small.copy()
# 喂入点按区域着色：绿=远端，橙=usable，蓝=border；红圈=H投影，实心=检测质心
colmap = {"far": (0, 255, 0), "near_usable": (0, 180, 255), "near_border": (255, 180, 0)}
for r in rows_out:
    idx = r["idx"]; col = colmap[r["region"]]
    px, py = int(r["proj_px"]), int(r["proj_py"])
    dx, dy = int(r["det_px"]), int(r["det_py"])
    cv2.circle(vis, (px, py), 6, col, 2)       # H投影：圈
    cv2.circle(vis, (dx, dy), 4, col, -1)      # 检测：实心
    cv2.line(vis, (px, py), (dx, dy), col, 1)
    cv2.putText(vis, str(idx), (px + 7, py - 7), cv2.FONT_HERSHEY_PLAIN, 0.8, col, 1)
cv2.imwrite(f"{KALI_OUT}/{tag}_weighted_H.jpg", vis, [cv2.IMWRITE_JPEG_QUALITY, 92])

json.dump({"H": H.tolist(), "n_pairs": len(pairs), "median_err_all": round(med_all, 2),
           "errs_by_region": {k: [round(float(np.median(v)), 1), round(float(max(v)), 1)] for k, v in errs_by_region.items()},
           "weights": {"far": W_FAR, "usable": W_USABLE, "border": W_BORDER}},
          open(f"{KALI_OUT}/{tag}_weighted_H.json", "w"), indent=2, ensure_ascii=False)
print(f"[wH] -> {KALI_OUT}/{tag}_weighted_H.{{jpg,csv,json}}", flush=True)
