"""迭代式求 H：far 点求初始 H → 筛选 H 预测误差小的 near 点加入 → 重求 H。
近端高置信且与 far-H 一致的点才辅助，避免噪声近端点拖累。"""
from __future__ import annotations
import os, sys, csv, json
import numpy as np, cv2, torch
import torchvision.transforms as transforms

KALI_ROOT = os.environ.get("KALI_ROOT", "/tmp/kali_pkg")
KALI_IMG = os.environ["KALI_IMG"]
KALI_OUT = os.environ.get("KALI_OUT", "/tmp/kali_iter")
MODEL_PATH = os.environ.get("KALI_MODEL", "/tmp/kali_repo_models/model_test.pth")
KP_CONF_MIN = float(os.environ.get("KP_CONF_MIN", "0.5"))
NEAR_ACCEPT_PX = float(os.environ.get("NEAR_ACCEPT_PX", "30"))  # near 点 H 预测 err<此值才纳入

sys.path.insert(0, KALI_ROOT)
from kalicalib.model_resnet import makeModel  # noqa: E402

FL, FW = 2800, 1500
def field_pts() -> np.ndarray:
    pts, r, u, s = [], 30, 175, 0
    for _ in range(7):
        for i in range(13):
            pts.append([i * FL / 12, FW - s, 0])
        s += u; u += r
    bxs = 120 + 15 + 45 / 2
    pts.append([bxs, FW / 2, -305]); pts.append([FL - bxs, FW / 2, -305])
    return np.array(pts, dtype=float)
COURT = field_pts()[:-2][:, :2]

def weighted_H(pairs):
    pw = np.array([[COURT[i][0], COURT[i][1]] for i, _, _ in pairs], dtype=np.float64)
    pi = np.array([[x, y] for _, x, y in pairs], dtype=np.float64)
    def norm(p):
        c = p.mean(0); d = np.linalg.norm(p - c, axis=1).mean() or 1; s = np.sqrt(2) / d
        return (p - c) * s, np.array([[s, 0, -s * c[0]], [0, s, -s * c[1]], [0, 0, 1]])
    pw_n, Tw = norm(pw); pi_n, Ti = norm(pi)
    A = []
    for k in range(len(pairs)):
        x, y = pw_n[k]; xp, yp = pi_n[k]
        A.append(np.array([-x, -y, -1, 0, 0, 0, xp * x, xp * y, xp]))
        A.append(np.array([0, 0, 0, -x, -y, -1, yp * x, yp * y, yp]))
    _, _, Vt = np.linalg.svd(np.array(A)); Hn = Vt[-1].reshape(3, 3)
    H = np.linalg.inv(Ti) @ Hn @ Tw; return H / H[2, 2]

dev = "mps" if torch.backends.mps.is_available() else "cpu"
print(f"[iter] dev={dev} KP_CONF_MIN={KP_CONF_MIN} NEAR_ACCEPT_PX={NEAR_ACCEPT_PX}", flush=True)
model = makeModel().to(dev)
model.load_state_dict(torch.load(MODEL_PATH, map_location=dev))
model.eval()
tf = transforms.Compose([transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])])

ori = cv2.imread(KALI_IMG); small = cv2.resize(ori, (960, 540))
with torch.no_grad():
    hm = model(tf(small).to(dev).unsqueeze(0))
out = hm[0].cpu().numpy()
pix = np.swapaxes(out, 0, 2); pixmax = np.max(pix, axis=2, keepdims=True)
pmap = np.swapaxes((pix == pixmax).astype(np.uint8), 0, 2)

det = {}
for i in range(91):
    peak = float(out[i].max())
    if peak < KP_CONF_MIN: continue
    M = cv2.moments(pmap[i])
    if M["m00"] == 0: continue
    det[i] = (M["m10"] / M["m00"] * 4, M["m01"] / M["m00"] * 4, peak)

far_idx = [i for i in det if COURT[i][1] < 1000]
near_idx = [i for i in det if COURT[i][1] >= 1000]
fs = np.array([[COURT[i][0], COURT[i][1]] for i in far_idx], dtype=np.float32)
fd = np.array([[det[i][0], det[i][1]] for i in far_idx], dtype=np.float32)
_, mask = cv2.findHomography(fs, fd, cv2.RANSAC, 15.0, maxIters=2000)
far_inl = [far_idx[k] for k in range(len(far_idx)) if mask.ravel().astype(bool)[k]]
print(f"[iter] far RANSAC: {len(far_inl)}/{len(far_idx)} inlier", flush=True)

# 迭代
pairs = [(i, det[i][0], det[i][1]) for i in far_inl]
for it in range(3):  # 最多3轮
    H = weighted_H(pairs)
    proj = cv2.perspectiveTransform(COURT.reshape(1, -1, 2).astype(np.float32), H.astype(np.float32))[0]
    # 找 near 点里 H 预测 err < NEAR_ACCEPT_PX 的
    accepted = []
    for i in near_idx:
        if i in [p[0] for p in pairs]: continue  # 已纳入
        px, py, pk = det[i]
        err = float(np.hypot(proj[i][0] - px, proj[i][1] - py))
        if err < NEAR_ACCEPT_PX and pk >= 0.7:  # 高置信 + H一致
            accepted.append((i, err, pk))
    if not accepted:
        print(f"[iter] 第{it+1}轮：无新 near 点通过，停止", flush=True)
        break
    print(f"[iter] 第{it+1}轮：纳入 {len(accepted)} 个 near 点 {[a[0] for a in accepted]}", flush=True)
    for i, _, _ in accepted:
        pairs.append((i, det[i][0], det[i][1]))
    H = weighted_H(pairs)

# 评估
proj = cv2.perspectiveTransform(COURT.reshape(1, -1, 2).astype(np.float32), H.astype(np.float32))[0]
far_e = [float(np.hypot(proj[i][0]-det[i][0], proj[i][1]-det[i][1])) for i in far_inl]
near_inl = [p[0] for p in pairs if p[0] not in far_inl]
near_e = [float(np.hypot(proj[i][0]-det[i][0], proj[i][1]-det[i][1])) for i in near_inl]
# 所有 near 检测点（含未纳入）的 err
all_near_e = [float(np.hypot(proj[i][0]-det[i][0], proj[i][1]-det[i][1])) for i in near_idx]
print(f"[iter] 结果：far {len(far_inl)}点 err中位{np.median(far_e):.1f}px | "
      f"纳入near {len(near_inl)}点 err{np.median(near_e) if near_e else 0:.1f}px | "
      f"全部near检测点{len(near_idx)}点 err中位{np.median(all_near_e):.1f}px", flush=True)

# 画全场场地线
def draw_court_full(img, H, color=(0, 0, 255), thick=2):
    cy = FW / 2; bx_n, bx_f = 157.5, FL - 157.5
    KEY_W, KEY_L, FT_R = 490, 580, 180
    def proj(pts): return cv2.perspectiveTransform(pts.reshape(1, -1, 2).astype(np.float32), H)[0].astype(np.int32)
    n = 40
    cv2.polylines(img, [proj(np.array([[0, 0], [FL, 0], [FL, FW], [0, FW]]))], True, color, thick)
    cv2.line(img, tuple(proj(np.array([[FL / 2, 0]]))[0]), tuple(proj(np.array([[FL / 2, FW]]))[0]), color, thick)
    cv2.polylines(img, [proj(np.array([[FL / 2 + 180 * np.cos(2 * np.pi * k / n), cy + 180 * np.sin(2 * np.pi * k / n)] for k in range(n + 1)]))], True, color, thick)
    for kx in (0, FL - KEY_L):
        cv2.polylines(img, [proj(np.array([[kx, cy - KEY_W / 2], [kx + KEY_L, cy - KEY_W / 2], [kx + KEY_L, cy + KEY_W / 2], [kx, cy + KEY_W / 2]]))], True, color, thick)
    for fx in (KEY_L, FL - KEY_L):
        cv2.polylines(img, [proj(np.array([[fx + FT_R * np.cos(2 * np.pi * k / n), cy + FT_R * np.sin(2 * np.pi * k / n)] for k in range(n + 1)]))], True, color, thick)
    for bx in (120, FL - 120):
        bb = proj(np.array([[bx, cy - 90], [bx, cy + 90]]))
        cv2.line(img, tuple(bb[0]), tuple(bb[1]), (0, 255, 255), thick)
    for bx in (bx_n, bx_f):
        arc = proj(np.array([[bx + 675 * np.cos(t), cy + 675 * np.sin(t)] for t in np.linspace(-1.2, 1.2, 40)]))
        cv2.polylines(img, [arc], False, color, thick)
    # 纳入的near点标出来（绿=far, 橙=near辅助）
    for i in far_inl:
        cv2.circle(img, (int(det[i][0]), int(det[i][1])), 4, (0, 255, 0), -1)
    for i in near_inl:
        cv2.circle(img, (int(det[i][0]), int(det[i][1])), 4, (0, 180, 255), -1)
    return img

vis = draw_court_full(small.copy(), H)
tag = os.path.splitext(os.path.basename(KALI_IMG))[0]
os.makedirs(KALI_OUT, exist_ok=True)
cv2.imwrite(f"{KALI_OUT}/{tag}_iter_court.jpg", vis, [cv2.IMWRITE_JPEG_QUALITY, 92])
json.dump({"far_inlier": far_inl, "near_assist": near_inl,
           "far_median_err": round(float(np.median(far_e)), 1),
           "all_near_median_err": round(float(np.median(all_near_e)), 1),
           "H": H.tolist()}, open(f"{KALI_OUT}/{tag}_iter.json", "w"), indent=2)
print(f"[iter] -> {KALI_OUT}/{tag}_iter_court.jpg", flush=True)
