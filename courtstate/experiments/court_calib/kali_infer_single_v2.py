"""Tightened KaliCalib inference. 收紧筛选，置信度/拟合度不够不画线。

新增筛选（env 可调）:
  KP_CONF_MIN   热力图峰值下限              默认 0.30
  KP_SHARP_MIN  峰度(峰值/patch均值)下限     默认 3.0
  RANSAC_THRESH 重投影内点阈值 px            默认 15.0（原 35）
  RANSAC_CONF   RANSAC confidence           默认 0.999
  MIN_INLIERS   最小内点数，不够不画线        默认 25
  MAX_MED_ERR   内点中位误差 px 上限，超标不画 默认 8.0
"""
from __future__ import annotations
import os, sys, json
import numpy as np
import cv2
import torch
import torchvision.transforms as transforms

KALI_ROOT = os.environ.get("KALI_ROOT", os.path.expanduser("~/kalic/2022-winners-camera-calibration-challenge"))
KALI_IMG = os.environ["KALI_IMG"]
KALI_OUT = os.environ.get("KALI_OUT", "/tmp/kali_v2")
MODEL_PATH = os.environ.get("KALI_MODEL", os.path.join(KALI_ROOT, "models/model_test.pth"))
IMG_W, IMG_H = 960, 540

KP_CONF_MIN = float(os.environ.get("KP_CONF_MIN", "0.30"))
KP_SHARP_MIN = float(os.environ.get("KP_SHARP_MIN", "3.0"))
RANSAC_THRESH = float(os.environ.get("RANSAC_THRESH", "15.0"))
RANSAC_CONF = float(os.environ.get("RANSAC_CONF", "0.999"))
MIN_INLIERS = int(os.environ.get("MIN_INLIERS", "25"))
MAX_MED_ERR = float(os.environ.get("MAX_MED_ERR", "8.0"))

sys.path.insert(0, KALI_ROOT)
from kalicalib.model_resnet import makeModel  # noqa: E402

os.makedirs(KALI_OUT, exist_ok=True)


def get_field_points() -> np.ndarray:
    FL, FW = 2800, 1500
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


COURT_PTS = get_field_points()[:-2][:, :2]


def _proj(H, pts):
    p = cv2.perspectiveTransform(pts.reshape(1, -1, 2).astype(np.float32), H)[0]
    return p.astype(np.int32)


def draw_court(img, H, color=(0, 0, 255), thick=3, FL=2800, FW=1500, basket_pts=None):
    """全场（CBA 适配版）：罚球圈半径 180→140，三秒区宽 580→510、长 580→515。

    basket_pts: 可选 {"near": (x,y), "far": (x,y)} 画面坐标篮筐质心。
    给定时近端三分弧改用画面圆心（规避 H 把近篮筐投出画面），弧半径用 H 在篮筐
    处的局部尺度估计（675cm → px）。无则走原 H 投影。
    """
    cy = FW / 2
    bx_near, bx_far = 157.5, FL - 157.5
    KEY_W = 510      # 三秒区宽度，原 580，往里收 ~35×2
    KEY_L = 580      # 三秒区长度，保持不变
    FT_R = 140       # 罚球圈半径，原 180，往里收 40
    outl = _proj(H, np.array([[0, 0], [FL, 0], [FL, FW], [0, FW]]))
    cv2.polylines(img, [outl], True, color, thick)
    mid = _proj(H, np.array([[FL / 2, 0], [FL / 2, FW]]))
    cv2.line(img, tuple(mid[0]), tuple(mid[1]), color, thick)
    n = 40
    cc = _proj(H, np.array([[FL / 2 + 180 * np.cos(2 * np.pi * k / n), cy + 180 * np.sin(2 * np.pi * k / n)] for k in range(n + 1)]))
    cv2.polylines(img, [cc], True, color, thick)
    for kx in (0, FL - KEY_L):
        cv2.polylines(img, [_proj(H, np.array([[kx, cy - KEY_W / 2], [kx + KEY_L, cy - KEY_W / 2], [kx + KEY_L, cy + KEY_W / 2], [kx, cy + KEY_W / 2]]))], True, color, thick)
    for fx in (KEY_L, FL - KEY_L):
        ft = _proj(H, np.array([[fx + FT_R * np.cos(2 * np.pi * k / n), cy + FT_R * np.sin(2 * np.pi * k / n)] for k in range(n + 1)]))
        cv2.polylines(img, [ft], True, color, thick)
    for bx in (120, FL - 120):
        bb = _proj(H, np.array([[bx, cy - 90], [bx, cy + 90]]))
        cv2.line(img, tuple(bb[0]), tuple(bb[1]), (0, 255, 255), thick)
    for bx, base_x in ((bx_near, 0), (bx_far, FL)):
        t_lo, t_hi = -1.2, 1.2
        y_lo = cy + 675 * np.sin(t_lo)
        y_hi = cy + 675 * np.sin(t_hi)
        x_arc_end = bx + 675 * np.cos(t_lo)
        side = "near" if bx == bx_near else "far"
        bpt = (basket_pts or {}).get(side)
        if bpt is not None:
            # 画面圆：圆心=篮筐质心，半径=675cm 在 H 篮筐处局部尺度 (px/cm)
            bx1, by1 = _proj(H, np.array([[bx, cy]], dtype=np.float32))[0]
            bx2, _ = _proj(H, np.array([[bx + 1.0, cy]], dtype=np.float32))[0]
            scale = float(np.hypot(bx2 - bx1, 0))  # 1cm → px 沿球场 x（近似各向同性）
            r_px = 675.0 * scale if scale > 0 else 60.0
            arc = np.array([[bpt[0] + r_px * np.cos(t), bpt[1] + r_px * np.sin(t)]
                            for t in np.linspace(t_lo, t_hi, 40)], dtype=np.int32)
            cv2.polylines(img, [arc], False, color, thick)
            # 弧两端直线段：从端点向底线方向（画面近似水平延伸到画面边缘附近）
            for tend in (arc[0], arc[-1]):
                edge = np.array([[0, tend[1]], [tend[0], tend[1]]], dtype=np.int32)
                cv2.polylines(img, [edge], False, color, thick)
        else:
            arc = _proj(H, np.array([[bx + 675 * np.cos(t), cy + 675 * np.sin(t)] for t in np.linspace(t_lo, t_hi, 40)]))
            cv2.polylines(img, [arc], False, color, thick)
            seg = _proj(H, np.array([[base_x, y_lo], [x_arc_end, y_lo]]))
            cv2.polylines(img, [seg], False, color, thick)
            seg2 = _proj(H, np.array([[base_x, y_hi], [x_arc_end, y_hi]]))
            cv2.polylines(img, [seg2], False, color, thick)
    return img


dev = "cuda" if torch.cuda.is_available() else "cpu"
print(f"[v2] dev={dev} conf>={KP_CONF_MIN} sharp>={KP_SHARP_MIN} "
      f"ransac={RANSAC_THRESH}px@{RANSAC_CONF} min_inliers={MIN_INLIERS} max_med_err={MAX_MED_ERR}", flush=True)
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

# 第一道：峰值 + 峰度筛选
src, dst, kept, dropped = [], [], [], []
for i in range(nbp):
    hm_i = out[i]
    peak = float(hm_i.max())
    if peak < KP_CONF_MIN:
        dropped.append((i, "low_conf", peak))
        continue
    # 峰度：峰值 / 整 patch 均值（弥散响应=低峰度=认错嫌疑）
    sharp = peak / (hm_i.mean() + 1e-6)
    if sharp < KP_SHARP_MIN:
        dropped.append((i, "low_sharp", round(sharp, 2)))
        continue
    M = cv2.moments(pmap[i])
    if M["m00"] == 0:
        dropped.append((i, "no_mass", peak))
        continue
    cy = M["m01"] / M["m00"]
    cx = M["m10"] / M["m00"]
    src.append(COURT_PTS[i])
    dst.append([cx * 4, cy * 4])
    kept.append({"idx": i, "conf": round(peak, 3), "sharp": round(sharp, 2)})

print(f"[v2] 第一道：通过 {len(src)}/{nbp}，丢弃 {len(dropped)}", flush=True)

H, med, n_in, draw = None, None, 0, False
if len(src) >= 4:
    H, mask = cv2.findHomography(
        np.array(src, dtype=np.float32), np.array(dst, dtype=np.float32),
        cv2.RANSAC, RANSAC_THRESH, confidence=RANSAC_CONF, maxIters=5000,
    )
    if H is not None and mask is not None:
        inlier = mask.ravel().astype(bool)
        proj = cv2.perspectiveTransform(np.array(src, dtype=np.float32).reshape(1, -1, 2), H)[0]
        errs = np.linalg.norm(proj - np.array(dst, dtype=np.float32), axis=1)
        inl_errs = errs[inlier]
        med = float(np.median(inl_errs)) if inl_errs.size else float("nan")
        n_in = int(inlier.sum())
        # 第二道：质量门槛
        if n_in >= MIN_INLIERS and med <= MAX_MED_ERR:
            draw = True
        else:
            print(f"[v2] 质量不达标：内点 {n_in}<{MIN_INLIERS} 或 中位误差 {med:.1f}>{MAX_MED_ERR} → 不画线", flush=True)

ov = small.copy()
# 画保留点（绿=通过第一道）
for s, d in zip(src, dst):
    cv2.circle(ov, (int(d[0]), int(d[1])), 3, (0, 255, 0), -1)
# 篮筐质心画面坐标作三分弧圆心。idx 训练定义(91=近,92=远)在单帧不可靠——
# H 会把近篮筐投出画面，无法用 H 判定。改按画面 y：透视下 y 大(画面下方)=近相机=球场近端。
basket_pts = {}
cents = []
for ch in (out.shape[0] - 2, out.shape[0] - 1):
    if float(out[ch].max()) < 0.5:
        continue
    M = cv2.moments(pmap[ch])
    if M["m00"] == 0:
        continue
    cents.append((M["m10"] / M["m00"] * 4, M["m01"] / M["m00"] * 4))
if len(cents) == 2:
    cents.sort(key=lambda p: p[1])  # y 小=远, y 大=近
    basket_pts = {"far": cents[0], "near": cents[1]}
elif len(cents) == 1:
    basket_pts = {"near": cents[0]}  # 只检到一个，假定近端
if draw:
    ov = draw_court(ov, H, color=(0, 0, 255), thick=3, basket_pts=basket_pts or None)
else:
    # 画一行说明文字
    cv2.putText(ov, "REJECTED: low quality", (20, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2, cv2.LINE_AA)

tag = os.path.splitext(os.path.basename(KALI_IMG))[0]
cv2.imwrite(os.path.join(KALI_OUT, f"{tag}_v2.jpg"), ov, [cv2.IMWRITE_JPEG_QUALITY, 92])
json.dump({
    "img": KALI_IMG, "passed_kp": len(src), "dropped": len(dropped),
    "inliers": n_in, "median_err_px": round(med, 2) if med == med else None,
    "drawn": draw,
    "params": {"KP_CONF_MIN": KP_CONF_MIN, "KP_SHARP_MIN": KP_SHARP_MIN,
               "RANSAC_THRESH": RANSAC_THRESH, "MIN_INLIERS": MIN_INLIERS, "MAX_MED_ERR": MAX_MED_ERR},
}, open(os.path.join(KALI_OUT, f"{tag}_v2.json"), "w"), indent=2, ensure_ascii=False)
status = "DRAWN" if draw else "REJECTED"
print(f"[v2] {tag}: kp={len(src)} inliers={n_in} med_err={med if med==med else 'NA'} → {status}", flush=True)
