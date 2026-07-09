"""混合定位 demo：密集区局部仿射，稀疏区全局 H。
输入：画面坐标 → 输出：世界坐标 + 定位方式（local/H）+ 置信度。"""
from __future__ import annotations
import os, sys, numpy as np, cv2, torch
import torchvision.transforms as transforms

KALI_ROOT = os.environ.get("KALI_ROOT", "/tmp/kali_pkg")
KALI_IMG = os.environ["KALI_IMG"]
KALI_OUT = os.environ.get("KALI_OUT", "/tmp/kali_hybrid")
MODEL_PATH = os.environ.get("KALI_MODEL", "/tmp/kali_repo_models/model_test.pth")
KP_CONF_MIN = float(os.environ.get("KP_CONF_MIN", "0.5"))
NEAR_ACCEPT_PX = float(os.environ.get("NEAR_ACCEPT_PX", "30"))
MIN_ANCHORS_LOCAL = int(os.environ.get("MIN_ANCHORS_LOCAL", "3"))  # 局部仿射最少锚点
ANCHOR_RADIUS_PX = float(os.environ.get("ANCHOR_RADIUS_PX", "200"))  # 局部搜索半径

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

def weighted_H(pairs_w):
    pw = np.array([[COURT[i][0], COURT[i][1]] for i, _, _ in pairs_w], dtype=np.float64)
    pi = np.array([[x, y] for _, x, y in pairs_w], dtype=np.float64)
    def norm(p):
        c = p.mean(0); d = np.linalg.norm(p - c, axis=1).mean() or 1; s = np.sqrt(2) / d
        return (p - c) * s, np.array([[s, 0, -s * c[0]], [0, s, -s * c[1]], [0, 0, 1]])
    pw_n, Tw = norm(pw); pi_n, Ti = norm(pi); A = []
    for k in range(len(pairs_w)):
        x, y = pw_n[k]; xp, yp = pi_n[k]
        A.append(np.array([-x, -y, -1, 0, 0, 0, xp * x, xp * y, xp]))
        A.append(np.array([0, 0, 0, -x, -y, -1, yp * x, yp * y, yp]))
    _, _, Vt = np.linalg.svd(np.array(A)); Hn = Vt[-1].reshape(3, 3)
    H = np.linalg.inv(Ti) @ Hn @ Tw; return H / H[2, 2]

def local_affine(anchors_world, anchors_img, target_img):
    """3+ 锚点拟合局部仿射：img→world。返回 world (x,y)。"""
    src = anchors_img.astype(np.float64)  # N x 2 (img)
    dst = anchors_world.astype(np.float64)  # N x 2 (world)
    # 求解 [src 1] @ A = dst，A 是 3x2
    A_mat = np.hstack([src, np.ones((len(src), 1))])
    sol, *_ = np.linalg.lstsq(A_mat, dst, rcond=None)  # 3x2
    tp = np.array([target_img[0], target_img[1], 1.0])
    return tp @ sol  # (2,)

dev = "mps" if torch.backends.mps.is_available() else "cpu"
print(f"[hybrid] dev={dev}", flush=True)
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

# 1. far inlier + 迭代 near = 可信锚点库
far_idx = [i for i in det if COURT[i][1] < 1000]
fs = np.array([[COURT[i][0], COURT[i][1]] for i in far_idx], dtype=np.float32)
fd = np.array([[det[i][0], det[i][1]] for i in far_idx], dtype=np.float32)
_, mask = cv2.findHomography(fs, fd, cv2.RANSAC, 15.0, maxIters=2000)
far_inl = [far_idx[k] for k in range(len(far_idx)) if mask.ravel().astype(bool)[k]]
anchors = list(far_inl)  # idx 列表
pairs_w = [(i, det[i][0], det[i][1]) for i in far_inl]
# 迭代加 near
for _ in range(3):
    H = weighted_H(pairs_w)
    proj = cv2.perspectiveTransform(COURT.reshape(1, -1, 2).astype(np.float32), H.astype(np.float32))[0]
    new = []
    for i in det:
        if i in anchors or COURT[i][1] < 1000: continue
        px, py, pk = det[i]
        err = float(np.hypot(proj[i][0] - px, proj[i][1] - py))
        if err < NEAR_ACCEPT_PX and pk >= 0.7:
            new.append(i); anchors.append(i); pairs_w.append((i, px, py))
    if not new: break
H = weighted_H(pairs_w)
H_inv = np.linalg.inv(H)  # image → world
print(f"[hybrid] 可信锚点 {len(anchors)} 个（far {len(far_inl)} + near {len(anchors)-len(far_inl)}）", flush=True)

# 2. 混合定位函数
def locate(img_x, img_y):
    """返回 (world_x, world_y, method, n_local_anchors)。"""
    # 半径内找锚点
    cand = [(i, np.hypot(det[i][0]-img_x, det[i][1]-img_y)) for i in anchors]
    cand = [(i, d) for i, d in cand if d < ANCHOR_RADIUS_PX]
    cand.sort(key=lambda c: c[1])
    if len(cand) >= MIN_ANCHORS_LOCAL:
        # 局部仿射（用半径内全部，加权距离）
        idxs = [c[0] for c in cand]
        aw = np.array([COURT[i] for i in idxs])
        ai = np.array([[det[i][0], det[i][1]] for i in idxs])
        wpt = local_affine(aw, ai, (img_x, img_y))
        return float(wpt[0]), float(wpt[1]), "local", len(cand)
    else:
        # 全局 H 外推
        wp = cv2.perspectiveTransform(np.array([[[img_x, img_y]]], dtype=np.float32), H_inv.astype(np.float32))[0][0]
        return float(wp[0]), float(wp[1]), "H", len(cand)

# 3. demo：模拟几个球员位置（画面坐标），跑定位
print(f"\n[hybrid] demo 定位结果：", flush=True)
# 挑画面不同区域的位置测试
test_points = [
    ("远端中场", 480, 260),   # 应在 far 区，锚点密
    ("画面中右", 700, 380),
    ("画面左下", 200, 450),
    ("画面右下", 800, 450),
    ("画面中下", 480, 440),
    ("近端底", 480, 500),
]
results = []
for name, ix, iy in test_points:
    wx, wy, method, n = locate(ix, iy)
    in_court = "场内" if 0 <= wx <= 2800 and 0 <= wy <= 1500 else f"场外"
    print(f"  {name} 画面({ix},{iy}) → 世界({wx:.0f},{wy:.0f}) {in_court} | {method} 锚点{n}", flush=True)
    results.append({"name": name, "img": (ix, iy), "world": (wx, wy), "method": method, "n_anchors": n})

# 4. 可视化：画面上标测试点 + 锚点；场地俯视图上标定位结果
vis = small.copy()
for i in anchors:
    col = (0, 255, 0) if COURT[i][1] < 1000 else (0, 180, 255)
    cv2.circle(vis, (int(det[i][0]), int(det[i][1])), 4, col, -1)
for r in results:
    ix, iy = r["img"]
    cv2.drawMarker(vis, (ix, iy), (0, 0, 255), cv2.MARKER_CROSS, 20, 2)
    cv2.putText(vis, f'{r["name"]}\n({r["world"][0]:.0f},{r["world"][1]:.0f})',
                (ix + 8, iy + 5), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 0, 255), 1)

# 场地俯视图：定位结果
top = np.full((540, 960, 3), 240, np.uint8)
def w2p(x, y): return (int(x * 960 / FL), int((FW - y) * 540 / FW))
cv2.rectangle(top, w2p(0, FW), w2p(FL, 0), (180, 180, 180), 2)
for r in results:
    wx, wy = r["world"]
    if 0 <= wx <= FL and 0 <= wy <= FW:
        p = w2p(wx, wy)
        col = (0, 200, 0) if r["method"] == "local" else (0, 100, 255)
        cv2.drawMarker(top, p, col, cv2.MARKER_SQUARE, 16, 2)
        cv2.putText(top, r["name"], (p[0] + 8, p[1] + 5), cv2.FONT_HERSHEY_SIMPLEX, 0.4, col, 1)

tag = os.path.splitext(os.path.basename(KALI_IMG))[0]
os.makedirs(KALI_OUT, exist_ok=True)
cv2.imwrite(f"{KALI_OUT}/{tag}_locate.jpg", vis, [cv2.IMWRITE_JPEG_QUALITY, 92])
cv2.imwrite(f"{KALI_OUT}/{tag}_topview.jpg", top, [cv2.IMWRITE_JPEG_QUALITY, 92])
print(f"\n[hybrid] -> {KALI_OUT}/{tag}_locate.jpg（画面+测试点）, _topview.jpg（俯视图定位）", flush=True)
