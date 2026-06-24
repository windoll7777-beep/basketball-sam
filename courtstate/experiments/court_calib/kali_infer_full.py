"""Full-court KaliCalib inference on CBA frames. No deepsport data deps."""
import sys, glob, os, json
sys.path.insert(0, "/tmp/KaliCalib-main")
import numpy as np, cv2, torch
import torchvision.transforms as transforms

MODEL_PATH = "/tmp/KaliCalib-main/models/model_test.pth"
IMG_W, IMG_H = 960, 540
FRAMES = sorted(glob.glob("/tmp/cba_top/*/t*.jpg"))
OUT = "/tmp/kali_full"; os.makedirs(OUT, exist_ok=True)


def get_field_points():
    FL, FW = 2800, 1500
    pts, u0, r, u, s = [], 175, 30, 175, 0
    for j in range(7):
        for i in range(13):
            pts.append([i * FL / 12, FW - s, 0])
        s += u; u += r
    bxs = 120 + 15 + 45 / 2
    pts.append([bxs, FW / 2, -305])
    pts.append([FL - bxs, FW / 2, -305])
    return np.array(pts, dtype=float)


FP3D = get_field_points()
FP2D = FP3D[:, :2]
COURT_PTS = FP2D[:-2]  # 91 on-plane points


def _proj(H, pts):
    p = cv2.perspectiveTransform(pts.reshape(1, -1, 2).astype(np.float32), H)[0]
    return p.astype(np.int32)


def draw_court(img, H, color=(0, 0, 255), thick=3, FL=2800, FW=1500):
    """Full FIBA court: both halves + 2 baskets + center circle."""
    h, w = img.shape[:2]
    cy = FW / 2
    bx_near, bx_far = 157.5, FL - 157.5
    # ---- full outline ----
    outl = _proj(H, np.array([[0, 0], [FL, 0], [FL, FW], [0, FW]]))
    cv2.polylines(img, [outl], True, color, thick)
    # ---- center line (full height) ----
    mid = _proj(H, np.array([[FL / 2, 0], [FL / 2, FW]]))
    cv2.line(img, tuple(mid[0]), tuple(mid[1]), color, thick)
    # ---- center circle ----
    n = 48
    cc = _proj(H, np.array([[FL / 2 + 180 * np.cos(2 * np.pi * k / n), cy + 180 * np.sin(2 * np.pi * k / n)] for k in range(n + 1)]))
    cv2.polylines(img, [cc], True, color, thick)
    # ---- two key/paint rectangles ----
    for kx in (0, FL - 580):
        key = _proj(H, np.array([[kx, cy - 290], [kx + 580, cy - 290], [kx + 580, cy + 290], [kx, cy + 290]]))
        cv2.polylines(img, [key], True, color, thick)
    # ---- two free-throw circles ----
    for fx in (580, FL - 580):
        ft = _proj(H, np.array([[fx + 180 * np.cos(2 * np.pi * k / n), cy + 180 * np.sin(2 * np.pi * k / n)] for k in range(n + 1)]))
        cv2.polylines(img, [ft], True, color, thick)
    # ---- two backboards (yellow) ----
    for bx in (120, FL - 120):
        bb = _proj(H, np.array([[bx, cy - 90], [bx, cy + 90]]))
        cv2.line(img, tuple(bb[0]), tuple(bb[1]), (0, 255, 255), thick)
    # ---- two 3-point arcs + corner straight segments ----
    for bx, base_x in ((bx_near, 0), (bx_far, FL)):
        t_lo, t_hi = -1.2, 1.2
        y_lo = cy + 675 * np.sin(t_lo)
        y_hi = cy + 675 * np.sin(t_hi)
        x_arc_end = bx + 675 * np.cos(t_lo)
        arc = _proj(H, np.array([[bx + 675 * np.cos(t), cy + 675 * np.sin(t)] for t in np.linspace(t_lo, t_hi, 40)]))
        cv2.polylines(img, [arc], False, color, thick)
        seg = _proj(H, np.array([[base_x, y_lo], [x_arc_end, y_lo]]))
        cv2.polylines(img, [seg], False, color, thick)
        seg2 = _proj(H, np.array([[base_x, y_hi], [x_arc_end, y_hi]]))
        cv2.polylines(img, [seg2], False, color, thick)
    return img


print("loading model...", flush=True)
from kalicalib.model_resnet import makeModel
dev = "mps" if torch.backends.mps.is_available() else "cpu"
model = makeModel().to(dev)
model.load_state_dict(torch.load(MODEL_PATH, map_location=dev))
model.eval()
print(f"ready on {dev}", flush=True)

tf = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])

results = []
for f in FRAMES:
    ori = cv2.imread(f)
    if ori is None: continue
    oh, ow = ori.shape[:2]
    small = cv2.resize(ori, (IMG_W, IMG_H))
    img = tf(small).to(dev).unsqueeze(0)
    with torch.no_grad():
        hm = model(img)
    out = hm[0].cpu().numpy()
    nbp = out.shape[0] - 1 - 2
    pix = np.swapaxes(out, 0, 2)
    pixmax = np.max(pix, axis=2, keepdims=True)
    pmap = np.swapaxes((pix == pixmax).astype(np.uint8), 0, 2)
    src, dst = [], []
    ov = small.copy()
    for i in range(nbp):
        M = cv2.moments(pmap[i])
        if M["m00"] == 0: continue
        cy = M["m01"] / M["m00"]; cx = M["m10"] / M["m00"]
        py, px = cy * 4, cx * 4
        src.append(COURT_PTS[i])
        dst.append([px, py])
        cv2.circle(ov, (int(px), int(py)), 4, (0, 0, 255), -1)
    H = None
    if len(src) >= 4:
        H, keep = cv2.findHomography(np.array(src), np.array(dst), cv2.RANSAC, 35, maxIters=2000)
    tag = os.path.basename(os.path.dirname(f)) + "_" + os.path.basename(f).replace(".jpg", "")
    if H is not None:
        ov = draw_court(ov, H)
    cv2.imwrite(f"{OUT}/{tag}.jpg", ov, [int(cv2.IMWRITE_JPEG_QUALITY), 82])
    results.append({"frame": tag, "n_kp": len(src), "H": "ok" if H is not None else None})
    print(f"  {tag}: kp={len(src)} H={'OK' if H is not None else 'NONE'}", flush=True)

json.dump(results, open(f"{OUT}/diag.json", "w"), indent=2)
print(f"DONE -> {OUT}", flush=True)
