"""Standalone KaliCalib inference on CBA frames. No deepsport data deps."""
import sys, glob, os, json
sys.path.insert(0, "/tmp/KaliCalib-main")
import numpy as np, cv2, torch
import torchvision.transforms as transforms

MODEL_PATH = "/tmp/KaliCalib-main/models/model_test.pth"
IMG_W, IMG_H = 960, 540
FRAMES = sorted(glob.glob("/tmp/cba_top/*/t*.jpg"))
OUT = "/tmp/kali_out"; os.makedirs(OUT, exist_ok=True)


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
    """Project template pts (Nx2) to image, clamp to frame."""
    p = cv2.perspectiveTransform(pts.reshape(1, -1, 2).astype(np.float32), H)[0]
    return p.astype(np.int32)


def draw_court(img, H, color=(0, 0, 255), thick=3, FL=2800, FW=1500):
    h, w = img.shape[:2]
    half = FL // 2  # near half: 0..1400 (basket side)
    bx = 157.5      # basket center offset
    # key (paint) corners: width 580/2 each side of center, len 580 from baseline
    kl_y0, kl_y1 = FW // 2 - 290, FW // 2 + 290
    # three-point line: straight part 0.9m from sideline, meets arc r=675
    # backboard line
    # ---- near-half outline ----
    outl = _proj(H, np.array([[0, 0], [half, 0], [half, FW], [0, FW]]))
    cv2.polylines(img, [outl], True, color, thick)
    # half-court line (the far edge of near half)
    mid = _proj(H, np.array([[half, 0], [half, FW]]))
    cv2.line(img, tuple(mid[0]), tuple(mid[1]), color, thick)
    # ---- center circle (at half,0..FW) ----
    n = 40
    cc = _proj(H, np.array([[half + 180 * np.cos(2 * np.pi * k / n), FW / 2 + 180 * np.sin(2 * np.pi * k / n)] for k in range(n + 1)]))
    cv2.polylines(img, [cc], True, color, thick)
    # ---- key / paint rectangle (near basket) ----
    key = _proj(H, np.array([[0, kl_y0], [580, kl_y0], [580, kl_y1], [0, kl_y1]]))
    cv2.polylines(img, [key], True, color, thick)
    # ---- free-throw circle (radius 180 at x=580) ----
    ft = _proj(H, np.array([[580 + 180 * np.cos(2 * np.pi * k / n), FW / 2 + 180 * np.sin(2 * np.pi * k / n)] for k in range(n + 1)]))
    cv2.polylines(img, [ft], True, color, thick)
    # ---- backboard (at x=120, across key width) ----
    bb = _proj(H, np.array([[120, FW / 2 - 90], [120, FW / 2 + 90]]))
    cv2.line(img, tuple(bb[0]), tuple(bb[1]), (0, 255, 255), thick)  # yellow backboard
    # ---- three-point arc (r=675 around basket, straight lines 0.9m from sideline to arc tangency) ----
    arc = _proj(H, np.array([[bx + 675 * np.cos(t), FW / 2 + 675 * np.sin(t)] for t in np.linspace(-1.2, 1.2, 40)]))
    cv2.polylines(img, [arc], False, color, thick)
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
    pixmax = np.max(pix, axis=2, keepdims=2)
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
