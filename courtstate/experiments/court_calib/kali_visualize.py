"""Visualize KaliCalib H on all 48 frames: project FIBA half-court template back onto each frame.
Builds a contact-sheet grid showing how well the template aligns across venues.
"""
import sys, glob, os
sys.path.insert(0, "/tmp/KaliCalib-main")
import numpy as np, cv2, torch
import torchvision.transforms as transforms

MODEL_PATH = "/tmp/KaliCalib-main/models/model_test.pth"
IMG_W, IMG_H = 960, 540
FRAMES = sorted(glob.glob("/tmp/cba_top/*/t*.jpg"))
OUT = "/tmp/kali_grid48"

FL, FW = 2800, 1500
bx = 157.5


def make_template_canvas():
    img = np.zeros((FW, FL, 4), dtype=np.uint8)
    col = (255, 255, 255, 255)
    thin = 4
    half = FL // 2
    cv2.rectangle(img, (0, 0), (half, FW), col, thin)
    cv2.line(img, (half, 0), (half, FW), col, thin)
    cv2.ellipse(img, (half, FW//2), (180, 180), 0, 0, 360, col, thin)
    cv2.rectangle(img, (0, FW//2 - 290), (580, FW//2 + 290), col, thin)
    cv2.ellipse(img, (580, FW//2), (180, 180), 0, 0, 360, col, thin)
    cv2.line(img, (120, FW//2 - 90), (120, FW//2 + 90), col, thin)
    pts = np.array([[int(bx + 675 * np.cos(t)), int(FW//2 + 675 * np.sin(t))]
                   for t in np.linspace(-1.2, 1.2, 60)])
    cv2.polylines(img, [pts], False, col, thin)
    return img

TMPL_RGBA = make_template_canvas()


def overlay_template(frame, H):
    th, tw = frame.shape[:2]
    warp = cv2.warpPerspective(TMPL_RGBA, H, (tw, th))
    mask = warp[:, :, 3:4] > 0
    out = frame.copy()
    out = np.where(mask, (warp[:, :, :3] * 0.6 + frame * 0.4).astype(np.uint8), out)
    return out


def to_array(t):
    return t.detach().cpu().numpy() if isinstance(t, torch.Tensor) else np.asarray(t)


def kp_from_heat(out):
    nbp = out.shape[0] - 1 - 2
    pix = np.swapaxes(out, 0, 2)
    pmax = np.max(pix, axis=2, keepdims=True)
    pmap = np.swapaxes((pix == pmax).astype(np.uint8), 0, 2)
    pts = []
    for i in range(nbp):
        M = cv2.moments(pmap[i])
        if M["m00"] == 0:
            continue
        pts.append((M["m10"]/M["m00"]*4, M["m01"]/M["m00"]*4))
    return pts


def field_points():
    pts, u0, r, u, s = [], 175, 30, 175, 0
    for j in range(7):
        for i in range(13):
            pts.append([i * FL / 12, FW - s, 0])
        s += u; u += r
    return np.array(pts, dtype=float)[:, :2]

COURT_PTS = field_points()

print("loading model...", flush=True)
from kalicalib.model_resnet import makeModel
dev = "mps" if torch.backends.mps.is_available() else "cpu"
model = makeModel().to(dev)
model.load_state_dict(torch.load(MODEL_PATH, map_location=dev))
model.eval()
tf = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])

os.makedirs(OUT, exist_ok=True)
individual = []
for f in FRAMES:
    ori = cv2.imread(f)
    if ori is None:
        continue
    small = cv2.resize(ori, (IMG_W, IMG_H))
    img = tf(small).to(dev).unsqueeze(0)
    with torch.no_grad():
        hm = model(img)
    out = hm[0].cpu().numpy()
    kps = kp_from_heat(out)
    src = [COURT_PTS[i] for i in range(min(len(kps), len(COURT_PTS)))]
    dst = [kps[i] for i in range(len(src))]
    tag = os.path.basename(os.path.dirname(f)) + "_" + os.path.basename(f).replace(".jpg", "")
    H = None
    if len(src) >= 4:
        H, _ = cv2.findHomography(np.array(src), np.array(dst), cv2.RANSAC, 35, maxIters=2000)
    ov = overlay_template(small, H) if H is not None else small
    cv2.imwrite(f"{OUT}/{tag}.jpg", ov, [int(cv2.IMWRITE_JPEG_QUALITY), 80])
    individual.append((tag, ov, len(kps)))
    print(f"  {tag}: kp={len(kps)} H={'OK' if H is not None else 'NONE'}", flush=True)

from PIL import Image, ImageDraw
n = len(individual)
cols = 5
tw, th = 384, 216
rows = (n + cols - 1) // cols
g = Image.new("RGB", (cols*tw + (cols+1)*6, rows*(th+14) + (rows+1)*6), (16, 16, 16))
d = ImageDraw.Draw(g)
for i, (tag, ov, kp) in enumerate(individual):
    im = Image.fromarray(cv2.cvtColor(ov, cv2.COLOR_BGR2RGB))
    im.thumbnail((tw, th))
    c, r = i % cols, i // cols
    x = 6 + c*(tw+6)
    y = 6 + r*(th+14+6)
    d.text((x+3, y+1), tag.replace("_t", " t") + f" kp={kp}", fill=(255,255,0))
    g.paste(im, (x, y+14))
g.save(f"{OUT}/CONTACT_SHEET.jpg", quality=80)
print(f"\nDONE {n} frames -> {OUT}/CONTACT_SHEET.jpg", flush=True)
