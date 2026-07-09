"""Standalone KaliCalib inference on a single image. CUDA-first.

Env:
  KALI_ROOT  KaliCalib 源码根（含 kalicalib/ 与 models/）  默认 ~/kalic/2022-winners-camera-calibration-challenge
  KALI_IMG   输入图路径（任意尺寸/格式，cv2 能读即可）       必填
  KALI_OUT   输出目录                                        默认 /tmp/kali_single
  KALI_MODEL 权重路径                                        默认 $KALI_ROOT/models/model_test.pth
"""
from __future__ import annotations
import os
import json
import sys

import numpy as np
import cv2
import torch
import torchvision.transforms as transforms

KALI_ROOT = os.environ.get(
    "KALI_ROOT", os.path.expanduser("~/kalic/2022-winners-camera-calibration-challenge")
)
KALI_IMG = os.environ.get("KALI_IMG")
KALI_OUT = os.environ.get("KALI_OUT", "/tmp/kali_single")
MODEL_PATH = os.environ.get("KALI_MODEL", os.path.join(KALI_ROOT, "models/model_test.pth"))
IMG_W, IMG_H = 960, 540

if not KALI_IMG or not os.path.isfile(KALI_IMG):
    sys.exit(f"[kali_single] KALI_IMG not found: {KALI_IMG!r}")

sys.path.insert(0, KALI_ROOT)
from kalicalib.model_resnet import makeModel  # noqa: E402

os.makedirs(KALI_OUT, exist_ok=True)


def get_field_points() -> np.ndarray:
    FL, FW = 2800, 1500
    pts: list[list[float]] = []
    u0, r, u, s = 175, 30, 175, 0
    for _ in range(7):
        for i in range(13):
            pts.append([i * FL / 12, FW - s, 0])
        s += u
        u += r
    bxs = 120 + 15 + 45 / 2
    pts.append([bxs, FW / 2, -305])
    pts.append([FL - bxs, FW / 2, -305])
    return np.array(pts, dtype=float)


FP3D = get_field_points()
FP2D = FP3D[:, :2]
COURT_PTS = FP2D[:-2]  # 91 on-plane points


def _proj(H: np.ndarray, pts: np.ndarray) -> np.ndarray:
    p = cv2.perspectiveTransform(pts.reshape(1, -1, 2).astype(np.float32), H)[0]
    return p.astype(np.int32)


def draw_court(img: np.ndarray, H: np.ndarray, color=(0, 0, 255), thick=3, FL=2800, FW=1500) -> np.ndarray:
    half = FL // 2
    bx = 157.5
    kl_y0, kl_y1 = FW // 2 - 290, FW // 2 + 290
    outl = _proj(H, np.array([[0, 0], [half, 0], [half, FW], [0, FW]]))
    cv2.polylines(img, [outl], True, color, thick)
    mid = _proj(H, np.array([[half, 0], [half, FW]]))
    cv2.line(img, tuple(mid[0]), tuple(mid[1]), color, thick)
    n = 40
    cc = _proj(H, np.array([[half + 180 * np.cos(2 * np.pi * k / n), FW / 2 + 180 * np.sin(2 * np.pi * k / n)] for k in range(n + 1)]))
    cv2.polylines(img, [cc], True, color, thick)
    key = _proj(H, np.array([[0, kl_y0], [580, kl_y0], [580, kl_y1], [0, kl_y1]]))
    cv2.polylines(img, [key], True, color, thick)
    ft = _proj(H, np.array([[580 + 180 * np.cos(2 * np.pi * k / n), FW / 2 + 180 * np.sin(2 * np.pi * k / n)] for k in range(n + 1)]))
    cv2.polylines(img, [ft], True, color, thick)
    bb = _proj(H, np.array([[120, FW / 2 - 90], [120, FW / 2 + 90]]))
    cv2.line(img, tuple(bb[0]), tuple(bb[1]), (0, 255, 255), thick)
    arc = _proj(H, np.array([[bx + 675 * np.cos(t), FW / 2 + 675 * np.sin(t)] for t in np.linspace(-1.2, 1.2, 40)]))
    cv2.polylines(img, [arc], False, color, thick)
    return img


def pick_dev() -> str:
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def main() -> None:
    dev = pick_dev()
    print(f"[kali_single] dev={dev} root={KALI_ROOT} img={KALI_IMG}", flush=True)
    print("[kali_single] loading model...", flush=True)
    model = makeModel().to(dev)
    model.load_state_dict(torch.load(MODEL_PATH, map_location=dev))
    model.eval()
    print(f"[kali_single] ready on {dev}", flush=True)

    tf = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])

    ori = cv2.imread(KALI_IMG)
    if ori is None:
        sys.exit(f"[kali_single] cv2.imread failed: {KALI_IMG}")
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
        if M["m00"] == 0:
            continue
        cy = M["m01"] / M["m00"]
        cx = M["m10"] / M["m00"]
        py, px = cy * 4, cx * 4
        src.append(COURT_PTS[i])
        dst.append([px, py])
        cv2.circle(ov, (int(px), int(py)), 4, (0, 0, 255), -1)
    H = None
    if len(src) >= 4:
        H, _ = cv2.findHomography(np.array(src), np.array(dst), cv2.RANSAC, 35, maxIters=2000)
    tag = os.path.splitext(os.path.basename(KALI_IMG))[0]
    if H is not None:
        ov = draw_court(ov, H)
    out_img = os.path.join(KALI_OUT, f"{tag}.jpg")
    cv2.imwrite(out_img, ov, [int(cv2.IMWRITE_JPEG_QUALITY), 90])
    rec = {
        "img": KALI_IMG,
        "ori_size": [ow, oh],
        "infer_size": [IMG_W, IMG_H],
        "n_kp": len(src),
        "H_ok": H is not None,
        "H": H.tolist() if H is not None else None,
    }
    json.dump(rec, open(os.path.join(KALI_OUT, f"{tag}.json"), "w"), indent=2, ensure_ascii=False)
    print(f"[kali_single] kp={len(src)} H={'OK' if H is not None else 'NONE'} -> {out_img}", flush=True)


if __name__ == "__main__":
    main()
