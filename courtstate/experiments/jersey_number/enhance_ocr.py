"""Phase 2 — 单帧/合成图增强(方案1锐化 + 方案2超分)。

输入一个 crop 目录(fused 合成图 或 单帧号码区),逐张:
  - 方案1:INTER_LANCZOS4 放大 + Unsharp Mask 锐化
  - 方案2:Real-ESRGAN 超分(GPU, x2/x4)
两者可叠加(先超分再锐化)。输出到新目录,再喂 OCR 看 score 变化。

Env:
    ENH_IN_DIR     input crop 目录
    ENH_OUT_DIR    output 增强后目录
    ENH_SHARP      1 启用 Unsharp Mask, default 1
    ENH_SR         1 启用 Real-ESRGAN 超分, default 0
    ENH_SR_SCALE   超分倍数 2 或 4, default 4
    ENH_SR_MODEL   realesrgan 模型名, default RealESRGAN_x4plus
    ENH_UPSCALE    非超分时的 LANCZOS 放大倍数, default 3
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import cv2
import numpy as np

IN_DIR = Path(os.environ.get("ENH_IN_DIR", "/tmp/mfe/fused"))
OUT_DIR = Path(os.environ.get("ENH_OUT_DIR", "/tmp/enh_sharp"))
SHARP = os.environ.get("ENH_SHARP", "1") in ("1", "true", "True")
SR = os.environ.get("ENH_SR", "0") in ("1", "true", "True")
SR_SCALE = int(os.environ.get("ENH_SR_SCALE", "4"))
SR_MODEL = os.environ.get("ENH_SR_MODEL", "RealESRGAN_x4plus")
UPSCALE = float(os.environ.get("ENH_UPSCALE", "3"))


def unsharp(img: np.ndarray, sigma: float = 1.0, amount: float = 1.5) -> np.ndarray:
    """Unsharp Mask: out = img + amount*(img - blur)。"""
    blur = cv2.GaussianBlur(img, (0, 0), sigma)
    sharp = cv2.addWeighted(img, 1.0 + amount, blur, -amount, 0)
    return sharp


def lanczos_upscale(img: np.ndarray, scale: float) -> np.ndarray:
    h, w = img.shape[:2]
    return cv2.resize(img, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_LANCZOS4)


def main() -> int:
    if not IN_DIR.exists():
        print(f"in dir not found: {IN_DIR}", file=sys.stderr); return 1
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    sr_model = None
    if SR:
        import torch
        # ponytail: basicsr 0.4.2 依赖 torchvision<0.20 的 functional_tensor,
        # 0.21 删了。patch 一个等价模块绕过 import,不影响推理。
        import types, torchvision.transforms.functional as _F
        _m = types.ModuleType("torchvision.transforms.functional_tensor")
        def _rgb_to_grayscale(img, num_output_channels=1):
            if num_output_channels == 1:
                return 0.299 * img[0] + 0.587 * img[1] + 0.114 * img[2]
            return img
        _m.rgb_to_grayscale = _rgb_to_grayscale
        sys.modules["torchvision.transforms.functional_tensor"] = _m
        from realesrgan import RealESRGANer
        from basicsr.archs.rrdbnet_arch import RRDBNet
        # x4plus 模型架构
        if SR_SCALE == 4 and "x4plus" in SR_MODEL:
            net = RRDBNet(num_in_ch=3, num_out_ch=3, num_feat=64,
                          num_block=23, num_grow_ch=32, scale=4)
        else:  # x2plus
            net = RRDBNet(num_in_ch=3, num_out_ch=3, num_feat=64,
                          num_block=23, num_grow_ch=32, scale=2)
        half = torch.cuda.is_available()
        # RealESRGANer 构造时传 model_path,内部 load_state_dict
        sr_model = RealESRGANer(
            scale=SR_SCALE, model_path=SR_MODEL, model=net, tile=0, tile_pad=10,
            pre_pad=0, half=half, gpu_id=0,
        )
        print(f"Real-ESRGAN loaded (scale={SR_SCALE}, half={half})", flush=True)

    imgs = sorted(IN_DIR.glob("*.jpg"))
    print(f"processing {len(imgs)} images (sharp={SHARP}, sr={SR})", flush=True)
    for p in imgs:
        img = cv2.imread(str(p), cv2.IMREAD_COLOR)
        if img is None:
            continue
        out = img
        if SR and sr_model:
            out, _ = sr_model.enhance(out, outscale=SR_SCALE)
        else:
            out = lanczos_upscale(out, UPSCALE)
        if SHARP:
            out = unsharp(out, sigma=1.0, amount=1.5)
        cv2.imwrite(str(OUT_DIR / p.name), out)
    print(f"done -> {OUT_DIR}", flush=True)
    print(f"next: predict_images.py --image-dir {OUT_DIR} --output <out>", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
