#!/bin/bash
# SAM3 one-shot deploy on cloud GPU box (AutoDL or LAN 198).
# Installs pytorch CUDA, sam3, and verifies inference on a dummy image.
set -e
cd /root/autodl-tmp  # AutoDL data dir; on 198 use /home/d0ng
mkdir -p cba_court && cd cba_court

python3 -m pip install --quiet --upgrade pip
python3 -m pip install --quiet torch torchvision --index-url https://download.pytorch.org/whl/cu121

if [ ! -d sam3 ]; then
  git clone --depth 1 https://github.com/facebookresearch/sam3.git
fi
python3 -m pip install --quiet -e sam3
python3 -m pip install --quiet opencv-python numpy pillow

python3 - <<'PY'
import torch, numpy as np, cv2
from sam3 import build_sam3_image_model
m = build_sam3_image_model().cuda().eval()
img = (np.random.rand(512,512,3)*255).astype("uint8")
with torch.no_grad():
    out = m.predict(img, text="person")
print("sam3 ok, masks:", len(out.get("masks", [])))
PY

echo "DEPLOY OK"
