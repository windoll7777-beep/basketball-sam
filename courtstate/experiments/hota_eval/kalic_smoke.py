"""kalic_smoke —— KaliCalib 最小验证：加载 model_test.pth，单帧预测，看能否出 H。"""
import sys, os
sys.path.insert(0, '/home/d0ng/kalic/2022-winners-camera-calibration-challenge')
import torch, cv2, numpy as np
import torchvision.transforms as T
from kalicalib.model_resnet import makeModel

# 输入尺寸（KaliCalib 固定 960x540）
IMG_W, IMG_H = 960, 540
FIELD_LENGTH, FIELD_WIDTH = 2800, 1500

# 加载模型
device = 'cuda' if torch.cuda.is_available() else 'cpu'
model = makeModel()
ckpt = torch.load('/home/d0ng/kalic/2022-winners-camera-calibration-challenge/models/model_test.pth', map_location=device, weights_only=False)
if 'state_dict' in ckpt:
    model.load_state_dict(ckpt['state_dict'])
else:
    model.load_state_dict(ckpt)
model.eval().to(device)
print(f'model loaded on {device}')

# 读 f100 缩放到 960x540
cap = cv2.VideoCapture('/tmp/cba_test3.mp4')
cap.set(cv2.CAP_PROP_POS_FRAMES, 100)
ok, frame = cap.read()
cap.release()
orig_h, orig_w = frame.shape[:2]
frame_resized = cv2.resize(frame, (IMG_W, IMG_H))

# 推理
rgb = cv2.cvtColor(frame_resized, cv2.COLOR_BGR2RGB)
transforms = T.Compose([
    T.ToTensor(),
    T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])
inp = transforms(rgb).unsqueeze(0).to(device)
with torch.no_grad():
    out = model(inp)
print('output type:', type(out))
if isinstance(out, dict):
    for k, v in out.items():
        print(f'  {k}: {v.shape if hasattr(v, "shape") else type(v)}')
elif isinstance(out, (list, tuple)):
    for i, v in enumerate(out):
        print(f'  [{i}]: {v.shape if hasattr(v, "shape") else type(v)}')
else:
    print('  shape:', out.shape if hasattr(out, 'shape') else out)
