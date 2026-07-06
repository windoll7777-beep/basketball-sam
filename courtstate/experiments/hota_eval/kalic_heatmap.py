"""kalic_heatmap —— KaliCalib 热图质量验证：argmax 找 94 点 2D 位置，叠在画面上看准不准。"""
import sys, os
sys.path.insert(0, '/home/d0ng/kalic/2022-winners-camera-calibration-challenge')
sys.path.insert(0, '/home/d0ng/kalic/2022-winners-camera-calibration-challenge/data/datasets')
import torch, cv2, numpy as np
import torchvision.transforms as T
from kalicalib.model_resnet import makeModel

IMG_W, IMG_H = 960, 540
device = 'cuda' if torch.cuda.is_available() else 'cpu'
model = makeModel()
ckpt = torch.load('/home/d0ng/kalic/2022-winners-camera-calibration-challenge/models/model_test.pth', map_location=device, weights_only=False)
model.load_state_dict(ckpt.get('state_dict', ckpt))
model.eval().to(device)

cap = cv2.VideoCapture('/tmp/cba_test3.mp4')
cap.set(cv2.CAP_PROP_POS_FRAMES, 100)
ok, frame = cap.read()
cap.release()
frame_resized = cv2.resize(frame, (IMG_W, IMG_H))

rgb = cv2.cvtColor(frame_resized, cv2.COLOR_BGR2RGB)
inp = T.Compose([T.ToTensor(), T.Normalize(mean=[0.485,0.456,0.406], std=[0.229,0.224,0.225])])(rgb).unsqueeze(0).to(device)
with torch.no_grad():
    out = model(inp)  # [1, 94, 135, 240]

# softmax 在 width 维度（dim=3），再 argmax
prob = torch.softmax(out, dim=3)  # [1, 94, 135, 240]
# 每个点的 2D 位置：(row, col)
rows = prob.max(dim=3)[0].max(dim=2)[1][0].cpu().numpy()  # [94] 每个 channel 的最大 row
cols = []
confs = []
for c in range(94):
    p = prob[0, c]  # [135, 240]
    conf, idx = p.max(dim=1)[0].max(dim=0)  # 先 row 内 argmax 再 max
    flat_idx = p.argmax()
    r, col = flat_idx // 240, flat_idx % 240
    cols.append(int(col))
    confs.append(float(conf))

# 换算回 960x540（col*4, row*4）
pts2d = np.array([[cols[i]*4, rows[i]*4] for i in range(94)], dtype=np.float32)

# 可视化：画面 + 94 点
vis = frame_resized.copy()
n_valid = 0
for i in range(94):
    x, y = int(pts2d[i,0]), int(pts2d[i,1])
    if confs[i] > 0.01:  # 只画置信度高
        cv2.circle(vis, (x, y), 3, (0, 255, 0), -1)
        cv2.putText(vis, str(i), (x+3, y-3), cv2.FONT_HERSHEY_SIMPLEX, 0.3, (0,255,255), 1)
        n_valid += 1
    else:
        cv2.circle(vis, (x, y), 2, (0, 0, 255), -1)  # 低置信红点

cv2.putText(vis, f'green(high conf): {n_valid}/94  red(low): {94-n_valid}', (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255,255,255), 2)
cv2.imwrite('/tmp/kalic_heatmap_f100.jpg', vis, [int(cv2.IMWRITE_JPEG_QUALITY), 92])

# 打印统计
print(f'total points: 94')
print(f'high confidence (>0.01): {n_valid}')
print(f'mean conf: {np.mean(confs):.4f}')
print(f'max conf: {np.max(confs):.4f}')
print(f'point positions (first 10): {pts2d[:10].tolist()}')
print(f'confs (first 10): {[round(c,3) for c in confs[:10]]}')
