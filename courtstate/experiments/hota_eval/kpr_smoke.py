"""kpr_smoke —— 验证 KPR 能否拉开同队球员。
抽一帧，取 court 内多个球员 crop + pose，KPR 提特征，算余弦距离矩阵。
若同队球员距离 > 0.5 → 有效；< 0.3 → 无效。"""
import os, sys, json
sys.path.insert(0, '/home/d0ng/kpr')
import cv2, numpy as np, torch
from pathlib import Path

VIDEO = "/tmp/cba_test3.mp4"
FI = 100
CONF = 0.2
IMGSZ = 1280

# 1. YOLO-pose 检测 + 关键点
from ultralytics import YOLO
m = YOLO("yolov8m-pose.pt")
cap = cv2.VideoCapture(VIDEO)
cap.set(cv2.CAP_PROP_POS_FRAMES, FI)
ok, frame = cap.read()
cap.release()
res = m(frame, verbose=False, conf=CONF, imgsz=IMGSZ)[0]
boxes = res.boxes.xyxy.cpu().numpy().astype(int)
kpts_all = res.keypoints.xy.cpu().numpy()
print(f"f{FI}: {len(boxes)} dets")

# 2. KPR 特征提取
from torchreid.scripts.builder import build_config
from torchreid.tools.feature_extractor import KPRFeatureExtractor

cfg = build_config("configs/kpr/imagenet/kpr_occ_posetrack_test.yaml")
cfg.load_weights = "/home/d0ng/kpr/pretrained_models/kpr.pth.tar"
extractor = KPRFeatureExtractor(cfg, verbose=False)

# COCO 17 点 → KPR 需要的格式（归一化关键点）
samples = []
for i, k in enumerate(kpts_all):
    x1, y1, x2, y2 = boxes[i].tolist()
    if y2 - y1 < 80: continue
    h, w = frame.shape[:2]
    # 关键点归一化到 [0,1]
    kp_norm = k.copy()
    kp_norm[:, 0] = kp_norm[:, 0] / w
    kp_norm[:, 1] = kp_norm[:, 1] / h
    crop = frame[y1:y2, x1:x2]
    samples.append({"id": i, "box": (x1, y1, x2, y2), "kp": kp_norm, "crop": crop})

print(f"{len(samples)} valid players")

# 提特征
feats = []
for s in samples:
    # KPRFeatureExtractor 接口：image tensor + keypoints
    img = cv2.cvtColor(s["crop"], cv2.COLOR_BGR2RGB)
    img_t = torch.from_numpy(img).permute(2, 0, 1).float() / 255.0
    feat = extractor([img_t], [s["kp"]])
    feats.append(feat.cpu().numpy().flatten())
feats = np.array(feats)
print("feat shape:", feats.shape)

# 余弦距离矩阵
from torchreid.metrics.distance import compute_distance_matrix_using_bp_features
dist = 1 - (feats @ feats.T) / (np.linalg.norm(feats, axis=1, keepdims=True) * np.linalg.norm(feats, axis=1))
print("\n余弦距离矩阵（0=同，2=异）：")
np.set_printoptions(precision=2, suppress=True, linewidth=200)
print(dist)

# 同队球员（取距离最小的 5 对）
print("\n最近的 5 对（可能同队/同人）：")
n = len(samples)
pairs = [(dist[i,j], i, j) for i in range(n) for j in range(i+1, n)]
pairs.sort()
for d, i, j in pairs[:5]:
    print(f"  player#{i} <-> player#{j}: dist={d:.3f}")
print("\n最远的 5 对：")
for d, i, j in pairs[-5:]:
    print(f"  player#{i} <-> player#{j}: dist={d:.3f}")
