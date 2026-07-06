import cv2, numpy as np, torch
from ultralytics import YOLO

VIDEO = "/tmp/cba_test3.mp4"
FI = 100
CONF = 0.2
IMGSZ = 1280
DEVICE = "cuda"
if not torch.cuda.is_available():
    print("warn: CUDA not available, use cpu")
    DEVICE = "cpu"
SAM2_CFG = "sam2_hiera_b+.yaml"
SAM2_WEIGHTS = "/home/d0ng/sam2/checkpoints/sam2_hiera_base_plus.pt"

m = YOLO("yolov8m-pose.pt")
cap = cv2.VideoCapture(VIDEO)
cap.set(cv2.CAP_PROP_POS_FRAMES, FI)
ok, frame = cap.read()
cap.release()
H, W = frame.shape[:2]
res = m(frame, verbose=False, conf=CONF, imgsz=IMGSZ)[0]
boxes = res.boxes.xyxy.cpu().numpy().astype(int)
boxes = [b for b in boxes if b[3]-b[1] >= 80]
print(f"f{FI}: {len(boxes)} player boxes, device={DEVICE}")

from sam2.build_sam import build_sam2
from sam2.sam2_image_predictor import SAM2ImagePredictor
sam2 = build_sam2(SAM2_CFG, SAM2_WEIGHTS, device=DEVICE)
predictor = SAM2ImagePredictor(sam2)
predictor.set_image(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))

masks = []
for b in boxes:
    m_i, _, _ = predictor.predict(box=np.array(b), multimask_output=False)
    masks.append(m_i[0])
print(f"SAM2 segmented {len(masks)} masks")

def hsv_feat(pix):
    if pix is None or pix.size == 0: return (0,0,0)
    if pix.ndim == 1: pix = pix.reshape(1, -1, 3) if pix.shape[-1] == 3 else pix
    if pix.ndim == 2 and pix.shape[-1] == 3: pix = pix.reshape(1, -1, 3)
    if pix.shape[-1] != 3: return (0,0,0)
    hsv = cv2.cvtColor(pix.astype(np.uint8), cv2.COLOR_BGR2HSV)
    return (float(hsv[:,:,0].mean()), float(hsv[:,:,1].mean()), float(hsv[:,:,2].mean()))

print("idx  box_h  mask_px   box HSV         mask HSV")
for i, (box, mask) in enumerate(zip(boxes, masks)):
    x1,y1,x2,y2 = box
    mp = int((mask > 0).sum())
    bf = hsv_feat(frame[y1:y2, x1:x2])
    mf = hsv_feat(frame[mask > 0])
    print(f"#{i:2d}  {y2-y1:3d}  {mp:5d}   ({bf[0]:3.0f},{bf[1]:3.0f},{bf[2]:3.0f})  ({mf[0]:3.0f},{mf[1]:3.0f},{mf[2]:3.0f})")

vis1 = frame.copy()
for box in boxes:
    x1,y1,x2,y2 = box
    cv2.rectangle(vis1, (x1,y1), (x2,y2), (0,255,0), 2)
combined = np.zeros((H,W), np.uint8)
for mk in masks: combined |= (mk > 0).astype(np.uint8) * 255
vis2 = frame.copy(); vis2[combined>0] = (0,255,0)
vis3 = frame.copy(); vis3[combined==0] = 0
out = np.hstack([vis1, vis2, vis3])
cv2.imwrite("/tmp/sam2_mask_smoke.jpg", out, [int(cv2.IMWRITE_JPEG_QUALITY), 90])
print(f"wrote /tmp/sam2_mask_smoke.jpg {out.shape}")
