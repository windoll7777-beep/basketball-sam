"""body_smoke —— 抽几帧，测同队球员的体型（肩宽/身高比）是否有区分度。"""
import cv2, numpy as np
from ultralytics import YOLO

m = YOLO('yolov8m-pose.pt')
cap = cv2.VideoCapture('/tmp/cba_test3.mp4')
cap.set(cv2.CAP_PROP_POS_FRAMES, 100)
ok, f = cap.read()
cap.release()

res = m(f, verbose=False, conf=0.2, imgsz=1280)[0]
boxes = res.boxes.xyxy.cpu().numpy().astype(int)
kpts_all = res.keypoints.xy.cpu().numpy()

print("球员体型（肩宽/身高比）：")
print("idx  box_h  shoulder_w  ratio  position")
for i, (b, k) in enumerate(zip(boxes, kpts_all)):
    x1,y1,x2,y2 = b.tolist()
    h = y2 - y1
    if h < 100: continue
    # 肩宽 = |左肩(5) - 右肩(6)|
    ls, rs = k[5], k[6]
    if (ls[0]==0 and ls[1]==0) or (rs[0]==0 and rs[1]==0): continue
    shoulder_w = np.hypot(ls[0]-rs[0], ls[1]-rs[1])
    ratio = shoulder_w / h if h > 0 else 0
    cx = (x1+x2)//2
    print(f"#{i:2d}  {h:3d}   {shoulder_w:5.1f}     {ratio:.2f}   ({cx},{(y1+y2)//2})")
