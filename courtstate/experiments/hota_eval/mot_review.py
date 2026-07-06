"""mot_review —— 读 MOT txt + 视频，渲染带 id 框的 review mp4。"""
import sys, os
import cv2, numpy as np
from collections import defaultdict

MOT = sys.argv[1]
VIDEO = sys.argv[2] if len(sys.argv) > 2 else '/tmp/cba_test3.mp4'
OUT = sys.argv[3] if len(sys.argv) > 3 else '/tmp/mot_review.mp4'

# 读 MOT
by_frame = defaultdict(list)
for line in open(MOT):
    parts = line.strip().split(',')
    if len(parts) < 6: continue
    f = int(parts[0])
    tid = int(parts[1])
    x, y, w, h = float(parts[2]), float(parts[3]), float(parts[4]), float(parts[5])
    by_frame[f].append((tid, int(x), int(y), int(x+w), int(y+h)))

COLORS = [(0,0,255),(255,0,0),(0,255,0),(0,255,255),(255,0,255),(255,255,0),
          (128,0,255),(0,128,255),(255,128,0),(128,255,0),(255,0,128),(0,255,128),
          (100,100,255),(255,100,100),(100,255,100),(200,200,0)]

cap = cv2.VideoCapture(VIDEO)
fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
W = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
H = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
vw = cv2.VideoWriter(OUT, cv2.VideoWriter_fourcc(*'mp4v'), fps, (W, H))
fi = 0
while True:
    ok, frame = cap.read()
    if not ok: break
    fi += 1
    for tid, x1, y1, x2, y2 in by_frame.get(fi, []):
        c = COLORS[tid % len(COLORS)]
        cv2.rectangle(frame, (x1,y1), (x2,y2), c, 3)
        cv2.rectangle(frame, (x1,max(y1-26,0)), (x1+60, y1), c, -1)
        cv2.putText(frame, str(tid), (x1+4, max(y1-7,12)), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255,255,255), 2, cv2.LINE_AA)
    cv2.putText(frame, f'f{fi}', (12,30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255,255,255), 2, cv2.LINE_AA)
    vw.write(frame)
vw.release()
cap.release()
print(f'wrote {OUT} frames={fi}')
