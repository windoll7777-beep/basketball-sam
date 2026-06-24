"""Render demo video: player bbox colored by team + KaliCalib court overlay.
Reads tracks.jsonl, team_assignment.json. Per frame:
  - compute KaliCalib H
  - draw court lines (red)
  - draw bboxes colored by team (A=blue, B=red, X=gray)
  - save jpg
Then concatenate to mp4 at 10fps.
"""
import os, json, glob, sys
sys.path.insert(0, "/Users/d0ng/basketball-sam")
sys.path.insert(0, "/tmp/KaliCalib-main")
from collections import defaultdict
import cv2
import numpy as np
import torch
import torchvision.transforms as T
from kalicalib.model_resnet import makeModel

MODEL_PATH = "/tmp/KaliCalib-main/models/model_test.pth"
FRAMES_DIR = "/tmp/test2_frames"
TRACKS = "/tmp/test2_sw3/tracks.jsonl"
TEAM_FILE = "/tmp/test2_sw3/team_assignment.json"
OUT_DIR = "/tmp/test2_team_video"
os.makedirs(OUT_DIR, exist_ok=True)
MP4 = "/tmp/test2_team_video.mp4"

print("loading KaliCalib model...", flush=True)
dev = "mps" if torch.backends.mps.is_available() else "cpu"
model = makeModel().to(dev)
model.load_state_dict(torch.load(MODEL_PATH, map_location=dev))
model.eval()
tf = T.Compose([
    T.ToTensor(),
    T.Normalize(mean=[0.485,0.456,0.406], std=[0.229,0.224,0.225]),
])

from courtstate.consumers.kali_court import _project, draw_full_court

TEAM = json.load(open(TEAM_FILE))
def get_team(oid):
    if oid in TEAM['teamA_oids']: return 'A'
    if oid in TEAM['teamB_oids']: return 'B'
    return 'X'
COLOR = {"A": (255,0,0), "B": (0,0,255), "X": (160,160,160)}

by_frame = defaultdict(list)
for l in open(TRACKS):
    d = json.loads(l); by_frame[d['frame_idx']].append(d)

all_fi = sorted(by_frame.keys())
picks = [fi for fi in all_fi if fi % 10 == 0]
print(f"rendering {len(picks)} frames: {picks[0]}..{picks[-1]}", flush=True)

written = []
for fi in picks:
    fp = f"{FRAMES_DIR}/f{fi:05d}.jpg"
    f = cv2.imread(fp)
    if f is None: continue
    img_t = tf(cv2.resize(f, (960,540))).to(dev).unsqueeze(0)
    with torch.no_grad():
        hm = model(img_t)
    heat = hm[0].cpu().numpy()
    pix = np.swapaxes(heat, 0, 2)
    pmax = np.max(pix, axis=2, keepdims=True)
    pmap = np.swapaxes((pix==pmax).astype(np.uint8), 0, 2)
    nbp = heat.shape[0] - 3
    src, dst = [], []
    for i in range(nbp):
        M = cv2.moments(pmap[i])
        if M["m00"]==0: continue
        cy = M["m01"]/M["m00"]; cx = M["m10"]/M["m00"]
        src.append([cx*4, cy*4])
    if len(src) < 4: continue
    from courtstate.consumers.kali_court import _COURT_PTS
    src_full = _COURT_PTS[:len(src)]
    H, _ = cv2.findHomography(np.array(src_full), np.array(src), cv2.RANSAC, 35, maxIters=2000)
    if H is None: continue
    out = draw_full_court(f.copy(), H, color=(0,0,255), thick=2)
    for t in by_frame[fi]:
        team = get_team(t['obj_id'])
        cv2.rectangle(out, (t['x1'],t['y1']), (t['x2'],t['y2']), COLOR[team], 3)
        cv2.putText(out, f"{team}{t['obj_id']}", (t['x1'],max(t['y1']-4,15)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, COLOR[team], 2, cv2.LINE_AA)
    outp = f"{OUT_DIR}/f{fi:05d}.jpg"
    cv2.imwrite(outp, out, [int(cv2.IMWRITE_JPEG_QUALITY), 88])
    written.append(outp)
    print(f"  f{fi} done", flush=True)

if written:
    sample = cv2.imread(written[0])
    H, W = sample.shape[:2]
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    vw = cv2.VideoWriter(MP4, fourcc, 10.0, (W, H))
    for p in written:
        vw.write(cv2.imread(p))
    vw.release()
    print(f"DONE -> {MP4} ({len(written)} frames)")