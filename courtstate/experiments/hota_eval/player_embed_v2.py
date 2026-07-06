"""player_embed_v2 —— 改进 embedding：加位置维度 + 多帧聚合 + 加权。
验证能否稳定区分同色球员（同帧不同人 vs 跨帧同人信噪比 > 5）。"""
import cv2, numpy as np, sys
sys.path.insert(0, '/Users/zhangwendong/basketball-sam')
from ultralytics import YOLO

m = YOLO('/Users/zhangwendong/basketball-sam/yolov8m-pose.pt')

# 权重：不同维度重要性
W = {
    'body': 2.0,      # 体型
    'head': 1.5,      # 头部颜色
    'legs': 2.5,      # 下肢左右（绑腿/护具差异，高区分度）
    'pose': 1.0,      # 关键点几何
    'position': 3.0,  # 位置（脚踝坐标，防串号）
}


def extract_embed(frame, box, kpts, frame_w, frame_h):
    """v2 embedding：体型 + 头部 + 下肢左右 + 关键点 + 位置（加权）。"""
    x1,y1,x2,y2 = box
    bh = y2 - y1
    bw = x2 - x1
    if bh < 80: return None
    parts = {}

    # 1. 体型（归一化）
    ls, rs = kpts[5], kpts[6]
    lh, rh = kpts[11], kpts[12]
    sw = np.hypot(ls[0]-rs[0], ls[1]-rs[1]) if not (ls[0]==0 or rs[0]==0) else 0
    hw = np.hypot(lh[0]-rh[0], lh[1]-rh[1]) if not (lh[0]==0 or rh[0]==0) else 0
    th = abs((ls[1]+rs[1])/2 - (lh[1]+rh[1])/2) if not (ls[0]==0 or rs[0]==0 or lh[0]==0 or rh[0]==0) else 0
    parts['body'] = np.array([sw/bh, hw/bh, th/bh, bw/bh], dtype=np.float32)

    # 2. 头部颜色
    nose = kpts[0]
    if not (nose[0]==0 and nose[1]==0):
        hs = max(10, int(bh * 0.12))
        hc = frame[max(0,int(nose[1]-hs*1.3)):min(frame_h,int(nose[1]-hs*0.2)),
                   max(0,int(nose[0]-hs)):min(frame_w,int(nose[0]+hs))]
        if hc.size > 0:
            hsv = cv2.cvtColor(hc, cv2.COLOR_BGR2HSV)
            parts['head'] = np.array([hsv[:,:,0].mean(), hsv[:,:,1].mean(), hsv[:,:,2].mean()], dtype=np.float32)
    if 'head' not in parts: parts['head'] = np.zeros(3, dtype=np.float32)

    # 3. 下肢左右 HSV（抓绑腿/护具，高区分度）
    leg_feats = []
    for kp_knee, kp_ankle in [(kpts[13], kpts[15]), (kpts[14], kpts[16])]:
        if not (kp_knee[0]==0 and kp_ankle[0]==0):
            cx = (kp_knee[0]+kp_ankle[0])/2
            lw = max(8, int(bw * 0.15))
            lc = frame[int(kp_knee[1]):int(kp_ankle[1]), max(0,int(cx-lw)):min(frame_w,int(cx+lw))]
            if lc.size > 0:
                hsv = cv2.cvtColor(lc, cv2.COLOR_BGR2HSV)
                leg_feats.extend([hsv[:,:,0].mean(), hsv[:,:,1].mean(), hsv[:,:,2].mean()])
            else: leg_feats.extend([0,0,0])
        else: leg_feats.extend([0,0,0])
    parts['legs'] = np.array(leg_feats, dtype=np.float32)

    # 4. 位置（脚踝归一化坐标，防串号核心）
    la, ra = kpts[15], kpts[16]
    fx, fy = (x1+x2)/2, y2  # 框底中心回退
    if not (la[0]==0 and la[1]==0): fx, fy = la[0], la[1]
    elif not (ra[0]==0 and ra[1]==0): fx, fy = ra[0], ra[1]
    parts['position'] = np.array([fx/frame_w, fy/frame_h], dtype=np.float32)

    # 5. 关键点几何（归一化，减中心）
    kp = kpts.copy().astype(np.float32)
    valid = ~((kp[:,0]==0) & (kp[:,1]==0))
    if valid.sum() >= 5:
        cx, cy = kp[valid,0].mean(), kp[valid,1].mean()
        kp[valid,0] = (kp[valid,0] - cx) / max(1, bh)
        kp[valid,1] = (kp[valid,1] - cy) / max(1, bh)
        parts['pose'] = kp[valid].flatten()[:20]
    else:
        parts['pose'] = np.zeros(20, dtype=np.float32)

    # 加权拼接
    out = []
    for key in ['body', 'head', 'legs', 'position', 'pose']:
        v = parts[key]
        out.extend((v / (np.linalg.norm(v) + 1e-6) * W[key]).tolist())
    return np.array(out, dtype=np.float32)


def cos_dist(a, b):
    return 1 - np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-6)


def main():
    cap = cv2.VideoCapture('/tmp/hota_annot/cba_test3.mp4')
    # 抽 5 帧，聚合每个位置的球员特征
    frames_data = {}
    for fi in [80, 90, 100, 110, 120]:
        cap.set(cv2.CAP_PROP_POS_FRAMES, fi)
        ok, f = cap.read()
        if not ok: continue
        res = m(f, verbose=False, conf=0.2, imgsz=1280)[0]
        H, W = f.shape[:2]
        boxes = res.boxes.xyxy.cpu().numpy().astype(int)
        kpts_all = res.keypoints.xy.cpu().numpy()
        players = []
        for b, k in zip(boxes, kpts_all):
            if b[3]-b[1] < 120: continue
            emb = extract_embed(f, b.tolist(), k, W, H)
            if emb is not None:
                players.append((b.tolist(), emb))
        frames_data[fi] = players
        print(f'f{fi}: {len(players)} players')
    cap.release()

    # 同帧内球员间距离（信噪比 baseline）
    print('\n=== 同帧不同人距离（f100）===')
    p100 = frames_data.get(100, [])
    same_frame_dists = []
    for i in range(len(p100)):
        for j in range(i+1, len(p100)):
            d = cos_dist(p100[i][1], p100[j][1])
            same_frame_dists.append(d)
    if same_frame_dists:
        print(f'  min={min(same_frame_dists):.3f} median={np.median(same_frame_dists):.3f} max={max(same_frame_dists):.3f}')

    # 跨帧匹配（f100 → f110，位置接近 + 距离最小）
    print('\n=== f100 → f110 匹配（位置约束）===')
    p110 = frames_data.get(110, [])
    if p100 and p110:
        for i, (b1, e1) in enumerate(p100):
            cands = []
            for j, (b2, e2) in enumerate(p110):
                d_emb = cos_dist(e1, e2)
                d_pos = np.hypot((b1[0]+b1[2])/2 - (b2[0]+b2[2])/2, b1[3]-b2[3]) / W
                # 位置惩罚：距离 > 0.2（画面 20%）跳过
                if d_pos > 0.2: continue
                cands.append((d_emb + d_pos * 0.5, j, d_emb, d_pos))
            cands.sort()
            if cands:
                _, bj, de, dp = cands[0]
                print(f'  f100 #{i} ({(b1[0]+b1[2])//2},{b1[3]}) → f110 #{bj} emb={de:.3f} pos={dp:.3f}')
            else:
                print(f'  f100 #{i} 无候选（位置都不近）')


main()
