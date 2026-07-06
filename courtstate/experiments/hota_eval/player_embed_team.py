"""player_embed_team —— 先用 pose_split v7 分队（KMeans(3)），再队内匹配 embedding。
验证：同队 5 人内的 embedding 信噪比是否 > 全局 10 人。"""
import cv2, numpy as np, sys
sys.path.insert(0, '/Users/zhangwendong/basketball-sam')
sys.path.insert(0, 'courtstate/experiments/hota_eval')
from ultralytics import YOLO
from sklearn.cluster import KMeans

W = {'body': 2.0, 'head': 1.5, 'legs': 2.5, 'position': 3.0, 'pose': 1.0}


def team_feat(frame, kpts, box):
    """队伍判色特征：torso_poly HSV+LAB（同 pose_split v7）。"""
    x1,y1,x2,y2 = box
    bh = y2 - y1
    h, w = frame.shape[:2]
    pts = [kpts[i] for i in (5,6,11,12)]
    valid = [p for p in pts if not (p[0]==0 and p[1]==0)]
    if len(valid) < 3: return None
    xs = [p[0] for p in valid]; ys = [p[1] for p in valid]
    cx = (min(xs)+max(xs))/2; hw = (max(xs)-min(xs))/2*0.6
    tx1 = int(max(0, cx-hw-5)); tx2 = int(min(w, cx+hw+5))
    ty1 = int(max(0, min(ys)-5)); ty2 = int(min(h, max(ys)+5))
    crop = frame[ty1:ty2, tx1:tx2]
    if crop.size == 0: return None
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    lab = cv2.cvtColor(crop, cv2.COLOR_BGR2LAB)
    sat = hsv[:,:,1].astype(np.float32)
    cf = sat > 40
    hue = float(hsv[:,:,0].astype(np.float32)[cf].mean()) if cf.any() else 0.0
    return np.array([hue, float(sat.mean()), float(hsv[:,:,2].astype(np.float32).mean()),
                     float(lab[:,:,0].mean()), float(lab[:,:,1].mean()), float(lab[:,:,2].mean())], dtype=np.float32)


def individual_embed(frame, box, kpts, frame_w, frame_h):
    """个体识别 embedding（体型+头部+下肢+位置+pose）。"""
    x1,y1,x2,y2 = box
    bh = y2 - y1; bw = x2 - x1
    if bh < 80: return None
    parts = {}
    ls, rs = kpts[5], kpts[6]; lh, rh = kpts[11], kpts[12]
    sw = np.hypot(ls[0]-rs[0], ls[1]-rs[1]) if not (ls[0]==0 or rs[0]==0) else 0
    hw = np.hypot(lh[0]-rh[0], lh[1]-rh[1]) if not (lh[0]==0 or rh[0]==0) else 0
    th = abs((ls[1]+rs[1])/2 - (lh[1]+rh[1])/2) if not (ls[0]==0 or rs[0]==0 or lh[0]==0 or rh[0]==0) else 0
    parts['body'] = np.array([sw/bh, hw/bh, th/bh, bw/bh], dtype=np.float32)
    nose = kpts[0]
    if not (nose[0]==0 and nose[1]==0):
        hs = max(10, int(bh*0.12))
        hc = frame[max(0,int(nose[1]-hs*1.3)):min(frame_h,int(nose[1]-hs*0.2)),
                   max(0,int(nose[0]-hs)):min(frame_w,int(nose[0]+hs))]
        if hc.size > 0:
            hsv = cv2.cvtColor(hc, cv2.COLOR_BGR2HSV)
            parts['head'] = np.array([hsv[:,:,0].mean(), hsv[:,:,1].mean(), hsv[:,:,2].mean()], dtype=np.float32)
    if 'head' not in parts: parts['head'] = np.zeros(3, dtype=np.float32)
    leg_feats = []
    for kn, an in [(kpts[13], kpts[15]), (kpts[14], kpts[16])]:
        if not (kn[0]==0 and an[0]==0):
            cx = (kn[0]+an[0])/2; lw = max(8, int(bw*0.15))
            lc = frame[int(kn[1]):int(an[1]), max(0,int(cx-lw)):min(frame_w,int(cx+lw))]
            if lc.size > 0:
                hsv = cv2.cvtColor(lc, cv2.COLOR_BGR2HSV)
                leg_feats.extend([hsv[:,:,0].mean(), hsv[:,:,1].mean(), hsv[:,:,2].mean()])
            else: leg_feats.extend([0,0,0])
        else: leg_feats.extend([0,0,0])
    parts['legs'] = np.array(leg_feats, dtype=np.float32)
    la, ra = kpts[15], kpts[16]
    fx, fy = (x1+x2)/2, y2
    if not (la[0]==0 and la[1]==0): fx, fy = la[0], la[1]
    elif not (ra[0]==0 and ra[1]==0): fx, fy = ra[0], ra[1]
    parts['position'] = np.array([fx/frame_w, fy/frame_h], dtype=np.float32)
    kp = kpts.copy().astype(np.float32)
    valid = ~((kp[:,0]==0) & (kp[:,1]==0))
    if valid.sum() >= 5:
        cx, cy = kp[valid,0].mean(), kp[valid,1].mean()
        kp[valid,0] = (kp[valid,0]-cx)/max(1,bh); kp[valid,1] = (kp[valid,1]-cy)/max(1,bh)
        parts['pose'] = kp[valid].flatten()[:20]
    else: parts['pose'] = np.zeros(20, dtype=np.float32)
    out = []
    for key in ['body','head','legs','position','pose']:
        v = parts[key]
        out.extend((v/(np.linalg.norm(v)+1e-6)*W[key]).tolist())
    return np.array(out, dtype=np.float32)


def cos_dist(a, b):
    return 1 - np.dot(a,b)/(np.linalg.norm(a)*np.linalg.norm(b)+1e-6)


def main():
    m = YOLO('/Users/zhangwendong/basketball-sam/yolov8m-pose.pt')
    cap = cv2.VideoCapture('/tmp/hota_annot/cba_test3.mp4')
    # 抽 2 帧，每帧分队 + 队内 embedding
    all_data = {}
    for fi in [100, 120]:
        cap.set(cv2.CAP_PROP_POS_FRAMES, fi)
        ok, f = cap.read()
        if not ok: continue
        H, Wd = f.shape[:2]
        res = m(f, verbose=False, conf=0.2, imgsz=1280)[0]
        boxes = res.boxes.xyxy.cpu().numpy().astype(int)
        kpts_all = res.keypoints.xy.cpu().numpy()
        players = []
        tfeats = []
        for b, k in zip(boxes, kpts_all):
            if b[3]-b[1] < 120: continue
            tf = team_feat(f, k, b.tolist())
            if tf is None: continue
            players.append((b.tolist(), k))
            tfeats.append(tf)
        # KMeans(2) 分两队（v7 简化版）
        X = np.stack(tfeats)
        mean = X.mean(0); std = X.std(0)+1e-6
        Xs = (X-mean)/std
        km = KMeans(n_clusters=2, random_state=0, n_init=5).fit(Xs)
        teams = km.labels_
        # 每个球员的 individual embedding
        embeds = []
        for (b, k) in players:
            embeds.append(individual_embed(f, b, k, Wd, H))
        all_data[fi] = {'players': players, 'teams': teams, 'embeds': embeds}
        print(f'f{fi}: {len(players)} players, team A={sum(1 for t in teams if t==0)}, team B={sum(1 for t in teams if t==1)}')
    cap.release()

    # 跨帧匹配：队内 vs 跨队
    d100 = all_data.get(100); d120 = all_data.get(120)
    if d100 and d120:
        print('\n=== 跨帧匹配（f100 → f120，按队分组）===')
        for team in [0, 1]:
            i1 = [i for i,t in enumerate(d100['teams']) if t==team]
            i2 = [i for i,t in enumerate(d120['teams']) if t==team]
            print(f'\n队 {team}: f100 {len(i1)} 人 → f120 {len(i2)} 人')
            for i in i1:
                cands = [(cos_dist(d100['embeds'][i], d120['embeds'][j]), j) for j in i2]
                cands.sort()
                if cands:
                    de, bj = cands[0]
                    b1 = d100['players'][i][0]
                    b2 = d120['players'][bj][0]
                    pos_d = np.hypot((b1[0]+b1[2])/2-(b2[0]+b2[2])/2, b1[3]-b2[3])/Wd
                    print(f'  f100#{i} ({(b1[0]+b1[2])//2},{b1[3]}) → f120#{bj} emb={de:.3f} pos={pos_d:.3f}')

        # 对比：全局匹配（不分队）
        print('\n=== 全局匹配（不分队，对比）===')
        for i in range(min(5, len(d100['embeds']))):
            cands = [(cos_dist(d100['embeds'][i], d120['embeds'][j]), j) for j in range(len(d120['embeds']))]
            cands.sort()
            de, bj = cands[0]
            print(f'  f100#{i} → f120#{bj} emb={de:.3f}')


main()
