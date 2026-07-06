"""player_embed_v3 —— 下肢左右差异（绑腿/护具）+ 多帧聚合（5 帧中位数）+ 队内匹配。
验证信噪比提升。"""
import cv2, numpy as np, sys
sys.path.insert(0, '/Users/zhangwendong/basketball-sam')
from ultralytics import YOLO
from sklearn.cluster import KMeans

W = {'body': 1.5, 'head': 1.0, 'legs_diff': 4.0, 'legs_avg': 1.5, 'position': 3.0, 'pose': 1.0}


def team_feat(frame, kpts, box):
    x1,y1,x2,y2 = box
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
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV); lab = cv2.cvtColor(crop, cv2.COLOR_BGR2LAB)
    sat = hsv[:,:,1].astype(np.float32); cf = sat > 40
    hue = float(hsv[:,:,0].astype(np.float32)[cf].mean()) if cf.any() else 0.0
    return np.array([hue, float(sat.mean()), float(hsv[:,:,2].astype(np.float32).mean()),
                     float(lab[:,:,0].mean()), float(lab[:,:,1].mean()), float(lab[:,:,2].mean())], dtype=np.float32)


def leg_hsv(frame, kp_knee, kp_ankle, bw, fw, fh):
    """单腿 crop 的 HSV。"""
    if kp_knee[0]==0 and kp_knee[1]==0: return None
    if kp_ankle[0]==0 and kp_ankle[1]==0: return None
    cx = (kp_knee[0]+kp_ankle[0])/2; lw = max(8, int(bw*0.15))
    lc = frame[int(kp_knee[1]):int(kp_ankle[1]), max(0,int(cx-lw)):min(fw,int(cx+lw))]
    if lc.size == 0: return None
    hsv = cv2.cvtColor(lc, cv2.COLOR_BGR2HSV)
    return np.array([hsv[:,:,0].mean(), hsv[:,:,1].mean(), hsv[:,:,2].mean()], dtype=np.float32)


def individual_embed(frame, box, kpts, fw, fh):
    x1,y1,x2,y2 = box
    bh = y2 - y1; bw = x2 - x1
    if bh < 80: return None
    parts = {}
    # 体型
    ls, rs = kpts[5], kpts[6]; lh, rh = kpts[11], kpts[12]
    sw = np.hypot(ls[0]-rs[0], ls[1]-rs[1]) if not (ls[0]==0 or rs[0]==0) else 0
    hw = np.hypot(lh[0]-rh[0], lh[1]-rh[1]) if not (lh[0]==0 or rh[0]==0) else 0
    th = abs((ls[1]+rs[1])/2 - (lh[1]+rh[1])/2) if not (ls[0]==0 or rs[0]==0 or lh[0]==0 or rh[0]==0) else 0
    parts['body'] = np.array([sw/bh, hw/bh, th/bh, bw/bh], dtype=np.float32)
    # 头部
    nose = kpts[0]
    if not (nose[0]==0 and nose[1]==0):
        hs = max(10, int(bh*0.12))
        hc = frame[max(0,int(nose[1]-hs*1.3)):min(fh,int(nose[1]-hs*0.2)),
                   max(0,int(nose[0]-hs)):min(fw,int(nose[0]+hs))]
        if hc.size > 0:
            hsv = cv2.cvtColor(hc, cv2.COLOR_BGR2HSV)
            parts['head'] = np.array([hsv[:,:,0].mean(), hsv[:,:,1].mean(), hsv[:,:,2].mean()], dtype=np.float32)
    if 'head' not in parts: parts['head'] = np.zeros(3, dtype=np.float32)
    # 下肢左右（v3 核心：左右差 + 平均）
    L = leg_hsv(frame, kpts[13], kpts[15], bw, fw, fh)
    R = leg_hsv(frame, kpts[14], kpts[16], bw, fw, fh)
    if L is not None and R is not None:
        parts['legs_diff'] = L - R  # 左右差（绑腿/护具不对称 = 强信号）
        parts['legs_avg'] = (L + R) / 2
    elif L is not None:
        parts['legs_diff'] = L; parts['legs_avg'] = L
    elif R is not None:
        parts['legs_diff'] = R; parts['legs_avg'] = R
    else:
        parts['legs_diff'] = np.zeros(3, dtype=np.float32); parts['legs_avg'] = np.zeros(3, dtype=np.float32)
    # 位置（脚踝）
    la, ra = kpts[15], kpts[16]
    fx, fy = (x1+x2)/2, y2
    if not (la[0]==0 and la[1]==0): fx, fy = la[0], la[1]
    elif not (ra[0]==0 and ra[1]==0): fx, fy = ra[0], ra[1]
    parts['position'] = np.array([fx/fw, fy/fh], dtype=np.float32)
    # pose
    kp = kpts.copy().astype(np.float32); valid = ~((kp[:,0]==0) & (kp[:,1]==0))
    if valid.sum() >= 5:
        cx, cy = kp[valid,0].mean(), kp[valid,1].mean()
        kp[valid,0] = (kp[valid,0]-cx)/max(1,bh); kp[valid,1] = (kp[valid,1]-cy)/max(1,bh)
        parts['pose'] = kp[valid].flatten()[:20]
    else: parts['pose'] = np.zeros(20, dtype=np.float32)
    # 加权拼接
    out = []
    for key in ['body','head','legs_diff','legs_avg','position','pose']:
        v = parts[key]
        out.extend((v/(np.linalg.norm(v)+1e-6)*W[key]).tolist())
    return np.array(out, dtype=np.float32)


def cos_dist(a, b):
    return 1 - np.dot(a,b)/(np.linalg.norm(a)*np.linalg.norm(b)+1e-6)


def main():
    m = YOLO('/Users/zhangwendong/basketball-sam/yolov8m-pose.pt')
    cap = cv2.VideoCapture('/tmp/hota_annot/cba_test3.mp4')
    # 抽 5 帧聚合
    fis = [80, 90, 100, 110, 120]
    frames_data = {}
    for fi in fis:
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
        # KMeans(2) 分队
        X = np.stack(tfeats); mean = X.mean(0); std = X.std(0)+1e-6
        km = KMeans(n_clusters=2, random_state=0, n_init=5).fit((X-mean)/std)
        teams = km.labels_
        embeds = [individual_embed(f, b, k, Wd, H) for (b,k) in players]
        frames_data[fi] = {'players': players, 'teams': teams, 'embeds': embeds}
        print(f'f{fi}: {len(players)} players, A={sum(1 for t in teams if t==0)}, B={sum(1 for t in teams if t==1)}')
    cap.release()

    # 用 f80-f100 聚合（3 帧），匹配 f120（验证多帧聚合信噪比）
    d120 = frames_data.get(120)
    if not d120: return
    print('\n=== 多帧聚合（f80+f90+f100）→ f120，队内匹配 ===')
    for team in [0, 1]:
        # 聚合：收集 f80/f90/f100 中该队的 embed（按位置近邻聚类成个体）
        aggr_embeds = []  # [(representative_embed, source_info)]
        for fi in [80, 90, 100]:
            d = frames_data.get(fi)
            if not d: continue
            for i, t in enumerate(d['teams']):
                if t != team or d['embeds'][i] is None: continue
                b = d['players'][i][0]
                aggr_embeds.append((d['embeds'][i], (b[0]+b[2])/2, b[3], fi))
        if len(aggr_embeds) < 2: continue
        # f120 该队
        t120 = [i for i,t in enumerate(d120['teams']) if t==team and d120['embeds'][i] is not None]
        print(f'\n队 {team}: 聚合 {len(aggr_embeds)} embeds, f120 {len(t120)} 人')
        for j in t120:
            e2 = d120['embeds'][j]; b2 = d120['players'][j][0]
            cands = [(cos_dist(e1, e2), sx, sy, sfi) for e1, sx, sy, sfi in aggr_embeds]
            cands.sort()
            best3 = cands[:3]
            print(f'  f120#{j} ({(b2[0]+b2[2])//2},{b2[3]}) 最近 3 个：')
            for de, sx, sy, sfi in best3:
                print(f'    emb={de:.3f} src_pos=({sx:.0f},{sy:.0f}) f{sfi}')


main()
