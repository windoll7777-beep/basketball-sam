"""kalic_heatmap_overlay —— KaliCalib 94 点叠在画面上 + 对比自己 court_detector H 投影。
一图三联：原帧 | KaliCalib 94 点 | court_detector H 投影球场线。"""
import sys, os
sys.path.insert(0, os.environ.get('KALIC_DIR', '/home/d0ng/kalic/2022-winners-camera-calibration-challenge'))
sys.path.insert(0, os.environ.get('REPO_DIR', '/home/d0ng/basketball-sam'))
import torch, cv2, numpy as np
import torchvision.transforms as T
from kalicalib.model_resnet import makeModel
from courtstate.consumers.court_detector import CourtDetector, COURT_W, COURT_H

IMG_W, IMG_H = 960, 540
device = 'cuda' if torch.cuda.is_available() else 'cpu'

# KaliCalib 模型
km = makeModel()
ckpt = torch.load('/home/d0ng/kalic/2022-winners-camera-calibration-challenge/models/model_test.pth', map_location=device, weights_only=False)
km.load_state_dict(ckpt.get('state_dict', ckpt))
km.eval().to(device)

# 自己 court_detector
cd = CourtDetector()

cap = cv2.VideoCapture(os.environ.get('VIDEO', '/tmp/cba_test3.mp4'))

for fi in [100, 200]:
    cap.set(cv2.CAP_PROP_POS_FRAMES, fi)
    ok, frame = cap.read()
    if not ok: continue
    H_orig, W_orig = frame.shape[:2]
    frame_resized = cv2.resize(frame, (IMG_W, IMG_H))

    # === KaliCalib 94 点 ===
    rgb = cv2.cvtColor(frame_resized, cv2.COLOR_BGR2RGB)
    inp = T.Compose([T.ToTensor(), T.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225])])(rgb).unsqueeze(0).to(device)
    with torch.no_grad():
        out = km(inp)
    prob = torch.softmax(out, dim=3)[0]  # [94, 135, 240]
    kalic_vis = frame_resized.copy()
    for c in range(94):
        p = prob[c]
        flat = p.argmax()
        r, col = flat // 240, flat % 240
        conf = float(p.max())
        x, y = int(col)*4, int(r)*4  # 换算回 960x540
        if conf > 0.005:
            cv2.circle(kalic_vis, (x, y), 4, (0, 255, 0), -1)
            cv2.putText(kalic_vis, str(c), (x+3, y-3), cv2.FONT_HERSHEY_SIMPLEX, 0.3, (0,255,255), 1)
        else:
            cv2.circle(kalic_vis, (x, y), 2, (0, 0, 255), -1)
    cv2.putText(kalic_vis, f'KaliCalib f{fi}', (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255,255,255), 2)

    # === 自己 court_detector H ===
    cd_vis = frame.copy()
    H = cd.compute_homography(frame)
    if H is not None:
        # 投影模板球场线条（半场）
        corners = np.array([[0,0],[COURT_W,0],[COURT_W,COURT_H],[0,COURT_H]], dtype=np.float32).reshape(-1,1,2)
        proj = cv2.perspectiveTransform(corners, H).reshape(-1,2).astype(int)
        cv2.polylines(cd_vis, [proj], True, (0, 255, 0), 3)
        for i, (x, y) in enumerate(proj):
            cv2.circle(cd_vis, (int(x), int(y)), 8, (0, 0, 255), -1)
            cv2.putText(cd_vis, f'c{i}', (int(x)+10, int(y)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255,255,0), 2)
    cv2.putText(cd_vis, f'court_detector H f{fi}', (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255,255,255), 2)

    # 缩到同高
    cd_vis_s = cv2.resize(cd_vis, (IMG_W, IMG_H))
    out_img = np.hstack([frame_resized, kalic_vis, cd_vis_s])
    out_path = os.path.join(os.environ.get('OUT_DIR', '/tmp'), f'calib_compare_f{fi}.jpg')
    cv2.imwrite(out_path, out_img, [int(cv2.IMWRITE_JPEG_QUALITY), 90])
    print(f'wrote calib_compare_f{fi}.jpg')

cap.release()
