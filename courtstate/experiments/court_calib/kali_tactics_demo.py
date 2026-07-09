"""KaliCourtDetector 适配器 + FIBA 全场战术板 demo。
把 Kali 模型的 far 点 H 接入 tactics_board 风格渲染，画布换 FIBA 全场。

输入：一张图 + 模拟 tracks（画面坐标）→ 输出：FIBA 全场战术板图（带场地线 + 球员点）
"""
from __future__ import annotations
import os, sys, json
import numpy as np, cv2, torch
import torchvision.transforms as transforms

KALI_ROOT = os.environ.get("KALI_ROOT", "/tmp/kali_pkg")
KALI_IMG = os.environ["KALI_IMG"]
KALI_OUT = os.environ.get("KALI_OUT", "/tmp/kali_tactics")
MODEL_PATH = os.environ.get("KALI_MODEL", "/tmp/kali_repo_models/model_test.pth")
KP_CONF_MIN = float(os.environ.get("KP_CONF_MIN", "0.5"))

# FIBA 全场画布参数（cm → px，保持 1px=3cm 比例，画布 933×500）
FL, FW = 2800, 1500  # 世界坐标 cm
PX_PER_CM = 1 / 3.0
CANVAS_W = int(FL * PX_PER_CM)   # 933
CANVAS_H = int(FW * PX_PER_CM)   # 500

sys.path.insert(0, KALI_ROOT)
from kalicalib.model_resnet import makeModel  # noqa: E402


def field_pts() -> np.ndarray:
    pts, r, u, s = [], 30, 175, 0
    for _ in range(7):
        for i in range(13):
            pts.append([i * FL / 12, FW - s, 0])
        s += u; u += r
    bxs = 120 + 15 + 45 / 2
    pts.append([bxs, FW / 2, -305]); pts.append([FL - bxs, FW / 2, -305])
    return np.array(pts, dtype=float)
COURT = field_pts()[:-2][:, :2]


def weighted_H(pairs_w):
    pw = np.array([[COURT[i][0], COURT[i][1]] for i, _, _ in pairs_w], dtype=np.float64)
    pi = np.array([[x, y] for _, x, y in pairs_w], dtype=np.float64)
    def norm(p):
        c = p.mean(0); d = np.linalg.norm(p - c, axis=1).mean() or 1; s = np.sqrt(2) / d
        return (p - c) * s, np.array([[s, 0, -s * c[0]], [0, s, -s * c[1]], [0, 0, 1]])
    pw_n, Tw = norm(pw); pi_n, Ti = norm(pi); A = []
    for k in range(len(pairs_w)):
        x, y = pw_n[k]; xp, yp = pi_n[k]
        A.append(np.array([-x, -y, -1, 0, 0, 0, xp * x, xp * y, xp]))
        A.append(np.array([0, 0, 0, -x, -y, -1, yp * x, yp * y, yp]))
    _, _, Vt = np.linalg.svd(np.array(A)); Hn = Vt[-1].reshape(3, 3)
    H = np.linalg.inv(Ti) @ Hn @ Tw; return H / H[2, 2]


class KaliCourtDetector:
    """适配 CourtDetector 接口：compute_homography(frame) 返回 H: 画面px → 世界cm。"""
    def __init__(self, model_path: str = MODEL_PATH):
        self.dev = "mps" if torch.backends.mps.is_available() else "cpu"
        self.model = makeModel().to(self.dev)
        self.model.load_state_dict(torch.load(model_path, map_location=self.dev))
        self.model.eval()
        self.tf = transforms.Compose([transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, .224, .225])])
        self.homography = None

    def _detect(self, frame):
        small = cv2.resize(frame, (960, 540))
        with torch.no_grad():
            hm = self.model(self.tf(small).to(self.dev).unsqueeze(0))
        out = hm[0].cpu().numpy()
        pix = np.swapaxes(out, 0, 2); pixmax = np.max(pix, axis=2, keepdims=True)
        pmap = np.swapaxes((pix == pixmax).astype(np.uint8), 0, 2)
        det = {}
        for i in range(91):
            peak = float(out[i].max())
            if peak < KP_CONF_MIN: continue
            M = cv2.moments(pmap[i])
            if M["m00"] == 0: continue
            det[i] = (M["m10"] / M["m00"] * 4, M["m01"] / M["m00"] * 4, peak)
        return det, small

    def compute_homography(self, frame) -> "np.ndarray | None":
        det, _ = self._detect(frame)
        if len(det) < 4:
            return None
        src = np.array([COURT[i] for i in det], dtype=np.float32)
        dst = np.array([[x, y] for x, y, _ in det.values()], dtype=np.float32)
        H, _ = cv2.findHomography(src, dst, cv2.RANSAC, 35.0, maxIters=2000)
        self.homography = H
        return H  # 原版：全部关键点 + RANSAC 35px，world(cm) → image(px)


def world_to_canvas(x_cm, y_cm):
    """世界坐标 cm → 画布 px（y 翻转，画布原点在左上）。"""
    return int(x_cm * PX_PER_CM), int((FW - y_cm) * PX_PER_CM)


def draw_fiba_full_court(canvas):
    """画 FIBA 全场（白线）。"""
    canvas[:] = (95, 110, 70)
    cy = FW / 2
    def W(x, y): return world_to_canvas(x, y)
    # 全场轮廓
    cv2.rectangle(canvas, W(0, FW), W(FL, 0), (255, 255, 255), 2)
    # 中线
    cv2.line(canvas, W(FL/2, 0), W(FL/2, FW), (255, 255, 255), 2)
    # 中圈
    cv2.circle(canvas, W(FL/2, cy), int(180 * PX_PER_CM), (255, 255, 255), 2)
    # 两侧限制区 + 罚球圈
    KEY_W, KEY_L, FT_R = 490, 580, 180
    for kx in (0, FL - KEY_L):
        p1, p2 = W(kx, cy - KEY_W/2), W(kx + KEY_L, cy + KEY_W/2)
        cv2.rectangle(canvas, p1, p2, (255, 255, 255), 2)
    for fx in (KEY_L, FL - KEY_L):
        cv2.circle(canvas, W(fx, cy), int(FT_R * PX_PER_CM), (255, 255, 255), 2)
    # 两侧篮板 + 篮筐 + 三分弧
    for bx in (157.5, FL - 157.5):
        bb_l, bb_r = W(bx, cy - 90), W(bx, cy + 90)
        cv2.line(canvas, bb_l, bb_r, (255, 255, 0), 3)
        cv2.circle(canvas, W(bx, cy), int(675 * PX_PER_CM), (255, 255, 255), 1)


def main():
    detector = KaliCourtDetector()
    frame = cv2.imread(KALI_IMG)
    H_world2img = detector.compute_homography(frame)
    if H_world2img is None:
        print("[demo] H 求解失败", flush=True); return
    H_img2world = np.linalg.inv(H_world2img)

    # 模拟 tracks（画面坐标，模拟球员）
    # 注意：画面坐标基于 960x540 的 small 图
    mock_tracks = [
        {"obj_id": 1, "cls": "player in red jersey", "cx": 480, "cy": 260, "frame_idx": 0},
        {"obj_id": 2, "cls": "player in red jersey", "cx": 700, "cy": 380, "frame_idx": 0},
        {"obj_id": 3, "cls": "player in white jersey", "cx": 200, "cy": 450, "frame_idx": 0},
        {"obj_id": 4, "cls": "player in white jersey", "cx": 800, "cy": 450, "frame_idx": 0},
        {"obj_id": 5, "cls": "referee", "cx": 480, "cy": 440, "frame_idx": 0},
        {"obj_id": 6, "cls": "player in red jersey", "cx": 300, "cy": 320, "frame_idx": 0},
    ]
    CLS_COLOR = {
        "referee": (200, 200, 200),
        "player in red jersey": (60, 60, 230),
        "player in white jersey": (230, 230, 230),
    }

    # 投到世界坐标
    canvas = np.zeros((CANVAS_H, CANVAS_W, 3), dtype=np.uint8)
    draw_fiba_full_court(canvas)
    small = cv2.resize(frame, (960, 540))
    # 双视图：左画面右战术板
    panel_h = 540
    panel = np.full((panel_h, 960 + CANVAS_W + 20, 3), 40, np.uint8)
    panel[:540, :960] = small
    panel[:CANVAS_H, 960 + 20:] = canvas

    results = []
    for d in mock_tracks:
        cx, cy = float(d["cx"]), float(d["cy"])
        # 画面 → 世界
        wp = cv2.perspectiveTransform(np.array([[[cx, cy]]], dtype=np.float32),
                                      H_img2world.astype(np.float32))[0][0]
        wx, wy = float(wp[0]), float(wp[1])
        in_court = 0 <= wx <= FL and 0 <= wy <= FW
        results.append({**d, "world": (wx, wy), "in_court": in_court})

        # 画面上标
        col = CLS_COLOR.get(d["cls"], (0, 255, 255))
        cv2.drawMarker(panel[:540, :960], (int(cx), int(cy)), col, cv2.MARKER_CROSS, 18, 2)
        cv2.putText(panel[:540, :960], str(d["obj_id"]), (int(cx) + 8, int(cy) - 8),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, col, 1)
        # 战术板上标
        if in_court:
            px, py = world_to_canvas(wx, wy)
            cv2.circle(panel[:CANVAS_H, 960 + 20:], (px, py), 8, col, -1)
            cv2.putText(panel[:CANVAS_H, 960 + 20:], str(d["obj_id"]), (px + 8, py - 8),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, col, 1)
        print(f"[demo] obj{d['obj_id']} 画面({cx:.0f},{cy:.0f}) → 世界({wx:.0f},{wy:.0f}) "
              f"{'场内' if in_court else '场外'}", flush=True)

    tag = os.path.splitext(os.path.basename(KALI_IMG))[0]
    os.makedirs(KALI_OUT, exist_ok=True)
    out = f"{KALI_OUT}/{tag}_tactics.jpg"
    # 只翻转战术板区域（右侧），左侧画面保持正向
    panel[:CANVAS_H, 960 + 20:] = cv2.flip(panel[:CANVAS_H, 960 + 20:], 0)
    cv2.imwrite(out, panel, [cv2.IMWRITE_JPEG_QUALITY, 92])
    json.dump({"tracks": [{k: v for k, v in r.items() if k != "frame_idx"} for r in results],
               "H_world2img": H_world2img.tolist()}, open(f"{KALI_OUT}/{tag}_tactics.json", "w"),
              indent=2, ensure_ascii=False)
    print(f"[demo] -> {out}", flush=True)


if __name__ == "__main__":
    main()
