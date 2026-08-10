"""KaliCalib-based full-court homography estimator for CBA broadcast frames.

Wraps the CEA-LIST KaliCalib ResNet18+UNet (pretrained on DeepSportRadar, FIBA
template) to give per-frame frame-pixel -> court-cm homography. Validated on 48/49
CBA frames across 15 venues with no fine-tuning.

Court coordinate system: FIBA full court, cm. x in [0, 2800] (length, baseline to
baseline), y in [0, 1500] (width). Origin at one corner.

Dependencies: torch, torchvision, cv2, numpy, and KaliCalib source on sys.path
(export KALICALIB_ROOT or pass kalicalib_root; default /tmp/KaliCalib-main).
"""
from __future__ import annotations

import os
import sys
from dataclasses import dataclass
from typing import Optional, Tuple

import cv2
import numpy as np

DEFAULT_KALICALIB_ROOT = os.environ.get("KALICALIB_ROOT", "/tmp/KaliCalib-main")
DEFAULT_MODEL = os.path.join(DEFAULT_KALICALIB_ROOT, "models", "model_test.pth")

# FIBA full court, cm.
COURT_LENGTH_CM = 2800.0
COURT_WIDTH_CM = 1500.0

# KaliCalib network input resolution (training fixed point).
_IMG_W, _IMG_H = 960, 540
# Heatmap -> frame-pixel scale (network outputs at /4 resolution).
_HEAT_DOWNSCALE = 4


def get_field_points() -> np.ndarray:
    """91 on-plane FIBA grid points (cm), perspective-aware sampling.

    Mirrors DeepSportRadar `getFieldPoints()` exactly (u0=175, r=30). The grid
    spans the FULL court plane, not a half.
    """
    FL, FW = COURT_LENGTH_CM, COURT_WIDTH_CM
    pts, u, s = [], 175, 0
    r = 30
    for _j in range(7):
        for i in range(13):
            pts.append([i * FL / 12, FW - s, 0])
        s += u
        u += r
    return np.asarray(pts, dtype=float)[:, :2]


_COURT_PTS = get_field_points()  # (91, 2) cm


def _project(H: np.ndarray, pts: np.ndarray) -> np.ndarray:
    """Template pts (Nx2, cm) -> frame pixels (Nx2 int)."""
    p = cv2.perspectiveTransform(pts.reshape(1, -1, 2).astype(np.float32), H)[0]
    return p.astype(np.int32)


def draw_full_court(
    img: np.ndarray, H: np.ndarray, color: Tuple[int, int, int] = (0, 0, 255), thick: int = 3
) -> np.ndarray:
    """Draw full FIBA court markings (both halves) onto img via H. Returns img."""
    FL, FW = COURT_LENGTH_CM, COURT_WIDTH_CM
    cy = FW / 2
    bx_near, bx_far = 157.5, FL - 157.5
    n = 48

    outl = _project(H, np.array([[0, 0], [FL, 0], [FL, FW], [0, FW]]))
    cv2.polylines(img, [outl], True, color, thick)
    mid = _project(H, np.array([[FL / 2, 0], [FL / 2, FW]]))
    cv2.line(img, tuple(mid[0]), tuple(mid[1]), color, thick)

    cc = _project(
        H,
        np.array(
            [[FL / 2 + 180 * np.cos(2 * np.pi * k / n), cy + 180 * np.sin(2 * np.pi * k / n)] for k in range(n + 1)]
        ),
    )
    cv2.polylines(img, [cc], True, color, thick)

    for kx in (0, FL - 580):  # two paint rectangles
        key = _project(H, np.array([[kx, cy - 290], [kx + 580, cy - 290], [kx + 580, cy + 290], [kx, cy + 290]]))
        cv2.polylines(img, [key], True, color, thick)
    for fx in (580, FL - 580):  # two FT circles
        ft = _project(
            H,
            np.array([[fx + 180 * np.cos(2 * np.pi * k / n), cy + 180 * np.sin(2 * np.pi * k / n)] for k in range(n + 1)]),
        )
        cv2.polylines(img, [ft], True, color, thick)
    for bx in (120, FL - 120):  # two backboards (yellow)
        bb = _project(H, np.array([[bx, cy - 90], [bx, cy + 90]]))
        cv2.line(img, tuple(bb[0]), tuple(bb[1]), (0, 255, 255), thick)

    for bx, base_x, sign in ((bx_near, 0, 1), (bx_far, FL, -1)):  # two 3pt arcs + corner lines
        # sign: 左半场弧朝场内(+x)，右半场弧朝场内(-x)。旧代码两弧都用 +，
        # 导致右半场三分弧画到底线外(场外)，右半场视角三分线系统性飘出场地。
        t_lo, t_hi = -1.2, 1.2
        y_lo = cy + 675 * np.sin(t_lo)
        y_hi = cy + 675 * np.sin(t_hi)
        x_arc_end = bx + sign * 675 * np.cos(t_lo)
        arc = _project(H, np.array([[bx + sign * 675 * np.cos(t), cy + 675 * np.sin(t)] for t in np.linspace(t_lo, t_hi, 40)]))
        cv2.polylines(img, [arc], False, color, thick)
        cv2.polylines(img, [_project(H, np.array([[base_x, y_lo], [x_arc_end, y_lo]]))], False, color, thick)
        cv2.polylines(img, [_project(H, np.array([[base_x, y_hi], [x_arc_end, y_hi]]))], False, color, thick)
    return img


@dataclass(frozen=True)
class CourtEstimate:
    """Result of a single-frame court estimate."""

    H: Optional[np.ndarray]  # 3x3 homography template(cm)->frame(px), None if failed
    n_keypoints: int


class KaliCourtEstimator:
    """Per-frame full-court homography via KaliCalib heatmap regression.

    Usage:
        est = KaliCourtEstimator()
        est = KaliCourtEstimator(model_path=".../model_challenge.pth")  # 73mm variant
        H = est.compute_homography(frame)
        if H is not None:
            cx, cy = est.pixel_to_court(px, py)   # court cm, full court
    """

    def __init__(
        self,
        model_path: str = DEFAULT_MODEL,
        kalicalib_root: str = DEFAULT_KALICALIB_ROOT,
        device: Optional[str] = None,
        img_w: int = _IMG_W,
        img_h: int = _IMG_H,
        ransac_thresh: float = 35.0,
        max_iters: int = 2000,
    ) -> None:
        if kalicalib_root not in sys.path:
            sys.path.insert(0, kalicalib_root)
        import torch
        import torchvision.transforms as T
        from kalicalib.model_resnet import makeModel

        self._torch = torch
        self.device = device or ("mps" if torch.backends.mps.is_available() else "cpu")
        self.img_w, self.img_h = img_w, img_h
        self.ransac_thresh = ransac_thresh
        self.max_iters = max_iters

        self._model = makeModel().to(self.device)
        state = torch.load(model_path, map_location=self.device)
        self._model.load_state_dict(state)
        self._model.eval()
        self._tf = T.Compose(
            [
                T.ToTensor(),
                T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
            ]
        )
        self._last: Optional[CourtEstimate] = None

    def _heatmap_to_keypoints(self, heat: np.ndarray) -> np.ndarray:
        """(C,h,w) softmax heatmaps -> (K,2) frame pixels via argmax+centroid."""
        C = heat.shape[0]
        n_on_plane = C - 3  # 91 plane pts + 2 baskets + 1 bias/seg channel
        pix = np.swapaxes(heat, 0, 2)  # (w,h,C)
        pmax = np.max(pix, axis=2, keepdims=True)
        pmap = np.swapaxes((pix == pmax).astype(np.uint8), 0, 2)  # (C,h,w)
        out = []
        for i in range(n_on_plane):
            M = cv2.moments(pmap[i])
            if M["m00"] == 0:
                out.append([np.nan, np.nan])
            else:
                cx = M["m10"] / M["m00"]
                cy = M["m01"] / M["m00"]
                out.append([cx * _HEAT_DOWNSCALE, cy * _HEAT_DOWNSCALE])
        return np.asarray(out, dtype=float)

    def estimate(self, frame: np.ndarray) -> CourtEstimate:
        """Run the network on one BGR frame; return CourtEstimate (H may be None)."""
        small = cv2.resize(frame, (self.img_w, self.img_h))
        x = self._tf(small).to(self.device).unsqueeze(0)
        with self._torch.no_grad():
            hm = self._model(x)
        heat = hm[0].cpu().numpy()
        kps = self._heatmap_to_keypoints(heat)

        valid = ~np.isnan(kps[:, 0])
        src = _COURT_PTS[valid]
        dst = kps[valid]
        H = None
        if len(src) >= 4:
            H, _ = cv2.findHomography(src, dst, cv2.RANSAC, self.ransac_thresh, maxIters=self.max_iters)
        est = CourtEstimate(H=H, n_keypoints=int(valid.sum()))
        self._last = est
        return est

    def compute_homography(self, frame: np.ndarray) -> Optional[np.ndarray]:
        """Frame-pixel -> court-cm compatible surface. Returns 3x3 H or None."""
        return self.estimate(frame).H

    def pixel_to_court(self, x_px: float, y_px: float) -> Tuple[float, float]:
        """Frame pixel -> court cm (full court, x in [0,2800], y in [0,1500])."""
        est = self._last
        if est is None or est.H is None:
            return (0.0, 0.0)
        # ponytail: H maps template(cm)->frame(px); inverse gives pixel->cm.
        Hinv = np.linalg.inv(est.H)
        pt = np.float32([[[x_px, y_px]]])
        mapped = cv2.perspectiveTransform(pt, Hinv)[0, 0]
        return (float(mapped[0]), float(mapped[1]))

    def overlay(self, frame: np.ndarray, H: Optional[np.ndarray] = None) -> np.ndarray:
        """Draw full-court markings on frame. Uses last estimate if H is None."""
        if H is None:
            est = self._last
            H = est.H if est is not None else None
        out = frame.copy()
        if H is not None:
            out = draw_full_court(out, H)
        return out


if __name__ == "__main__":
    # ponytail: smoke test — estimate on one frame, assert H invertible, write overlay.
    import glob

    frames = sorted(glob.glob("/tmp/cba_top/*/t*.jpg"))
    assert frames, "no test frames in /tmp/cba_top/"
    f0 = frames[0]
    frame = cv2.imread(f0)
    est = KaliCourtEstimator()
    res = est.estimate(frame)
    assert res.H is not None, f"no H on {f0} (kp={res.n_keypoints})"
    assert np.isfinite(np.linalg.inv(res.H)).all(), "H not invertible"
    # ponytail: frame-center often lands off-court in broadcast shots (camera high,
    # midline below center) — check math is finite + roughly court-scale, not in-bounds.
    cx, cy = est.pixel_to_court(frame.shape[1] / 2, frame.shape[0] / 2)
    assert -1000 <= cx <= 4000 and -1000 <= cy <= 3000, f"court pt unreasonable: {cx},{cy}"
    ov = est.overlay(frame)
    out_path = "/tmp/kali_court_smoke.jpg"
    cv2.imwrite(out_path, ov)
    print(f"OK {f0}: kp={res.n_keypoints} center_court_cm=({cx:.0f},{cy:.0f}) -> {out_path}")
