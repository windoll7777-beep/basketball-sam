"""Per-frame court line detection + homography (wood-ROI + Hough + RANSAC).

Pipeline:
  1. HSV wood-floor mask -> largest contour (court floor area).
  2. White-paint mask inside wood ROI -> Canny -> HoughLinesP.
  3. Split lines into horiz/vert by angle, cluster by median position.
  4. For each subset assignment to template lines (NBA / FIBA / NCAA),
     RANSAC findHomography; score by inliers then -mean_err.
  5. HSV wood range auto-calibrated from first good frame (per-court).

Maps frame px -> court template px (half-court canvas, PX_PER_FT scale).
"""
from __future__ import annotations

import itertools
from typing import Optional, Tuple

import cv2
import numpy as np

PX_PER_FT = 18


def _half_court_template(width_ft: float, length_ft: float,
                         key_w_ft: float, key_l_ft: float,
                         backboard_ft: float, ft_radius_ft: float,
                         px_per_ft: int = PX_PER_FT) -> tuple[dict, dict, int, int]:
    """Build (vert_lines, horiz_lines, court_w, court_h) for a half-court.

    Lines are stored in template px coordinates. vert lines span x (sidelines,
    key edges); horiz lines span y (baseline, backboard, free-throw, mid-court).
    """
    w_px = int(round(width_ft * px_per_ft))
    h_px = int(round(length_ft * px_per_ft))
    kw = int(round(key_w_ft * px_per_ft))
    kl = int(round(key_l_ft * px_per_ft))
    vert = {
        "left_sideline":   0,
        "left_key_edge":   (w_px - kw) // 2,
        "right_key_edge":  (w_px + kw) // 2,
        "right_sideline":  w_px,
    }
    horiz = {
        "baseline":   0,
        "backboard":  int(round(backboard_ft * px_per_ft)),
        "coach_box":  kl - int(round(4 * px_per_ft)) if kl > 4 * px_per_ft else kl // 2,
        "free_throw": kl,
        "half_court": h_px,
    }
    return vert, horiz, w_px, h_px


# NBA half-court: 50ft wide × 47ft half, 16ft key, 19ft free-throw, 5.25ft backboard
_V_NBA, _H_NBA, COURT_W, COURT_H = _half_court_template(50.0, 47.0, 16.0, 19.0, 5.25, 6.0)
# FIBA: 49.21ft wide × 45.93ft half, 16.08ft key, 19.09ft free-throw, 5.78ft backboard
_V_FIBA, _H_FIBA, _, _ = _half_court_template(49.21, 45.93, 16.08, 19.09, 5.78, 6.0)
# NCAA: 50ft wide × 47ft half, 12ft key (older), 19ft free-throw
_V_NCAA, _H_NCAA, _, _ = _half_court_template(50.0, 47.0, 12.0, 19.0, 5.25, 6.0)

# Back-compat exports for tactics_board.py
COURT_W_FT = 50.0
COURT_H_FT = 47.0
TEMPLATE_VERT_LINES = _V_NBA
TEMPLATE_HORIZ_LINES = _H_NBA
COURT_TEMPLATES: tuple[tuple[str, dict, dict]] = (
    ("NBA",  _V_NBA,  _H_NBA),
    ("FIBA", _V_FIBA, _H_FIBA),
    ("NCAA", _V_NCAA, _H_NCAA),
)

# Wide default HSV range; CourtDetector narrows it via per-court calibration.
_WOOD_LO_DEFAULT = np.array([0, 10, 40], dtype=np.uint8)
_WOOD_HI_DEFAULT = np.array([40, 220, 255], dtype=np.uint8)
_K25 = cv2.getStructuringElement(cv2.MORPH_RECT, (25, 25))
_K7  = cv2.getStructuringElement(cv2.MORPH_RECT, (7, 7))
_K3  = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))


def _count_template_lines_on_mask(H: np.ndarray, t_v: dict, t_h: dict,
                                   line_mask: np.ndarray,
                                   tol: int = 8) -> int:
    """Reproject all template lines into frame, count those on white paint.

    Each template line -> sample N pts along it -> project via H⁻¹ -> check
    if any land on line_mask>0 within tol. Counts hits (0..|vert|+|horiz|).
    """
    Hinv = np.linalg.inv(H)
    h, w = line_mask.shape[:2]
    hits = 0
    # vert lines: x=const, span all y in template range (0..max(horiz))
    ys = np.linspace(0, max(t_h.values()), 40)
    for name, xv in t_v.items():
        pts = np.array([[xv, y] for y in ys], dtype=np.float32).reshape(-1, 1, 2)
        reproj = cv2.perspectiveTransform(pts, Hinv).reshape(-1, 2)
        xs_i = reproj[:, 0].astype(int); ys_i = reproj[:, 1].astype(int)
        valid = (xs_i >= tol) & (xs_i < w - tol) & (ys_i >= tol) & (ys_i < h - tol)
        if not valid.any():
            continue
        # sample line_mask in tol-neighborhood
        on = 0
        for xi, yi in zip(xs_i[valid], ys_i[valid]):
            patch = line_mask[max(0, yi - tol):yi + tol, max(0, xi - tol):xi + tol]
            if patch.any():
                on += 1
        if on >= 5:  # majority of sampled pts on paint
            hits += 1
    xs_t = np.linspace(0, max(t_v.values()), 40)
    for name, yv in t_h.items():
        pts = np.array([[x, yv] for x in xs_t], dtype=np.float32).reshape(-1, 1, 2)
        reproj = cv2.perspectiveTransform(pts, Hinv).reshape(-1, 2)
        xs_i = reproj[:, 0].astype(int); ys_i = reproj[:, 1].astype(int)
        valid = (xs_i >= tol) & (xs_i < w - tol) & (ys_i >= tol) & (ys_i < h - tol)
        if not valid.any():
            continue
        on = 0
        for xi, yi in zip(xs_i[valid], ys_i[valid]):
            patch = line_mask[max(0, yi - tol):yi + tol, max(0, xi - tol):xi + tol]
            if patch.any():
                on += 1
        if on >= 5:
            hits += 1
    return hits


class CourtDetector:
    """Wood-ROI + Hough + multi-template (NBA/FIBA/NCAA) RANSAC homography.

    Per-court auto-calibration: first successful detection samples dominant
    floor HSV histogram, narrows wood range for subsequent frames (handles
    different arenas / lighting / floor stains without manual tuning).
    """

    def __init__(
        self,
        ransac_reproj_threshold: float = 5.0,
        hough_threshold: int = 25,
        hough_min_len: int = 40,
        hough_max_gap: int = 20,
        cluster_gap: int = 25,
        calibrate_wood: bool = True,
    ) -> None:
        self._ransac_thresh = ransac_reproj_threshold
        self._hough_thr = hough_threshold
        self._hough_min = hough_min_len
        self._hough_gap = hough_max_gap
        self._gap = cluster_gap
        self._calibrate = calibrate_wood
        self._wood_lo = _WOOD_LO_DEFAULT.copy()
        self._wood_hi = _WOOD_HI_DEFAULT.copy()
        self._calibrated = False
        self._sticky_count = 0
        self._sticky_template: Optional[str] = None
        self.court_type: str = "NBA"  # winning template name
        self.homography: Optional[np.ndarray] = None
        self.last_score: Tuple[int, float] = (0, 0.0)
        # LK tracking state (optical-flow fallback for bad detection frames)
        self._prev_gray: Optional[np.ndarray] = None
        self._prev_pts: Optional[np.ndarray] = None
        self._prev_H_for_track: Optional[np.ndarray] = None

    def _calibrate_wood_from(self, hsv: np.ndarray, mask: np.ndarray) -> None:
        """Sample dominant HSV from inside court floor, tighten wood range."""
        ys, xs = np.where(mask > 0)
        if len(ys) < 500:
            return
        # Sample 2% of floor pixels (cap at 5000) for speed
        n = min(5000, len(ys))
        idx = np.random.choice(len(ys), n, replace=False)
        px = hsv[ys[idx], xs[idx]]
        # Use 5th-95th percentile to ignore outliers (paint, shadows)
        lo = np.percentile(px, 5, axis=0).astype(np.int32)
        hi = np.percentile(px, 95, axis=0).astype(np.int32)
        lo[1] = max(0, lo[1] - 20)
        hi[1] = min(255, hi[1] + 20)
        self._wood_lo = lo.astype(np.uint8)
        self._wood_hi = hi.astype(np.uint8)
        self._calibrated = True

    def _wood_roi(self, hsv: np.ndarray) -> np.ndarray:
        wood = cv2.inRange(hsv, self._wood_lo, self._wood_hi)
        wood = cv2.morphologyEx(wood, cv2.MORPH_CLOSE, _K25)
        wood = cv2.morphologyEx(wood, cv2.MORPH_OPEN, _K7)
        wood = cv2.morphologyEx(wood, cv2.MORPH_CLOSE, _K7)
        cnts, _ = cv2.findContours(wood, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cnts = [c for c in cnts if cv2.contourArea(c) > 8000]
        if not cnts:
            return np.zeros(hsv.shape[:2], dtype=np.uint8)
        big = max(cnts, key=cv2.contourArea)
        solid = np.zeros(hsv.shape[:2], dtype=np.uint8)
        cv2.drawContours(solid, [big], -1, 255, thickness=cv2.FILLED)
        return cv2.morphologyEx(solid, cv2.MORPH_CLOSE, _K25)

    def detect_lines(self, frame: np.ndarray) -> np.ndarray:
        """Return white-line mask inside court floor ROI."""
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        roi = self._wood_roi(hsv)
        white = ((hsv[:, :, 2] > 180) & (hsv[:, :, 1] < 80)).astype(np.uint8) * 255
        white = cv2.bitwise_and(white, white, mask=roi)
        return cv2.morphologyEx(white, cv2.MORPH_OPEN, _K3)

    def _line_clusters(self, mask: np.ndarray) -> Tuple[list[float], list[float]]:
        edges = cv2.Canny(mask, 50, 150)
        lines = cv2.HoughLinesP(
            edges, 1, np.pi / 180,
            threshold=self._hough_thr,
            minLineLength=self._hough_min,
            maxLineGap=self._hough_gap,
        )
        horiz, vert = [], []
        for ln in (lines if lines is not None else []):
            x1, y1, x2, y2 = ln[0]
            ang = abs(np.degrees(np.arctan2(y2 - y1, x2 - x1)) % 180)
            L = float(np.hypot(x2 - x1, y2 - y1))
            if L < 50:
                continue
            if ang < 15 or ang > 165:
                horiz.append((x1, y1, x2, y2, L))
            elif 75 < ang < 105:
                vert.append((x1, y1, x2, y2, L))

        def median_pos(lns, axis):
            xs, ys = [], []
            for ln in lns:
                xs += [ln[0], ln[2]]; ys += [ln[1], ln[3]]
            return float(np.median(ys if axis == "y" else xs))

        def cluster(lns, axis):
            s = sorted(lns, key=lambda l: (l[1] + l[3]) / 2 if axis == "y" else (l[0] + l[2]) / 2)
            cs = []
            for ln in s:
                v = (ln[1] + ln[3]) / 2 if axis == "y" else (ln[0] + ln[2]) / 2
                placed = False
                for c in cs:
                    cv_ = np.mean([(l[1] + l[3]) / 2 if axis == "y" else (l[0] + l[2]) / 2 for l in c])
                    if abs(v - cv_) < self._gap:
                        c.append(ln); placed = True; break
                if not placed:
                    cs.append([ln])
            return cs

        # ponytail: keep top-4 strongest clusters by max line length to bound search
        def top_k(cs, k=4):
            scored = sorted(cs, key=lambda c: max(l[4] for l in c), reverse=True)
            return scored[:k]

        hc = top_k(cluster(horiz, "y")) if horiz else []
        vc = top_k(cluster(vert, "x")) if vert else []
        h_ys = sorted(median_pos(c, "y") for c in hc)
        v_xs = sorted(median_pos(c, "x") for c in vc)
        return v_xs, h_ys

    def _search_homography_one(
        self, v_xs: list[float], h_ys: list[float], t_v: dict, t_h: dict,
        line_mask: Optional[np.ndarray] = None, tmpl_name: str = "NBA",
    ) -> Optional[Tuple[tuple, np.ndarray, np.ndarray, tuple, tuple, int, float]]:
        """RANSAC over template/detected assignments. Returns best by
        (inliers, overlap_ratio, -mean_err).

        ponytail: structural check via overlap ratio — warp full template
        (render_template, name-specific) back into frame, measure what fraction
        of template pixels land on white paint. Breaks 4-point coplanar H ties
        (inl=4,err=0) by which template actually aligns with court markings.
        Cost: only recompute overlap for top-3 by (inliers, -mean_err).
        """
        t_v_names = list(t_v.keys())
        t_h_names = list(t_h.keys())
        nv, nh = len(v_xs), len(h_ys)
        nv_range = range(max(2, min(nv, 4)), min(nv, 4) + 1) if nv >= 2 else [0]
        nh_range = range(max(2, min(nh, 5)), min(nh, 5) + 1) if nh >= 2 else [0]
        candidates: list[tuple] = []  # (geo_score, H, mask, vp, hp, inl, err)
        for nv_pick in nv_range:
            for v_det_idx in itertools.combinations(range(nv), nv_pick):
                v_det = [v_xs[i] for i in v_det_idx]
                for vi_combo in itertools.combinations(range(len(t_v_names)), nv_pick):
                    for vi_perm in itertools.permutations(vi_combo):
                        v_templ = [t_v[t_v_names[i]] for i in vi_perm]
                        for nh_pick in nh_range:
                            for h_det_idx in itertools.combinations(range(nh), nh_pick):
                                h_det = [h_ys[i] for i in h_det_idx]
                                for hi_combo in itertools.combinations(range(len(t_h_names)), nh_pick):
                                    for hi_perm in itertools.permutations(hi_combo):
                                        h_templ = [t_h[t_h_names[i]] for i in hi_perm]
                                        src, dst = [], []
                                        for k_tx, tx in enumerate(v_templ):
                                            for k_ty, ty in enumerate(h_templ):
                                                src.append([tx, ty])
                                                dst.append([v_det[k_tx], h_det[k_ty]])
                                        src = np.float32(src)
                                        dst = np.float32(dst)
                                        if len(src) < 4:
                                            continue
                                        H, mask = cv2.findHomography(
                                            src, dst, cv2.RANSAC,
                                            self._ransac_thresh,
                                            maxIters=500, confidence=0.95,
                                        )
                                        if H is None or mask is None:
                                            continue
                                        mask = mask.ravel().astype(bool)
                                        inliers = int(mask.sum())
                                        reproj = (H @ np.hstack([src, np.ones((len(src), 1))]).T).T
                                        reproj = reproj[:, :2] / reproj[:, 2:3]
                                        err = np.linalg.norm(reproj - dst, axis=1)
                                        mean_err = float(err[mask].mean()) if inliers > 0 else 999.0
                                        geo_score = (inliers, -mean_err)
                                        candidates.append((geo_score, H, mask, vi_perm, hi_perm, inliers, mean_err))
        if not candidates:
            return None
        candidates.sort(key=lambda c: c[0], reverse=True)
        if line_mask is None or line_mask.sum() == 0:
            top = candidates[0]
            return (top[0], top[1], top[2], top[3], top[4], top[5], top[6])
        tmpl = render_template(tmpl_name)
        h_, w_ = line_mask.shape[:2]
        best = None
        for c in candidates[:3]:
            geo_score, H, mask, vp, hp, inl, err = c
            warped = cv2.warpPerspective(tmpl, H, (w_, h_))
            wp = warped.sum(2) > 0
            total = int(wp.sum())
            overlap = int((wp & (line_mask > 0)).sum())
            ratio = overlap / total if total > 0 else 0.0
            score = (inl, ratio, -err)
            if best is None or score > best[0]:
                best = (score, H, mask, vp, hp, inl, err)
        return best

    def _search_homography(
        self, v_xs: list[float], h_ys: list[float],
        line_mask: Optional[np.ndarray] = None,
    ) -> Optional[Tuple[np.ndarray, str, int, float]]:
        """Try court templates, return (H, template_name, inliers, mean_err).

        ponytail: sticky template — once locked (3+ consecutive same-type
        detections), only test that template. Falls back to full sweep if it
        fails. Bounds search cost on stable footage (e.g. NBA game cam).
        """
        templates = COURT_TEMPLATES
        if self._sticky_template is not None:
            sticky = next((t for t in COURT_TEMPLATES if t[0] == self._sticky_template), None)
            if sticky is not None:
                templates = (sticky,)
        overall = None
        for name, t_v, t_h in templates:
            r = self._search_homography_one(v_xs, h_ys, t_v, t_h, line_mask, name)
            if r is None:
                continue
            score, H, _m, _vp, _hp, inliers, mean_err = r
            if overall is None or score > overall[0]:
                overall = (score, H, name, inliers, mean_err)
        # Sticky fallback: if sticky failed, retry full sweep once
        if overall is None and self._sticky_template is not None:
            self._sticky_template = None
            return self._search_homography(v_xs, h_ys, line_mask)
        if overall is None:
            return None
        _score, H, name, inliers, mean_err = overall
        return H, name, inliers, mean_err

    def _features_for_tracking(self, mask: np.ndarray, max_corners: int = 200):
        """goodFeaturesToTrack on the white-line mask."""
        return cv2.goodFeaturesToTrack(
            mask, maxCorners=max_corners, qualityLevel=0.05,
            minDistance=5, mask=mask, blockSize=7,
        )

    def compute_homography(self, frame: np.ndarray) -> Optional[np.ndarray]:
        """Detect per-frame, or fall back to LK tracking from last good frame."""
        if self._prev_gray is not None and self._prev_pts is not None:
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            nxt, st, _ = cv2.calcOpticalFlowPyrLK(
                self._prev_gray, gray, self._prev_pts, None
            )
            if nxt is not None and st.sum() >= 8:
                good_prev = self._prev_pts[st.ravel() == 1]
                good_next = nxt[st.ravel() == 1]
                H_track, _ = cv2.findHomography(
                    good_prev.reshape(-1, 1, 2), good_next.reshape(-1, 1, 2),
                    cv2.RANSAC, 5.0,
                )
                if H_track is not None and self._prev_H_for_track is not None:
                    self._prev_gray = gray
                    H = H_track @ self._prev_H_for_track
                    self.homography = H
                    self.last_score = (-1, 0.0)  # tracked, no score
                    return H

        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        roi = self._wood_roi(hsv)
        white = ((hsv[:, :, 2] > 180) & (hsv[:, :, 1] < 80)).astype(np.uint8) * 255
        white = cv2.bitwise_and(white, white, mask=roi)
        mask = cv2.morphologyEx(white, cv2.MORPH_OPEN, _K3)
        # ponytail: full-frame Canny fallback when wood ROI is degenerate
        # (narrow-camera clips like NINGBO broadcast where floor paint < 25% of frame)
        if mask.sum() < 4000:
            gray_eq = cv2.equalizeHist(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY))
            mask = cv2.Canny(gray_eq, 80, 160)
        v_xs, h_ys = self._line_clusters(mask)
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        if len(v_xs) < 2 or len(h_ys) < 2:
            return None
        result = self._search_homography(v_xs, h_ys, mask)
        if result is None:
            return None
        H, name, inliers, mean_err = result
        # ponytail: auto-calibrate wood HSV from first good frame (per-court)
        if self._calibrate and not self._calibrated:
            self._calibrate_wood_from(hsv, roi)
        # Sticky template tracking — lock after 3 consecutive same-type frames
        if name == self.court_type:
            self._sticky_count += 1
            if self._sticky_count >= 3 and self._sticky_template is None:
                self._sticky_template = name
        else:
            self._sticky_count = 0
            self._sticky_template = None
        self.court_type = name
        pts = self._features_for_tracking(mask)
        self._prev_gray = gray
        self._prev_pts = pts
        self._prev_H_for_track = H
        self.homography = H
        self.last_score = (inliers, mean_err)
        return H

    def pixel_to_court(self, x_px: float, y_px: float) -> Tuple[float, float]:
        """Frame pixel -> court ft (x in [0,50], y in [0,47] half-court)."""
        if self.homography is None:
            return (0.0, 0.0)
        pt = np.float32([[[x_px, y_px]]])
        mapped = cv2.perspectiveTransform(pt, self.homography)[0, 0]
        return (float(mapped[0] / PX_PER_FT), float(mapped[1] / PX_PER_FT))


def render_template(name: str = "NBA") -> np.ndarray:
    """Half-court template (for overlay visualization + overlap scoring).

    ponytail: per-name rendering — different court dimensions/keys/radii per
    league, so overlap_ratio score actually reflects template fit.
    """
    specs = {
        "NBA":  (50.0, 47.0, 16.0, 19.0, 5.25, 6.0, 23.75),
        "FIBA": (49.21, 45.93, 16.08, 19.09, 5.78, 6.0, 22.15),
        "NCAA": (50.0, 47.0, 12.0, 19.0, 5.25, 6.0, 23.75),
    }
    w_ft, l_ft, kw_ft, kl_ft, bb_ft, radius_ft, arc_ft = specs.get(name, specs["NBA"])
    w_px = int(round(w_ft * PX_PER_FT))
    h_px = int(round(l_ft * PX_PER_FT))
    kw = int(round(kw_ft * PX_PER_FT))
    kl = int(round(kl_ft * PX_PER_FT))
    tmpl = np.zeros((h_px, w_px, 3), dtype=np.uint8)
    cv2.rectangle(tmpl, (0, 0), (w_px - 1, h_px - 1), (40, 80, 40), 4)
    hoop = (w_px // 2, int(bb_ft * PX_PER_FT))
    cv2.circle(tmpl, hoop, int(0.75 * PX_PER_FT // 2), (0, 0, 255), 3)
    kx1 = (w_px - kw) // 2
    cv2.rectangle(tmpl, (kx1, 0), (kx1 + kw, kl), (255, 255, 255), 3)
    cv2.ellipse(tmpl, hoop, (int(arc_ft * PX_PER_FT), int(arc_ft * PX_PER_FT)),
                0, 0, 180, (200, 200, 200), 3)
    cv2.line(tmpl, (0, h_px - 2), (w_px - 1, h_px - 2), (0, 255, 255), 4)
    return tmpl


if __name__ == "__main__":
    # ponytail: smoke test — detect on frame0 and write overlay
    import sys
    path = sys.argv[1] if len(sys.argv) > 1 else "/tmp/frame0.jpg"
    frame = cv2.imread(path)
    assert frame is not None, f"read {path} failed"
    det = CourtDetector()
    H = det.compute_homography(frame)
    if H is None:
        print("FAILED: no homography")
        sys.exit(1)
    inliers, mean_err = det.last_score
    print(f"inliers={inliers} mean_err={mean_err:.1f}px")
    oh, ow = frame.shape[:2]
    warp = cv2.warpPerspective(render_template(), H, (ow, oh))
    ov = cv2.addWeighted(frame, 0.55, warp, 0.45, 0)
    cv2.imwrite("/tmp/court_overlay.png", ov)
    cx, cy = det.pixel_to_court(ow / 2, oh / 2)
    print(f"frame center -> court ({cx:.2f}ft, {cy:.2f}ft)")
    print("overlay -> /tmp/court_overlay.png")
