"""Smoke-test CourtDetector.compute_homography on real CBA frames.
Writes overlay + diagnostics so we can see if H is sane.
"""
import sys, glob, json
from pathlib import Path
import cv2, numpy as np

sys.path.insert(0, "/Users/d0ng/basketball-sam")
from courtstate.consumers.court_detector import CourtDetector, render_template

frames = []
for pat in sys.argv[1:]:
    frames += sorted(glob.glob(pat))
if not frames:
    frames = sorted(glob.glob("/tmp/cba_top/*/t0*.jpg"))
frames = frames[:12]

print(f"frames: {len(frames)}")
out = Path("/tmp/court_test_out"); out.mkdir(exist_ok=True)
rows = []
for f in frames:
    det = CourtDetector()  # fresh per frame: LK tracking state must not leak across courts
    img = cv2.imread(f)
    if img is None:
        print(f"  READ FAIL {f}"); continue
    h, w = img.shape[:2]
    try:
        hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
        lm = det.detect_lines(img)
        v_xs, h_ys = det._line_clusters(lm)
        H = det.compute_homography(img)
    except Exception as e:
        print(f"  ERR {Path(f).name}: {e}")
        continue
    wood_ratio = float((det._wood_roi(hsv) > 0).mean())
    line_ratio = float((lm > 0).mean())
    tag = Path(f).parent.name + "_" + Path(f).stem
    if H is not None:
        tmpl = render_template("NBA")
        warp = cv2.warpPerspective(tmpl, H, (w, h))
        ov = cv2.addWeighted(img, 0.6, warp, 0.4, 0)
        cv2.imwrite(str(out / (tag + "_ov.jpg")), ov,
                    [int(cv2.IMWRITE_JPEG_QUALITY), 85])
    rows.append({"frame": tag, "v": len(v_xs), "h": len(h_ys),
                 "wood": round(wood_ratio, 3), "line": round(line_ratio, 4),
                 "H": "ok" if H is not None else None})
    print(f"  {tag}: v={len(v_xs)} h={len(h_ys)} wood={wood_ratio:.3f} line={line_ratio:.4f} H={'OK' if H is not None else 'NONE'}")

(out / "diag.json").write_text(json.dumps(rows, indent=2))
print(f"out: {out}")
