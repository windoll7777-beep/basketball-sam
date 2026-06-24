"""End-to-end: person-mask inpaint -> CourtDetector H.
Reads:  /tmp/cba_top/<key>/t####.jpg   (source frames)
        /tmp/person_masks/masks/<key>/t####_mask.png  (SAM3 person masks)
Writes: /tmp/court_masked_out/<key>_t####_ov.jpg  (template overlay)
        diag.json  (v,h,wood,line,H per frame)
Compares masked vs raw to see if player removal fixes H.
"""
import sys, glob, json
from pathlib import Path
import cv2, numpy as np

sys.path.insert(0, "/Users/d0ng/basketball-sam")
from courtstate.consumers.court_detector import CourtDetector, render_template

SRC = Path("/tmp/cba_top")
MSK = Path("/tmp/person_masks/masks")
OUT = Path("/tmp/court_masked_out"); OUT.mkdir(exist_ok=True)

frames = sorted(glob.glob(str(SRC / "*" / "t*.jpg")))
print(f"frames: {len(frames)}")

rows = []
# run twice: raw (baseline) then inpainted (with mask)
for mode in ("raw", "masked"):
    print(f"\n--- {mode} ---")
    for f in frames:
        det = CourtDetector()
        img = cv2.imread(f)
        if img is None: continue
        h, w = img.shape[:2]
        rel = f.split("/cba_top/")[1]
        key = rel.replace("/", "_").replace(".jpg", "")
        mp = MSK / rel.replace(".jpg", "_mask.png")
        if mode == "masked" and mp.exists():
            m = cv2.imread(str(mp), 0)
            if m is not None:
                m = cv2.resize(m, (w, h), interpolation=cv2.INTER_NEAREST)
                # inpaint players with floor-ish color to avoid white-line confusion
                img[m > 0] = img[m > 0].mean(axis=0).astype(np.uint8) if False else (180, 140, 90)
        try:
            hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
            lm = det.detect_lines(img)
            v_xs, h_ys = det._line_clusters(lm)
            H = det.compute_homography(img)
        except Exception as e:
            print(f"  ERR {key}: {e}"); continue
        wood = float((det._wood_roi(hsv) > 0).mean())
        line = float((lm > 0).mean())
        tag = f"{mode}_{key}"
        if H is not None:
            tmpl = render_template("NBA")
            warp = cv2.warpPerspective(tmpl, H, (w, h))
            ov = cv2.addWeighted(img, 0.6, warp, 0.4, 0)
            cv2.imwrite(str(OUT / (tag + "_ov.jpg")), ov, [int(cv2.IMWRITE_JPEG_QUALITY), 82])
        rows.append({"frame": key, "mode": mode, "v": len(v_xs), "h": len(h_ys),
                     "wood": round(wood, 3), "line": round(line, 4),
                     "H": "ok" if H is not None else None})
        print(f"  {tag}: v={len(v_xs)} h={len(h_ys)} wood={wood:.3f} line={line:.4f} H={'OK' if H is not None else 'NONE'}")

(OUT / "diag.json").write_text(json.dumps(rows, indent=2))
print(f"\nout: {OUT}")
