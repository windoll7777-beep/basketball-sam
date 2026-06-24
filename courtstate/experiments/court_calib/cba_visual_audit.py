"""Visual audit: score each overlay by checking if template lines land
on actual white court paint. Outputs text-only verdict per frame.
"""
import json, sys
from pathlib import Path
import numpy as np
import cv2

BASE = Path("/tmp/cba_test")

def score_overlay(overlay_path: Path, original_path: Path) -> dict:
    """White pixels in overlay (template paint) vs original (court paint)."""
    ov = cv2.imread(str(overlay_path))
    orig = cv2.imread(str(original_path))
    if ov is None or orig is None:
        return {"error": "read failed"}
    # Template paint = non-black (we drew white/red/cyan/green)
    tpl_paint = ((ov[:, :, 0] > 50) | (ov[:, :, 1] > 50) | (ov[:, :, 2] > 50))
    # Original court paint = bright low-saturation pixels (white lines)
    hsv = cv2.cvtColor(orig, cv2.COLOR_BGR2HSV)
    orig_white = ((hsv[:, :, 2] > 200) & (hsv[:, :, 1] < 60)).astype(bool)
    if tpl_paint.sum() == 0 or orig_white.sum() == 0:
        return {"n_tpl": int(tpl_paint.sum()), "n_orig_white": int(orig_white.sum())}
    inter = (tpl_paint & orig_white).sum()
    union = (tpl_paint | orig_white).sum()
    iou = float(inter) / float(union) if union else 0.0
    return {
        "iou": round(iou, 3),
        "n_tpl_paint": int(tpl_paint.sum()),
        "n_orig_white": int(orig_white.sum()),
        "verdict": "OK" if iou > 0.05 else "MISALIGNED",
    }

def main():
    rows = []
    for d in sorted(BASE.iterdir()):
        if not d.is_dir():
            continue
        for ov in sorted(d.glob("Segment_*_overlay.png")):
            orig = ov.with_name(ov.stem.replace("_overlay", "") + ".jpg")
            if not orig.exists():
                # try .png extension
                orig = Path(str(orig).replace(".jpg", ".jpg"))
            s = score_overlay(ov, orig) if orig.exists() else {"error": "no orig"}
            rows.append({
                "match": d.name,
                "frame": ov.stem.replace("_overlay", ""),
                **s,
            })
    # Print as text table
    print(f"{'match':<20} {'frame':<28} {'verdict':<12} {'iou':<6} {'tpl':<8} {'court_w':<8}")
    print("-" * 90)
    for r in rows:
        print(f"{r['match']:<20} {r['frame']:<28} {r.get('verdict', r.get('error', '')):<12} "
              f"{r.get('iou', '-'):<6} {r.get('n_tpl_paint', '-'):<8} {r.get('n_orig_white', '-'):<8}")
    ok = sum(1 for r in rows if r.get('verdict') == 'OK')
    print(f"\nOK: {ok}/{len(rows)} = {ok*100/len(rows):.1f}%")

if __name__ == "__main__":
    main()
