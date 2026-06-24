"""Select broadcast-angle frames + generate pseudo H via FIBA template.
Reads:  /root/autodl-tmp/cba_court/masked/<key>/f####_masked.jpg
Writes: /root/autodl-tmp/cba_court/pseudo/<key>/f####_h.json
        /root/autodl-tmp/cba_court/pseudo/<key>/f####_overlay.png
        /root/autodl-tmp/cba_court/pseudo/manifest.csv
"""
import sys, json, csv
from pathlib import Path
import numpy as np, cv2

ROOT = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("/root/autodl-tmp/cba_court/masked")
OUT  = Path(str(ROOT).replace("masked","pseudo"))
OUT.mkdir(parents=True, exist_ok=True)

FIBA_KP = np.array([
    [  0,    0],   # 0 baseline-TL
    [1500,    0],   # 1 baseline-TR
    [ 250,  580],   # 2 FT-near-L
    [1250,  580],   # 3 FT-near-R
    [ 750,  580],   # 4 FT center
    [1500, 1400],   # 5 center circle
], dtype=np.float32)

# ponytail: naive 4-corner mapping, no RANSAC, no LK.
# ceiling: candidate drift across frames; add LK + RANSAC when we train on it.

def line_score(img):
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    wood = ((hsv[:,:,0] >= 10) & (hsv[:,:,0] <= 40) &
            (hsv[:,:,1] >= 40)  & (hsv[:,:,1] <= 200) &
            (hsv[:,:,2] >= 50)  & (hsv[:,:,2] <= 220))
    white = (hsv[:,:,1] < 50) & (hsv[:,:,2] > 200)
    h, w = img.shape[:2]
    return float(wood.sum()/(h*w)), float(white.sum()/(h*w))

def find_h(img):
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(cv2.GaussianBlur(g,(5,5),0), 50, 150)
    lines = cv2.HoughLinesP(edges, 1, np.pi/180, 80, minLineLength=60, maxLineGap=20)
    if lines is None or len(lines) < 4: return None, 0
    lengths = np.array([(l[0,2]-l[0,0])**2 + (l[0,3]-l[0,1])**2 for l in lines])
    idx = np.argsort(-lengths)[:8]
    pts = []
    for i in idx:
        x1,y1,x2,y2 = lines[i,0]
        pts.extend([(x1,y1),(x2,y2)])
    pts = np.array(pts, dtype=np.float32)
    if len(pts) < 4: return None, 0
    quad = np.array([
        pts[np.argmin(pts[:,0]+pts[:,1])],
        pts[np.argmax(pts[:,0]-pts[:,1])],
        pts[np.argmax(pts[:,0]+pts[:,1])],
        pts[np.argmin(pts[:,0]-pts[:,1])],
    ], dtype=np.float32)
    src = FIBA_KP[:4].astype(np.float32)
    H, _ = cv2.findHomography(src, quad, method=0)
    if H is None: return None, 0
    proj = cv2.perspectiveTransform(FIBA_KP.reshape(-1,1,2).astype(np.float32), H)
    h, w = img.shape[:2]
    inside = int(((proj[:,0,0]>=0)&(proj[:,0,0]<w)&(proj[:,0,1]>=0)&(proj[:,0,1]<h)).sum())
    return H, inside

def render_overlay(img, H):
    tpl = np.zeros((1500, 1500, 3), dtype=np.uint8)
    tpl[:] = (40,40,40)
    cv2.rectangle(tpl, (0,0), (1500,1400), (255,255,255), 6)
    cv2.line(tpl, (250,580), (1250,580), (255,255,255), 6)
    cv2.circle(tpl, (750,580), 175, (255,255,255), 4)
    cv2.rectangle(tpl, (0,580), (1500,1400), (200,200,200), 2)
    h, w = img.shape[:2]
    try:
        inv = np.linalg.inv(H)
        warped = cv2.warpPerspective(tpl, inv, (w,h))
    except np.linalg.LinAlgError:
        return img
    mask = (warped.sum(axis=2) > 0)
    out = img.copy()
    out[mask] = cv2.addWeighted(img, 0.3, warped, 0.7, 0)[mask]
    return out

def main():
    rows = []
    files = sorted(ROOT.rglob("*_masked.jpg"))
    print(f"masked files: {len(files)}")
    for p in files:
        img = cv2.imread(str(p))
        if img is None: continue
        cr, lr = line_score(img)
        kept = False
        ins = 0
        H = None
        if cr >= 0.10 and lr >= 0.001:
            H, ins = find_h(img)
            kept = H is not None and ins >= 3
        rel = p.relative_to(ROOT)
        (OUT / rel.parent).mkdir(parents=True, exist_ok=True)
        if kept:
            json.dump({"H": H.tolist(), "inliers": ins,
                       "wood": cr, "line": lr},
                      open(OUT / rel.parent / (p.stem.replace("_masked","") + "_h.json"),"w"))
            ov = render_overlay(img, H)
            cv2.imwrite(str(OUT / rel.parent / (p.stem.replace("_masked","") + "_overlay.png")), ov)
        rows.append({"key": p.parent.name, "file": p.name,
                     "wood": round(cr,3), "line": round(lr,4),
                     "inliers": ins, "H": "yes" if kept else "no",
                     "kept": kept})
    with open(OUT/"manifest.csv","w",newline="") as f:
        w = csv.DictWriter(f, fieldnames=["key","file","wood","line","inliers","H","kept"])
        w.writeheader(); w.writerows(rows)
    n_kept = sum(1 for r in rows if r["kept"])
    print(f"kept {n_kept}/{len(rows)} -> {OUT}")

if __name__ == "__main__":
    main()
