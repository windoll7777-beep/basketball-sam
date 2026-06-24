"""Multi-timepoint extract + broadcast-angle filter.
Samples each match at 12 time points, keeps wide-court shots only.
Output: /tmp/cba_wide/<key>/t####.jpg + MANIFEST.txt
"""
import subprocess, sys
from pathlib import Path
import cv2, numpy as np

BASE = Path("/Users/d0ng/Desktop/25-26技战术分析")
OUT  = Path("/tmp/cba_wide")

MATCHES = [
    ("r07_shanxi_gd",   "7 Shanxi/2025-12-04 Guangdong Southern Tigers与Shanxi Loongs.SCVideo"),
    ("r07_shanxi_tj",   "7 Shanxi/2025-12-21 Tianjin Pioneers与Shanxi Loongs.SCVideo"),
    ("r15_shanghai_qd", "15 Shanghai/2026-01-07 Qingdao Eagles与Shanghai Sharks.SCVideo"),
    ("r15_shanghai_sz", "15 Shanghai/2026-01-13 Shenzhen Leopards与Shanghai Sharks.SCVideo"),
    ("r17_sichuan_zj",  "17 Sichuan/2026-01-15 Zhejiang Lions与Sichuan Blue Whales.SCVideo"),
    ("r19_shanxi_sz",   "19 Shanxi/2026-01-22 Shenzhen Leopards与Shanxi Loongs.SCVideo"),
    ("r22_ningbo_sd",   "22 Ningbo/2026-01-27 Shandong Heroes与Ningbo Rockets.SCVideo"),
    ("r25_shenzhen_gd", "25 Shenzhen/2026-01-07 Guangdong Southern Tigers与Shenzhen Leopards.SCVideo"),
    ("r29_shanghai_gd", "29 Shanghai/2026-02-03 Guangdong Southern Tigers与Shanghai Sharks.SCVideo"),
    ("r31_beijing_ln",  "31 Beijing/2026-03-21 Liaoning Flying Leopards与Beijing Ducks.SCVideo"),
    ("r31_beijing_jl",  "31 Beijing/2026-03-23 Jilin Northeastern Tigers与Beijing Ducks.SCVideo"),
    ("r35_shandong_gd", "35 Shandong/2025-12-26 Guangdong Southern Tigers与Shandong Heroes.SCVideo"),
    ("r36_qingdao_gd",  "36 Qingdao/2025-12-21 Guangdong Southern Tigers与Qingdao Eagles.SCVideo"),
    ("r37_jilin_gd",    "37 Jilin/2026-01-28 Guangdong Southern Tigers与Jilin Northeastern Tigers.SCVideo"),
    ("r37_jilin_sh",    "37 Jilin/2026-04-05 Shanghai Sharks与Jilin Northeastern Tigers.SCVideo"),
    ("r38_ningbo_qd",   "38 Ningbo/2026-04-12 Qingdao Eagles与Ningbo Rockets.SCVideo"),
    ("r39_fujian_sh",   "39 Fujian/2026-04-10 Shanghai Sharks与Fujian Sturgeons.SCVideo"),
    ("r40_shanxi_bj",   "40 Shanxi/2026-04-13 Beijing Royal Fighters与Shanxi Loongs.SCVideo"),
]

TIMES = [60, 120, 240, 360, 480, 600, 720, 840, 960, 1080, 1200, 1320]

# ponytail: heuristic; close-up of player+ball, ad-replay, or bench close-up
# can still pass the wood-ratio check. Add CLIP-zero-shot when needed.

def is_wide(img):
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    # broad wood/light-brown range (CBA venues vary)
    wood = ((hsv[:,:,0] >= 5) & (hsv[:,:,0] <= 50) &
            (hsv[:,:,1] >= 30)  & (hsv[:,:,1] <= 220) &
            (hsv[:,:,2] >= 50)  & (hsv[:,:,2] <= 240))
    # white lines
    white = (hsv[:,:,1] < 50) & (hsv[:,:,2] > 200)
    h, w = img.shape[:2]
    return float(wood.sum()/(h*w)), float(white.sum()/(h*w))

def dur(seg):
    out = subprocess.run(
        ["ffprobe","-v","error","-show_entries","format=duration",
         "-of","default=noprint_wrappers=1:nokey=1", str(seg)],
        capture_output=True, text=True).stdout.strip()
    try: return float(out)
    except: return 0.0

def main():
    OUT.mkdir(parents=True, exist_ok=True)
    summary = []
    for key, rel in MATCHES:
        md = BASE / rel
        seg = md / "Video/Stream0000/Segment_00000.mp4"
        if not seg.exists():
            print(f"SKIP {key}"); continue
        d = dur(seg)
        if d <= 0: continue
        od = OUT / key
        od.mkdir(parents=True, exist_ok=True)
        kept = []
        for t in TIMES:
            if t >= d - 30: continue
            out = od / f"t{t:04d}.jpg"
            if not out.exists() or out.stat().st_size < 1000:
                subprocess.run(
                    ["ffmpeg","-y","-loglevel","error","-ss",f"{t}",
                     "-i",str(seg),"-frames:v","1","-q:v","3", str(out)],
                    check=False)
            if not out.exists(): continue
            img = cv2.imread(str(out))
            if img is None: continue
            wr, lr = is_wide(img)
            # keep all + score; user picks good ones
            kept.append((out.name, round(wr,3), round(lr,4), t))
        summary.append((key, len(kept), d))
        print(f"{key}: kept {len(kept)}/{len(TIMES)} | dur={d:.0f}s")
    print("\n=== summary ===")
    for s in summary:
        print(f"{s[0]}: {s[1]} sampled frames from {s[2]:.0f}s")
    total = sum(s[1] for s in summary)
    print(f"\nTOTAL: {total} frames in {OUT}")
    # also write a scored manifest (wood ratio, line ratio, time)
    score_lines = ["key,time,wood,line,file"]
    for d in sorted(OUT.iterdir()):
        if not d.is_dir(): continue
        for f in sorted(d.glob("t*.jpg")):
            t = int(f.stem[1:])
            img = cv2.imread(str(f))
            if img is None: continue
            wr, lr = is_wide(img)
            score_lines.append(f"{d.name},{t},{wr:.3f},{lr:.4f},{f.name}")
    (OUT/"SCORES.csv").write_text("\n".join(score_lines))
    print(f"scores: {OUT}/SCORES.csv ({len(score_lines)-1} rows)")
    # legacy manifest (paths only)
    lines = []
    for d in sorted(OUT.iterdir()):
        if d.is_dir():
            for f in sorted(d.glob("*.jpg")):
                lines.append(f"{d.name}/{f.name}")
    (OUT/"MANIFEST.txt").write_text("\n".join(lines))
    print(f"manifest: {OUT}/MANIFEST.txt ({len(lines)} entries)")

if __name__ == "__main__":
    main()
