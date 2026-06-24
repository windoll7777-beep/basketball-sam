"""Extract frames from 18 CBA home matches.
Output: /tmp/cba_frames/<match_key>/f0000.jpg ...
Local pre-step, runs before booting cloud (saves cloud IO time).
"""
import subprocess, sys
from pathlib import Path

BASE = Path("/Users/d0ng/Desktop/25-26技战术分析")
OUT = Path("/tmp/cba_frames")
N = int(sys.argv[1]) if len(sys.argv) > 1 else 20  # frames per match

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

def segs(p: Path):
    sd = p / "Video/Stream0000"
    return sorted(sd.glob("Segment_*.mp4"))

def dur(seg: Path) -> float:
    out = subprocess.run(
        ["ffprobe","-v","error","-show_entries","format=duration",
         "-of","default=noprint_wrappers=1:nokey=1", str(seg)],
        capture_output=True, text=True,
    ).stdout.strip()
    try: return float(out)
    except: return 0.0

def main():
    OUT.mkdir(parents=True, exist_ok=True)
    total = 0
    for key, rel in MATCHES:
        md = BASE / rel
        if not (md / "Video/Stream0000/Segment_00000.mp4").exists():
            print(f"SKIP {key}: missing"); continue
        od = OUT / key
        od.mkdir(parents=True, exist_ok=True)
        s = segs(md)[:3]
        per = max(1, N // len(s))
        n_done = 0
        for si, seg in enumerate(s):
            if n_done >= N: break
            d = dur(seg)
            if d <= 0: continue
            for i in range(per):
                if n_done >= N: break
                t = d * (i + 0.5) / per
                out = od / f"f{n_done:04d}.jpg"
                if out.exists() and out.stat().st_size > 1000:
                    n_done += 1; continue
                subprocess.run(
                    ["ffmpeg","-y","-loglevel","error","-ss",f"{t:.2f}",
                     "-i",str(seg),"-frames:v","1","-q:v","3", str(out)],
                    check=False,
                )
                if out.exists(): n_done += 1
        print(f"{key}: {n_done} frames -> {od}")
        total += n_done
    print(f"\nTOTAL: {total} frames in {OUT}")
    lines = []
    for d in sorted(OUT.iterdir()):
        if d.is_dir():
            for f in sorted(d.glob("*.jpg")):
                lines.append(f"{d.name}/{f.name}")
    (OUT/"MANIFEST.txt").write_text("\n".join(lines))
    print(f"manifest: {OUT}/MANIFEST.txt ({len(lines)} entries)")

if __name__ == "__main__":
    main()
