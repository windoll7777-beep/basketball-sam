"""Audit 18 CBA matches: one frame per match for user to verify home/away.
Outputs: /tmp/cba_audit/<key>.jpg  (low-res, fast)
"""
import subprocess
from pathlib import Path

BASE = Path("/Users/d0ng/Desktop/25-26技战术分析")
OUT = Path("/tmp/cba_audit")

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

def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    for key, rel in MATCHES:
        md = BASE / rel
        seg = md / "Video/Stream0000/Segment_00000.mp4"
        if not seg.exists():
            rows.append((key, "MISSING", "")); continue
        out = OUT / f"{key}.jpg"
        subprocess.run(
            ["ffmpeg","-y","-loglevel","error","-ss","5",
             "-i",str(seg),"-frames:v","1","-vf","scale=640:-1","-q:v","5", str(out)],
            check=False,
        )
        if out.exists():
            stem = md.name.replace(".SCVideo","")
            # stem = "2025-12-04 Guangdong Southern Tigers与Shanxi Loongs"
            parts = stem.split("与")
            if len(parts) == 2:
                # drop leading date "YYYY-MM-DD " from away
                away_full = parts[0]
                away = " ".join(away_full.split(" ")[1:]) if away_full[:4].isdigit() else away_full
                home = parts[1]
            else:
                away, home = "?", "?"
            rows.append((key, f"home={home} away={away}", str(out)))
        else:
            rows.append((key, "FFMPEG_FAIL", ""))
    for r in rows:
        print(" | ".join(r))
    print(f"\nAudit images: {OUT}  ({len([r for r in rows if r[2]])} images)")
    print("Open in Finder and remove the WRONG-VENUE rows. Then run cba_extract.py.")

if __name__ == "__main__":
    main()
