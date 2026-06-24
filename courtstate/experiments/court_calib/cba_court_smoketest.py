"""Smoke-test the geometry-only CourtDetector on CBA broadcast segments.

For each match: concatenate all Segment_*.mp4, sample N frames spread across
the timeline, run CourtDetector, write overlay + JSON scores.
"""
import json, sys, subprocess, os
from pathlib import Path

# 18 home matches (round+name, path to first segment)
BASE = Path("/Users/d0ng/Desktop/25-26技战术分析")
MATCHES = [
    ("7 Shanxi",  "7 Shanxi/2025-12-04 Guangdong Southern Tigers与Shanxi Loongs.SCVideo"),
    ("7b Shanxi", "7 Shanxi/2025-12-21 Tianjin Pioneers与Shanxi Loongs.SCVideo"),
    ("15 Shanghai","15 Shanghai/2026-01-07 Qingdao Eagles与Shanghai Sharks.SCVideo"),
    ("15b Shanghai","15 Shanghai/2026-01-13 Shenzhen Leopards与Shanghai Sharks.SCVideo"),
    ("17 Sichuan","17 Sichuan/2026-01-15 Zhejiang Lions与Sichuan Blue Whales.SCVideo"),
    ("19 Shanxi","19 Shanxi/2026-01-22 Shenzhen Leopards与Shanxi Loongs.SCVideo"),
    ("22 Ningbo","22 Ningbo/2026-01-27 Shandong Heroes与Ningbo Rockets.SCVideo"),
    ("25 Shenzhen","25 Shenzhen/2026-01-07 Guangdong Southern Tigers与Shenzhen Leopards.SCVideo"),
    ("29 Shanghai","29 Shanghai/2026-02-03 Guangdong Southern Tigers与Shanghai Sharks.SCVideo"),
    ("31 Beijing","31 Beijing/2026-03-21 Liaoning Flying Leopards与Beijing Ducks.SCVideo"),
    ("31b Beijing","31 Beijing/2026-03-23 Jilin Northeastern Tigers与Beijing Ducks.SCVideo"),
    ("35 Shandong","35 Shandong/2025-12-26 Guangdong Southern Tigers与Shandong Heroes.SCVideo"),
    ("36 Qingdao","36 Qingdao/2025-12-21 Guangdong Southern Tigers与Qingdao Eagles.SCVideo"),
    ("37 Jilin","37 Jilin/2026-01-28 Guangdong Southern Tigers与Jilin Northeastern Tigers.SCVideo"),
    ("37b Jilin","37 Jilin/2026-04-05 Shanghai Sharks与Jilin Northeastern Tigers.SCVideo"),
    ("38 Ningbo","38 Ningbo/2026-04-12 Qingdao Eagles与Ningbo Rockets.SCVideo"),
    ("39 Fujian","39 Fujian/2026-04-10 Shanghai Sharks与Fujian Sturgeons.SCVideo"),
    ("40 Shanxi","40 Shanxi/2026-04-13 Beijing Royal Fighters与Shanxi Loongs.SCVideo"),
]
N_FRAMES = int(sys.argv[1]) if len(sys.argv) > 1 else 5  # frames per match

def segments_of(match_path: Path) -> list[Path]:
    sd = match_path / "Video/Stream0000"
    return sorted(sd.glob("Segment_*.mp4"))

def sample_frames(seg: Path, n: int, out_dir: Path) -> list[Path]:
    """Use ffmpeg to extract N frames evenly spread across segment."""
    out_dir.mkdir(parents=True, exist_ok=True)
    # probe duration
    p = subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries", "format=duration",
         "-of", "default=noprint_wrappers=1:nokey=1", str(seg)],
        capture_output=True, text=True,
    )
    try:
        dur = float(p.stdout.strip())
    except ValueError:
        return []
    paths = []
    for i in range(n):
        t = dur * (i + 0.5) / n
        out = out_dir / f"{seg.stem}_f{i:02d}.jpg"
        subprocess.run(
            ["ffmpeg", "-y", "-loglevel", "error", "-ss", f"{t:.2f}",
             "-i", str(seg), "-frames:v", "1", "-q:v", "2", str(out)],
            check=False,
        )
        if out.exists() and out.stat().st_size > 1000:
            paths.append(out)
    return paths

def main():
    import cv2
    import numpy as np
    sys.path.insert(0, "/Users/d0ng/basketball-sam/courtstate/consumers")
    from court_detector import CourtDetector, render_template

    summary = []
    for name, rel in MATCHES:
        mdir = BASE / rel
        if not (mdir / "Video/Stream0000/Segment_00000.mp4").exists():
            print(f"SKIP {name}: missing")
            continue
        segs = segments_of(mdir)
        # use only first segment for speed
        seg = segs[0]
        outd = Path(f"/tmp/cba_test/{name}")
        frames = sample_frames(seg, N_FRAMES, outd)
        if not frames:
            print(f"NOFRAMES {name}")
            continue
        det = CourtDetector()
        ok = 0
        for fp in frames:
            img = cv2.imread(str(fp))
            if img is None:
                continue
            H = det.compute_homography(img)
            if H is not None:
                ok += 1
                # write overlay
                oh, ow = img.shape[:2]
                tpl = render_template(det.court_type)
                warp = cv2.warpPerspective(tpl, H, (ow, oh))
                ov = cv2.addWeighted(img, 0.55, warp, 0.45, 0)
                cv2.imwrite(str(fp.with_name(fp.stem + "_overlay.png")), ov)
        summary.append({"match": name, "ok": ok, "n": len(frames),
                        "type": det.court_type})
        print(f"{name}: {ok}/{len(frames)} ok, type={det.court_type}")

    Path("/tmp/cba_test/summary.json").write_text(json.dumps(summary, indent=2))
    print(f"\n=== TOTAL: {sum(s['ok'] for s in summary)}/{sum(s['n'] for s in summary)} ===")

if __name__ == "__main__":
    main()
