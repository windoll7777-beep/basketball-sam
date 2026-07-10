"""每 clip 所有 track 抽代表帧（中段帧），画框+id，拼成接触印片图。

看每个 obj_id 是球员/裁判/教练/噪声，标记要清的非球员 track。
"""
from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).parent
OUT = Path(os.environ.get("DUMP_CONTACT_OUT", "/tmp/cba_tracking_cycle/gap_review/contact"))
FONT = ImageFont.load_default()
CELL_W, CELL_H = 320, 200  # 缩略图格
COLS = 6


def load(c: str) -> dict:
    return json.loads((ROOT / f"{c}_tracks_window.json").read_text())


def id_meta(payload: dict) -> dict[int, dict]:
    """obj_id -> {frames:[cf...], mid_cf, row, life}."""
    idf: dict[int, list[tuple[int, dict]]] = {}
    for fr in payload["frames"]:
        cf = int(fr["clip_frame"])
        for r in fr["rows"]:
            idf.setdefault(int(r["obj_id"]), []).append((cf, r))
    meta = {}
    for oid, lst in idf.items():
        cfs = sorted(set(cf for cf, _ in lst))
        mid_cf = cfs[len(cfs) // 2]
        # mid_cf 对应的 row
        row = next((r for cf, r in lst if cf == mid_cf), lst[0][1])
        meta[oid] = {"frames": cfs, "mid_cf": mid_cf, "row": row, "life": len(cfs)}
    return meta


def extract(mp4: Path, cf: int, dst: Path) -> bool:
    r = subprocess.run(
        ["ffmpeg", "-y", "-i", str(mp4), "-vf", f"select=eq(n\\,{cf})",
         "-vsync", "vfr", "-frames:v", "1", str(dst)],
        capture_output=True,
    )
    return dst.exists()


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    for clip in ["clip1", "clip2", "clip3"]:
        payload = load(clip)
        mp4 = ROOT / f"{clip}_clip_clean.mp4"
        meta = id_meta(payload)
        # life 降序
        ids = sorted(meta.keys(), key=lambda o: -meta[o]["life"])
        n = len(ids)
        rows = (n + COLS - 1) // COLS
        sheet = Image.new("RGB", (COLS * CELL_W, rows * CELL_H), (17, 24, 39))
        d = ImageDraw.Draw(sheet)
        tmp = OUT / f"{clip}_tmp.png"
        for i, oid in enumerate(ids):
            m = meta[oid]
            if not extract(mp4, m["mid_cf"], tmp):
                continue
            img = Image.open(tmp).convert("RGB").resize((CELL_W - 4, CELL_H - 24))
            id = ImageDraw.Draw(img)
            r = m["row"]
            sx = (float(r["x1"])) * img.width / 1280
            sy = (float(r["y1"])) * img.height / 720
            sx2 = (float(r["x2"])) * img.width / 1280
            sy2 = (float(r["y2"])) * img.height / 720
            id.rectangle([sx, sy, sx2, sy2], outline=(0, 255, 0), width=2)
            col, row = i % COLS, i // COLS
            x, y = col * CELL_W + 2, row * CELL_H
            sheet.paste(img, (x, y))
            d.rectangle([x, y + CELL_H - 24, x + CELL_W, y + CELL_H], fill=(0, 0, 0))
            d.text((x + 4, y + CELL_H - 20), f"id={oid} life={m['life']}", fill=(0, 255, 0), font=FONT)
        tmp.unlink(missing_ok=True)
        out = OUT / f"{clip}_contact.png"
        sheet.save(out)
        print(f"  {out.name}  ({n} tracks)")
    print(f"\ncontact sheets -> {OUT}")
    return 0


if __name__ == "__main__":
    import sys
    sys.exit(main())
