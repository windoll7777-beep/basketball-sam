"""Pick top-N wide-court frames per match for fast QC.
Output: /tmp/cba_top/<key>/t####.jpg + TOP.txt
"""
import shutil
from pathlib import Path
import csv

SRC = Path("/tmp/cba_wide")
DST = Path("/tmp/cba_top")
PER_MATCH = 4
DST.mkdir(parents=True, exist_ok=True)

rows = list(csv.DictReader(open(SRC/"SCORES.csv")))
picks = {}
for r in rows:
    k = r["key"]; w = float(r["wood"]); l = float(r["line"])
    if w < 0.25 or l < 0.01: continue
    score = l * 10 + w
    picks.setdefault(k, []).append((score, r))

for k in picks:
    picks[k].sort(key=lambda x: -x[0])
    picks[k] = picks[k][:PER_MATCH]

out = []
for k, items in picks.items():
    sd = SRC / k
    dd = DST / k
    dd.mkdir(parents=True, exist_ok=True)
    for score, r in items:
        src = sd / r["file"]
        if src.exists():
            shutil.copy(src, dd / r["file"])
            out.append(f"{k}/{r['file']}  wood={r['wood']} line={r['line']} t={r['time']}s")

(DST/"TOP.txt").write_text("\n".join(out))
print(f"picked {len(out)} frames from {len(picks)} matches")
print(f"-> {DST}/TOP.txt")
for line in out: print(line)
