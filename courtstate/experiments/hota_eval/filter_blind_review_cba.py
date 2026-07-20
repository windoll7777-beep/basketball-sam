"""Filter the R9 blind-review package to a single game (CBA only).

Keeps review_id stable so labels stay compatible; regenerates the reviewer
package (review.html + review_items.jsonl + hardlinked crops + sha list)
with a fresh localStorage namespace. Recorded as a review-scope decision:
FIBA/testing items excluded per reviewer request; cross-game identity
evidence for Game C is therefore not reviewed in this round.
"""
from __future__ import annotations

import argparse
import hashlib
import html
import json
import os
from pathlib import Path

PAGE_TEMPLATE = """<!doctype html><meta charset=utf-8><title>R9 blind review (CBA)</title><style>body{background:#111;color:#eee;font-family:sans-serif}header{position:sticky;top:0;background:#222;padding:10px}.pair{display:grid;grid-template-columns:1fr 1fr;gap:12px}.pair div{display:flex;gap:6px}.pair img{max-width:32%;max-height:300px}section{border:2px solid #555;margin:16px;padding:12px}button,input{font-size:16px;margin:8px;padding:8px}</style><header>Reviewer <input id=reviewer><button onclick=exportLabels()>Export</button><span id=progress></span></header>__CARDS__<script>const cases=__PAYLOAD__,ids=new Set(cases.map(c=>c.review_id)),labelKey='r9labels:__NS__',whoKey='r9who:__NS__',stored=JSON.parse(localStorage.getItem(labelKey)||'{}'),labels=Object.fromEntries(Object.entries(stored).filter(([id])=>ids.has(id))),starts={},who=document.getElementById('reviewer');who.value=localStorage.getItem(whoKey)||'';function current(){return Object.values(labels).filter(row=>ids.has(row.review_id));}function update(){document.getElementById('progress').textContent=' Reviewed '+current().length+'/'+cases.length;localStorage.setItem(labelKey,JSON.stringify(labels));}function mark(button,label){if(!who.value.trim()){alert('Enter reviewer');return;}localStorage.setItem(whoKey,who.value.trim());const s=button.closest('section'),c=cases[+s.dataset.index];labels[c.review_id]={...c,label,reviewer:who.value.trim(),review_seconds:Math.max(1,Math.round((Date.now()-(starts[c.review_id]||Date.now()))/1000))};s.querySelector('p').textContent='Reviewed: '+label;update();}function exportLabels(){const a=document.createElement('a'),text=current().map(JSON.stringify).join('\\n')+'\\n';a.href=URL.createObjectURL(new Blob([text],{type:'application/jsonl'}));a.download='r9_blind_labels_cba.jsonl';a.click();}const observer=new IntersectionObserver(es=>es.forEach(e=>{if(e.isIntersecting)starts[cases[+e.target.dataset.index].review_id]??=Date.now();}),{threshold:.5});document.querySelectorAll('section').forEach(s=>observer.observe(s));update();</script>"""

CARD_TEMPLATE = (
    '<section data-index="{index}"><h2>Case {number}</h2><div class="pair"><div>{left}</div><div>{right}</div></div>'
    '<button onclick="mark(this,\'same\')">Same</button><button onclick="mark(this,\'different\')">Different</button>'
    '<button onclick="mark(this,\'uncertain\')">Uncertain</button><p>Unreviewed</p></section>'
)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-package", required=True, type=Path)
    parser.add_argument("--selection-audit", required=True, type=Path)
    parser.add_argument("--game", required=True)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()

    keep = {
        row["review_id"]
        for row in (json.loads(line) for line in args.selection_audit.read_text().splitlines() if line.strip())
        if row["game_id"] == args.game
    }
    items = [
        {**row, "label": None, "reviewer": None, "review_seconds": None}
        for row in (json.loads(line) for line in (args.source_package / "review_items.jsonl").read_text().splitlines() if line.strip())
        if row["review_id"] in keep
    ]
    items.sort(key=lambda row: row["review_order"])
    for order, row in enumerate(items, 1):
        row["review_order"] = order
    if not items:
        raise RuntimeError(f"no items for game {args.game}")

    out = args.output
    for row in items:
        review_id = row["review_id"]
        src_dir = args.source_package / "crops" / review_id
        dst_dir = out / "crops" / review_id
        dst_dir.mkdir(parents=True, exist_ok=True)
        for src in src_dir.iterdir():
            dst = dst_dir / src.name
            if dst.exists():
                dst.unlink()
            try:
                os.link(src, dst)
            except OSError:
                dst.write_bytes(src.read_bytes())

    cards = []
    for index, row in enumerate(items):
        left = "".join(f'<img src="{html.escape(e["path"], quote=True)}">' for e in row["evidence"] if e["side"] == "left")
        right = "".join(f'<img src="{html.escape(e["path"], quote=True)}">' for e in row["evidence"] if e["side"] == "right")
        cards.append(CARD_TEMPLATE.format(index=index, number=index + 1, left=left, right=right))
    payload = json.dumps(items, ensure_ascii=False, separators=(",", ":")).replace("</", "<\\/")
    namespace = "883379cf029770c5-cba"
    page = PAGE_TEMPLATE.replace("__CARDS__", "".join(cards)).replace("__PAYLOAD__", payload).replace("__NS__", namespace)
    (out / "review.html").write_text(page)
    (out / "review_items.jsonl").write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in items))

    sha_lines = []
    for path in sorted(out.rglob("*")):
        if path.is_file():
            sha_lines.append(f"{sha256_file(path)}  {path}")
    (args.output.parent / f"{out.name}.sha256").write_text("\n".join(sha_lines) + "\n")
    print(json.dumps({"game": args.game, "items": len(items), "files": len(sha_lines)}, ensure_ascii=False), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
