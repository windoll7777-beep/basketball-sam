#!/usr/bin/env bash
# build-review-web-copy.sh — 生成审包的 Web 瘦身副本供局域网 HTTP 服务
#
# 原审包(frozen artifact)不动;副本只把 jpg 缩到 960px/q70,index.html 与
# json/jsonl 原样复制。证据图不在 binding 计算内(binding 在建包时由
# tracklets/ledger/frames/template 决定),缩放只影响显示层,与多骨架重渲染同理。
#
# 用法:
#   scripts/build-review-web-copy.sh <serve_root> <pkg_dir> [pkg_dir...]
#   scripts/build-review-web-copy.sh /tmp/review-serve outputs/gold-cba-test6/review-packages/*/

set -euo pipefail

SERVE_ROOT="${1:?serve root}"
shift

for pkg in "$@"; do
  pkg="${pkg%/}"
  game="$(basename "$(dirname "$(dirname "$pkg")")")"
  name="$game/$(basename "$pkg")"
  dest="$SERVE_ROOT/$name"
  mkdir -p "$dest"
  # 文本文件原样复制
  find "$pkg" -type f ! -name "*.jpg" ! -name "*.jpeg" ! -name "*.png" | while read -r f; do
    rel="${f#$pkg/}"
    mkdir -p "$dest/$(dirname "$rel")"
    cp "$f" "$dest/$rel"
  done
  # 图片缩放(仅宽于 960 的才缩,小图原样复制,避免 sips 放大小图)
  find "$pkg" -type f \( -name "*.jpg" -o -name "*.jpeg" \) | while read -r f; do
    rel="${f#$pkg/}"
    mkdir -p "$dest/$(dirname "$rel")"
    width="$(sips -g pixelWidth "$f" 2>/dev/null | awk '/pixelWidth/{print $2}')"
    if [[ -n "$width" && "$width" -gt 960 ]]; then
      sips -Z 960 -s format jpeg -s formatOptions 70 "$f" --out "$dest/$rel" >/dev/null
    else
      cp "$f" "$dest/$rel"
    fi
  done
  echo "✓ $name -> $dest ($(du -sh "$dest" | cut -f1))"

  # 旧模板页面的显示层补丁:证据预加载 + 拖动防抖(原包不动,仅改副本 html)
  if [[ -f "$dest/index.html" ]]; then
    python3 - "$dest/index.html" <<'PYEOF'
import sys
path = sys.argv[1]
s = open(path, encoding="utf-8").read()
anchor = "    function currentEvidence() { return CASES[cursor] ? CASES[cursor].evidence : []; }"
if anchor in s and "preloadEvidence" not in s:
    s = s.replace(anchor, anchor + """
    const imageCache = new Map();
    let sliderTimer = null;
    function preloadEvidence() {
      for (const item of currentEvidence()) {
        if (!imageCache.has(item.path)) { const img = new Image(); img.src = item.path; imageCache.set(item.path, img); }
      }
    }""")
    s = s.replace(
        "      evidenceCursor=0; shownAt=Date.now(); renderEvidence(); restartTimer(); save();",
        "      evidenceCursor=0; shownAt=Date.now(); preloadEvidence(); renderEvidence(); restartTimer(); save();")
    s = s.replace(
        "    document.getElementById('slider').addEventListener('input',event=>{playing=false;evidenceCursor=Number(event.target.value);renderEvidence();restartTimer();});",
        """    document.getElementById('slider').addEventListener('input',event=>{
      playing=false;evidenceCursor=Number(event.target.value);
      document.getElementById('frameCount').textContent=`观察 ${evidenceCursor+1} / ${currentEvidence().length}`;
      if(sliderTimer)window.clearTimeout(sliderTimer);
      sliderTimer=window.setTimeout(()=>{renderEvidence();restartTimer();},90);
    });""")
    open(path, "w", encoding="utf-8").write(s)
    print(f"  显示层补丁: {path}")
PYEOF
  fi
done
