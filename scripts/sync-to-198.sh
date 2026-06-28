#!/usr/bin/env bash
# sync-to-198.sh — 本机(根源) → 198(GPU 执行机) 代码同步
#
# 只同步代码/文档/规范，保护 198 的执行数据(weights/runs/input_video/.venv)。
# 198 是执行镜像：git 历史不通(独立快照)，靠本脚本对齐代码。
#
# 用法:
#   ./scripts/sync-to-198.sh           # 同步(代码 only)
#   ./scripts/sync-to-198.sh -n        # dry-run，只看会改什么
#   ./scripts/sync-to-198.sh -v        # verbose
#
# 见 docs/devops/198-remote.md 顶层架构与 venv 说明。

set -euo pipefail

REMOTE="${BB198_REMOTE:-bb198:~/basketball-sam/}"
DRY=""
[[ "${1:-}" == "-n" || "${1:-}" == "--dry-run" ]] && DRY="-n"

cd "$(git rev-parse --show-toplevel)"

# 排除规则:代码 in, 数据/权重/环境 out (与 .gitignore + 198 执行数据对齐)
EXCLUDES=(
  --exclude='.git/'          --exclude='.venv/'      --exclude='__pycache__/' --exclude='*.pyc'
  --exclude='*.pt'           --exclude='*.safetensors' --exclude='*.onnx'    --exclude='weights/' --exclude='hf_cache/'
  --exclude='outputs/'       --exclude='out/'        --exclude='runs/'        --exclude='frames/'  --exclude='input_video/'
  --exclude='*.jsonl'        --exclude='*.mp4'       --exclude='*.mov'        --exclude='*.avi'
  --exclude='.claude/'       --exclude='.omc/'       --exclude='.trellis/'
  --exclude='*.bak'          --exclude='*.bak-*'
)

echo "→ rsync 本机代码 → ${REMOTE} ${DRY:+(dry-run)}"
rsync -az --itemize-changes "${EXCLUDES[@]}" $DRY ./ "$REMOTE"
echo "✓ done"
