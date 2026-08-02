#!/usr/bin/env bash
# production-chain-intake.sh — 新素材生产链进场(bb198 上执行)
#
# 复刻 07-14 生产链(cba-test3 同源):01 检测 → 02 shots → 03 tracklets → 04 team。
# 05 smooth/06 overlay 是给人看的,Gold 进场不需要,不在此驱动内。
#
# 用法(bb198 本地或 ssh 透传):
#   INTAKE_VIDEO=/home/d0ng/basketball-sam/input_video/cba_test4.mov \
#   INTAKE_OUT=/home/d0ng/basketball-artifacts/production-chain-test4-$(date +%Y%m%d-%H%M%S) \
#   bash scripts/production-chain-intake.sh
#
# 纪律:GPU 串行(跑前确认 nvidia-smi 空闲);长任务 nohup;产物必须新目录。

set -euo pipefail

VIDEO="${INTAKE_VIDEO:?set INTAKE_VIDEO}"
OUT="${INTAKE_OUT:?set INTAKE_OUT}"
cd "$(dirname "$0")/.."

if [[ -e "$OUT" ]]; then
  echo "refuse: output dir already exists: $OUT" >&2
  exit 2
fi
mkdir -p "$OUT/detections"
PRE="taskset -c 0-3 nice -n 10"

echo "== 01 detections (bb_venv, GPU)"
DET_VIDEO="$VIDEO" DET_MODEL=weights/rfdetr_basketball \
  DET_OUT="$OUT/detections/detections.jsonl" \
  $PRE ~/bb_venv/bin/python courtstate/experiments/hota_eval/dump_detections.py \
  > "$OUT/01-detections.log" 2>&1

echo "== 02 shots (sam3_venv, scenedetect)"
SHOT_VIDEO="$VIDEO" SHOT_DETECTIONS="$OUT/detections/detections.jsonl" \
  SHOT_OUT="$OUT/shots.jsonl" \
  $PRE ~/sam3_venv/bin/python courtstate/experiments/hota_eval/detect_shots.py \
  > "$OUT/02-shots.log" 2>&1

echo "== 03 tracklets (bb_venv, GPU occluboost)"
TS_VIDEO="$VIDEO" TS_DETECTIONS="$OUT/detections/detections.jsonl" \
  TS_SHOTS="$OUT/shots.jsonl" TS_OUT="$OUT/tracklets.jsonl" TS_TRACKER=occluboost \
  $PRE ~/bb_venv/bin/python courtstate/experiments/hota_eval/run_tracklets_per_shot.py \
  > "$OUT/03-tracklets.log" 2>&1

echo "== 04 team (bb_venv)"
TEAM_IN="$OUT/tracklets.jsonl" TEAM_VIDEO="$VIDEO" TEAM_OUT_DIR="$OUT/team" \
  $PRE ~/bb_venv/bin/python courtstate/consumers/team_cluster.py \
  > "$OUT/04-team.log" 2>&1

{
  echo "video=$VIDEO"
  sha256sum "$VIDEO"
  echo "DET_PLAYER_NMS_IOU=0.70 (repo default)"
  echo "tracker=occluboost"
  echo "scripts_commit=$(git rev-parse --short HEAD 2>/dev/null || echo unknown)"
  date -Is
} > "$OUT/provenance.txt"

echo "INTAKE DONE $OUT"
