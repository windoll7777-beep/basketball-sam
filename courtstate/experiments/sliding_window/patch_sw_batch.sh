#!/bin/bash
set -e
cd /root/autodl-tmp
BATCH=380
TOTAL=1169
OUT=/root/autodl-tmp/test2_batch
mkdir -p "$OUT"
> "$OUT/tracks.jsonl"
for ((start=0; start<TOTAL; start+=BATCH)); do
    echo "=== BATCH start=$start ==="
    SAM3_VIDEO_DIR=/root/autodl-tmp/test2_full SAM3_OUT_DIR="$OUT" SAM3_PROMPTS=person SAM3_START=$start /root/miniconda3/bin/python /root/autodl-tmp/patch_sw_batch.py
    echo "BATCH $start DONE"
done
echo "ALL DONE -> $OUT/tracks.jsonl"