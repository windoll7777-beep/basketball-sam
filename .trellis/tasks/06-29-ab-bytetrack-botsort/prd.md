# A/B 对比 ByteTrack vs BoT-SORT

## 目标

固定 RF-DETR 检测器,只换 tracker,对比 supervision.ByteTrack 与 boxmot BoT-SORT(occluboost 默认)在篮球视频上的 tracks 质量。

## 变量控制(单一变量 = tracker)

| 维度 | 固定 |
|------|------|
| 视频 | `input_video/cba_test1.mov`(198) |
| 检测器 | HF RF-DETR(篮球微调权重) |
| conf | 0.30 |
| 输出 schema | TrackRecord(tracks.jsonl) |

A: `courtstate/consumers/rfdetr_botsort_run.py` (boxmot occluboost)
B: `courtstate/consumers/sv_bytetrack_run.py` (supervision ByteTrack)

## 验收标准

- [ ] 两份 tracks.jsonl 产出,同视频同 conf
- [ ] 量化对比:track id 数、id 切换次数、连续性
- [ ] overlay 视觉对比各一份(overlay_tracks.py)
- [ ] 结论沉淀(哪个 tracker 更适合,记到 spec/experiments 或 journal)

## 执行环境

- 198 `~/bb_venv` (torch 2.6.0+cu124 CUDA True)
- 命令前缀: `ssh bb198 'cd ~/basketball-sam && ~/bb_venv/bin/python ...'`

## 待确认

- 198 `weights/` 下 RF-DETR 权重确切路径
