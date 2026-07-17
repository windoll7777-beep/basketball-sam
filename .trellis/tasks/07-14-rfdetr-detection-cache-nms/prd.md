# RF-DETR 检测缓存重复框去重

## Goal

去除 RF-DETR detection cache 中同帧同球员的高 IoU 重复框，减少后续 tracker 重复轨迹和 ID 碎片。

## Requirements

- 只对 `player` 类做 class-aware greedy NMS；不得改变 ball/referee 记录。
- NMS 阈值由 `DET_PLAYER_NMS_IOU` 控制，默认 0.70；设为 0 时禁用。
- 保持 `detections.jsonl` schema，不写 tracker ID。
- 输出 raw/kept/removed 计数和 checksum。
- 使用同一 100 帧、同一模型、同一 confidence 重跑生产链路 A/B。

## Acceptance Criteria

- [x] self-check 覆盖重复 player 删除、非 player 保留、禁用 NMS。
- [x] 100 帧 detection cache 中 IoU ≥ 0.7 的 player 重复对清零。
- [x] live shot player mean 9.49，仍符合 8 人阈值；每帧保留合理人数。
- [x] 最终 player ID 从 15 降至 13，5 条满长轨增至 5 条且第 6 条达到 70 帧。

## Notes

- Baseline：796 个 player detections；IoU ≥ 0.7 重复对 52 个，影响 44 帧。
- NMS 0.70：删除 52 个重复框；最终 625 rows、13 IDs，baseline 为 625 rows、15 IDs。
