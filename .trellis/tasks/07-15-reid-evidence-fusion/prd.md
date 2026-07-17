# R8：身份证据融合与保守关联

## Goal

把 global/part ReID、号码、属性、球队、球场坐标和运动统一成可解释的保守关联分数。

## Requirements

- 每条候选边输出证据分解、best/second margin、冲突和拒绝原因。
- 球队硬冲突直接拒绝；号码仅在双方高置信时做强证据。
- 关联需 reciprocal best、阈值和 margin；不满足保持 uncertain。
- 对 appearance missing、court missing、号码 unknown 有明确 fallback。
- 与现有 uncertain-safe association 使用同一 GT A/B。

## Acceptance Criteria

- [ ] false merge 不高于现有 conservative baseline。
- [ ] fixed GT 上达到父任务 promotion gate。
- [ ] #01–#05 遮挡帧不会污染关联 prototype。
- [ ] 输出 tracks、qa_queue、证据 JSON 和 overlay。

## Non-Goals

- 不为减少 ID 数量强行合并 uncertain 候选。
