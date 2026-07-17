# 同 Shot 人工确认碎片合并

## Goal

将人工确认属于同一球员的同-shot碎片轨迹合并，再执行现有 team、位移和短轨后处理。

## Requirements

- 通过 `SMOOTH_MERGE_PAIRS=keep_id:merge_id,...` 显式传入人工确认结果。
- 合并前验证两个 ID 存在、属于同一 shot、没有同帧重叠、没有可靠队伍冲突。
- 只改 `obj_id`，保留原始 `tracklet_id` 作为来源审计字段。
- 未配置 merge pairs 时保持现有行为不变。
- 同一 ID 不得出现在多个 merge pair 中，避免链式或循环歧义。

## Acceptance Criteria

- [x] self-check 覆盖成功合并、同帧冲突拒绝和空配置兼容。
- [x] 人工确认 `2:13`、`9:14` 合并后最终 player ID 从 13 降到 11。
- [x] 输出保持 625 行，逐帧球员框仍为 7–10。
- [x] 新 overlay 中两次遮挡前后分别保持 ID 2 和 ID 9。

## Notes

- `2→13`：gap=3，endpoint IoU=0.63，color corr=0.93，人工确认同一人。
- `9→14`：gap=22，color corr=1.00，人工逐帧确认同一黄球衣球员。
- 输出：`/home/d0ng/basketball-artifacts/production-chain-100-nms07-20260714-131615/tracks_production_merged.jsonl`。
