# 球场区域 player 过滤

## Goal

利用可靠 homography 和 bbox 脚点，删除明确位于 FIBA 球场外的 player 检测，减少裁判、教练、替补和场边人员污染。

## Requirements

- 区分 `inside`、`outside`、`unknown`，标定失败必须为 unknown。
- 只在显式开关启用时删除 outside player。
- 非 player 原样保留。
- 球场边界允许可配置安全余量，避免边线附近真实球员被删。
- 输出过滤统计。

## Acceptance Criteria

- [x] synthetic test 覆盖场内、场外和边界余量；标定失败保持 unknown。
- [x] 默认关闭时不生成过滤 key，输出行数不变。
- [x] 500 帧过滤后场边误检下降，场上球员无明显减少。
- [x] 可直接进入后续 summary/association。

## Validation Notes

- 单 shot 静态 H 会误删 1582/4337，禁止用于区域过滤。
- 动态 H stride=10 + 逐帧硬删仍误删真实球员，已废弃。
- 最终策略：动态 H stride=10、边界余量 300cm、整段 outside≥80%、至少 5 行才删除。
- 500 帧：删除 2 个场外 tracklet、37 行；4337 → 4300 行；后续球场关联 40 tracklets → 28 global IDs。
- 最终视频：`~/Movies/basketball-sam/court-filter-final/overlay-court-filter-associated-500.mp4`。
- 人工发现 `ID5 → ID22`：源 `tracklet 31` 仅 3 帧，team 被误判 A，导致 team 硬约束阻止与 `tracklet 5` 合并。
- 已写 append-only QA merge patch：`1:5 + 1:31 → global 5`；不改自动阈值，不重编号其他 ID。
- 修正版：`~/Movies/basketball-sam/court-filter-final/overlay-court-filter-associated-corrected-500.mp4`。
- 自动关联根因修复：uncertain 候选不再先合并；仅互为最佳、双方 margin 足够、cost≤阈值的边进入 union。
- 球场+OSNet 无 patch 重跑：40 tracklets → 37 IDs，仅保留 3 个高置信合并组；`1:31` 保持独立 uncertain，不再错并到 `1:7`。
- 保守自动版：`~/Movies/basketball-sam/uncertain-safe/overlay-uncertain-safe-500.mp4`。
