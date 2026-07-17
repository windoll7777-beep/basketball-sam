# 球场坐标关联

## Goal

修正 tracklet 球场投影方向，并在跨 shot 离线关联中优先使用球场坐标速度与外推误差，减少镜头缩放和机位变化造成的错误关联。

## Requirements

- 使用 `H` 的逆矩阵完成 frame pixel → court cm 投影。
- bbox 脚点超出合理球场范围时写 null，不让场边人员污染关联。
- tracklet summary 输出二维球场速度 `court_vx/court_vy`。
- 有可靠球场坐标时使用球场速度硬门控和二维外推 cost；缺失时保留像素 motion fallback。
- 参数通过 env 控制，默认不开启，便于 A/B。

## Acceptance Criteria

- [x] synthetic test 覆盖投影方向、球场速度门控、球场外推优于像素外推。
- [x] 原 motion-only 测试保持通过。
- [x] 500 帧片段完成 court on/off A/B。
- [x] 输出 reasons 明确记录 court speed/error 或 pixel fallback。

## Validation Notes

- 本地 association tests、`py_compile`、`git diff --check` 通过。
- 500 帧：42 tracklets；像素关联 26 IDs / 121 edges，球场关联 30 IDs / 119 edges，球场版更保守。
- 有效球场脚点 2755/4337；场外脚点写 null，并回退像素关联。
- 对比视频：`~/Movies/basketball-sam/before-after-court-association-500.mp4`，左旧版、右球场关联版。
- 人工复核 6 个合并组、12 条连续边：未见明显跨球员误合并；球场版候选可保留。
- `gid25` 等残余问题主要来自裁判/教练/场边人员被分类为 player，应在检测分类或球场区域过滤阶段处理，不继续收紧关联阈值。
- QA 图：`~/Movies/basketball-sam/court-qa/court-merged-groups.png` 与 `court-merge-edges.png`。
