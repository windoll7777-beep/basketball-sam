# R4：KPR 多人框目标消歧

## Goal

解决一个 bbox 内出现多名球员时“要识别谁”的问题，使用目标 keypoints/point prompt 指定实例，而非让 SAM 或 ReID 猜。

## Requirements

- 先审计现有 KPR 代码、checkpoint 和许可证；无可用权重则做最小替代：SAM multimask + target keypoints 选择。
- 建立多人框专项集，包含前景穿越、同队重叠、只露局部和完全遮挡。
- 比较 bbox-only、SAM single-mask、multimask+center、keypoint-prompt/KPR。
- 输出目标 mask、实例选择分数和 uncertain 原因。

## Acceptance Criteria

- [ ] 多人框目标选择准确率显著高于 bbox-only/SAM single-mask。
- [ ] #04/#05 类型错误可拒绝或选择正确目标。
- [ ] 目标不可见时返回 uncertain，不提取伪完整特征。
- [ ] 权重与代码许可证状态明确。

## Non-Goals

- 不把错误 bbox 自动包装成正确身份标签。
