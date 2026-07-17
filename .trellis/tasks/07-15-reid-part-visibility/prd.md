# R3：Pose 部位可见性与局部 Embedding

## Goal

把球员拆成头、躯干、左右臂、左右腿和鞋等区域，只比较双方共同可见部位，降低遮挡污染。

## Requirements

- 复用现有 pose 模型；不以 pose handcrafted features 直接替代 ReID。
- 为每个样本输出 keypoints、part boxes/masks、visibility 和局部 embedding。
- 同时保留 global embedding；局部无效时自动回退 global。
- 对 masked/unmasked、global-only、global+parts 做固定 GT 消融。

## Acceptance Criteria

- [ ] ≥95% clean 样本产出合法部位 manifest。
- [ ] 不可见部位不参与相似度。
- [ ] global+parts 在遮挡子集过 promotion gate，或记录明确负结果。
- [ ] 输出部位可视化和错误案例。

## Non-Goals

- 不重新证明纯 pose 几何可识别人；历史负结果继续有效。
