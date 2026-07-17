# R9：500 帧与跨比赛生产验收

## Goal

验证篮球部位 ReID 链路是否在长片段和跨比赛条件下真实改善身份稳定性，并完成交付与许可证判断。

## Requirements

- 顺序运行 100 帧 smoke、现有 500 帧、长连续片段、至少 3 场比赛。
- 固定报告 HOTA、AssA、IDF1、IDsw、pair F1、false merge、missed merge 和 QA 秒/项。
- 记录 GPU 时间、显存、磁盘、失败恢复和人工成本。
- 生成 before/after overlay、关键错误接续页和 go/no-go。
- 检查代码、权重、训练数据许可证三层状态。

## Acceptance Criteria

- [ ] 500 帧和跨比赛验证均可复现。
- [ ] 达到父任务 promotion gate，且无跨队硬冲突。
- [ ] 至少人工检查 100 个接续事件和 100 个拒绝事件。
- [ ] 最终视频、指标、错误集和运行说明交付到本机与 Hermes 飞书。
- [ ] 输出 `Go / Conditional Go / No-Go` 和下一步唯一主因。

## Non-Goals

- 不把单场过拟合结果称为生产成功。
