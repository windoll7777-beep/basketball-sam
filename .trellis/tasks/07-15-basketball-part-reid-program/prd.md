# 篮球部位 ReID 与遮挡身份工程

## Goal

在 CBA 720p 单转播机位上建立可审计、保守、可商用评估的球员身份链路：全身 ReID、可见部位 ReID、KPR 多人消歧、tracklet 多帧融合、篮球属性和号码证据共同工作；不确定时保持断开，不制造错误连续身份。

## Dependencies

- 复用 `07-15-sam-reid-dataset` 的 SAM2 数据和审核结论。
- 复用 `07-11-cross-shot-identity-gt-qa` 的 same/different/uncertain 标签契约。
- 复用现有检测、shot、tracklet、球场坐标和 conservative association 产物。
- 号码 OCR 仅作为辅助证据；已有负结果不重复投入同一路线。

## Execution Order

1. R1 固定身份评测集。
2. R2 清洗训练样本并冻结遮挡帧 appearance。
3. R3/R4 分别验证部位可见性与 KPR 多人框消歧。
4. R5 做 tracklet 多帧 prototype。
5. R6 只在前述基线有效后做篮球属性。
6. R7 微调篮球 ReID 并完成消融。
7. R8 接入保守关联。
8. R9 做 500 帧、长片段和跨比赛验收。

## Promotion Gates

- 所有模型使用同一 identity GT、同一候选 pairs、同一数据切分。
- 新方案 pair precision 不得下降；false merge 必须低于当前 conservative baseline。
- 相比最佳现有 OSNet，pair F1 或 IDF1 至少提升 3 个百分点，或 IDsw 至少下降 20%。
- 严重遮挡和多人框不得更新 appearance prototype。
- 连续三次调参不过 gate，记录负结果并停止该分支。
- 权重、代码或训练数据许可证不清晰，不进入商用核心。

## Acceptance Criteria

- [ ] 九个阶段任务都有可复现命令、产物、指标和 go/no-go。
- [ ] 固定 GT 覆盖 same-team hard negatives、遮挡、多人框和跨断档候选。
- [ ] 最终链路输出 `confirmed/uncertain/different`、证据分解和拒绝原因。
- [ ] 完成 500 帧、长片段、至少 3 场比赛验证。
- [ ] 输出最终 overlay、错误集、指标表、运行成本和许可证清单。
- [ ] 生产默认仍保守：无法证明同一人时不合并。

## Non-Goals

- 不从零训练大型视觉基础模型。
- 不承诺 720p 下每帧号码可读。
- 不用肤色、单一颜色、单帧 SAM mask 或单一号码作为身份硬规则。
- 不追求实时推理。
