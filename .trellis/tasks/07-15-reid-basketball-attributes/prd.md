# R6：篮球外观属性标签与辅助头

## Goal

把护臂、护腿、袜子、鞋、发带、头发和上下装颜色作为辅助证据，提升同队 hard-negative 区分能力。

## Requirements

- 属性 schema：上衣/短裤主色、鞋、袜、发带、左右护臂、左右护腿、头发长短、号码可见性。
- 每项支持 `unknown`；遮挡或像素不足不得强标 `no`。
- 先做标签一致性与像素可见性审计，再决定训练哪些属性头。
- 属性分数只做 soft evidence，不直接决定身份。
- 肤色不建立显式身份类别。

## Acceptance Criteria

- [ ] 属性 schema、审核页和标注指南完成。
- [ ] 至少 200 个 clean crops 有可审计属性标签。
- [ ] 只保留验证集准确率和稳定性足够的属性。
- [ ] 属性加入后同队 hard-negative 指标改善且 false merge 不升。

## Non-Goals

- 不做庞大服饰识别产品，不用属性替代 ReID。
