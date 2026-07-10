# Phase D Implementation

1. 从阶段 C 产物生成 tracklet summary。
2. 写 hard-constraint candidate generator 和 synthetic tests。
3. 实现 motion/time baseline，先不接 appearance。
4. 依次加入 team、court、appearance，保存每次 ablation。
5. 输出完整 score components 和决策原因。
6. 实现 uncertain queue；禁止低分候选强制合并。
7. 复用或最小扩展现有网页标注工具，支持 QA merge/split/reject。
8. 实现 append-only patch replay 和 corrected output。
9. 在 tune split 最多 3 轮调权重，在 held-out 一次性评测。
10. 按 gate 决定 promote 或回退。

## Deliverables

- experiments 原型 + tests。
- `docs/research/2026-07-10-offline-association.md`。
- metrics/ablation 表。
- QA 操作说明和人工成本统计。

