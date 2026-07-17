# R7：篮球领域 ReID 微调与消融

## Goal

基于预训练 ReID 权重做篮球领域微调，学习同队球员的局部差异；不从零训练。

## Requirements

- 候选至少包含 generic OSNet、sports OSNet 和最佳 part/KPR backbone。
- 损失候选：ID classification、triplet、part visibility、temporal consistency；逐项消融。
- positives 只来自人工身份 GT 或保守同 tracklet clean 样本。
- hard negatives 优先同帧同队；训练、验证按比赛/shot 隔离。
- 真实错误遮挡帧不作为身份正样本；遮挡增强必须可控并记录 visibility。

## Acceptance Criteria

- [x] 训练数据 manifest、checksum、许可证和 split 固定。
- [x] baseline 与每个 loss/输入分支有同口径消融表。
- [x] held-out identity GT 通过父任务 promotion gate。
- [x] 无提升时保留预训练基线并记录负结果。

## Non-Goals

- 不使用许可证不明的 SportsMOT 权重进入商用核心。
