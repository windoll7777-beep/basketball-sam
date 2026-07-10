# Phase B Implementation

1. 确认阶段 A report 和 GT manifest 完整。
2. 在 experiments 下实现或复用 detection dump；写 schema self-check。
3. 对三个 clips 生成一次检测缓存，记录 SHA-256。
4. 用缓存重跑 OccluBoost，确认与旧 baseline 差异可解释；否则先修 adapter。
5. 接 OC-SORT，运行 smoke、full screening、TrackEval。
6. 接 MixSort；优先隔离环境/容器，不污染 `bb_venv`。
7. 接 Deep-EIoU；若 Python/CUDA/权重或 license 阻塞超过 2 小时，保存命令和错误后跳过。
8. 对每个候选只允许 baseline 参数 + 最多 2 次基于错误类别的调整。
9. 生成 `metrics.csv/json`、runtime 表、license 表和失败事件索引。
10. 按 promotion gate 决策；no-winner 是合法结果。

## Required Evidence

- 输入 detection checksum 一致。
- 完整运行命令和环境包版本。
- 逐 clip + combined metrics。
- FPS/墙钟时间/显存。
- 改善与退化可视化帧索引。
- 候选代码、权重、数据许可证分别记录。

## Deliverable

`docs/research/2026-07-10-sports-tracker-ab.md`，以及必要的 experiments adapter。通过 gate 后才规划迁入 consumers。

