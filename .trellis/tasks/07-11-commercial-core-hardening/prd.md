# E3：商用核心许可证与工程收敛

## Goal

把通过 E2 的最小管线收敛为可复现、可恢复、许可证可审计的 stable consumer；未解决许可证和质量 gate 前不宣称商用 ready。

## Requirements

- 建代码、权重、训练数据三层 BOM，含版本、来源、license、用途和 owner。
- BoxMOT AGPL 必须选择：商业授权、许可证友好替代、或不进入交付核心。
- 核对 RF-DETR 权重、Kali 代码/权重、球队分类及任何训练数据权利。
- 从 experiments 迁出的代码必须无硬编码路径、参数收敛、有 tests、resume、logging 和 manifest。
- 原始 experiments 保留做对照，不在迁移中删除。
- 建单命令 dry-run 和失败恢复 runbook。

## Acceptance Criteria

- [ ] BOM 每项为 green/yellow/red；red 不进入商用核心。
- [ ] 稳定 runner 在干净环境完成 smoke。
- [ ] contracts、resume 和错误处理有测试。
- [ ] 输出质量与人工成本引用 E2 证据。
- [ ] 给出 Go / Conditional Go / No-Go。

