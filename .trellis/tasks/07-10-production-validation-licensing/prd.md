# 阶段 E：跨比赛生产验收与许可证收口

## Goal

把通过前序 gate 的方案放到跨比赛和完整比赛中验证，衡量质量、人工修正成本、运行稳定性、资源成本和商用许可证，形成可执行的 Go / Conditional Go / No-Go 决策。

## Requirements

- 固定至少 3 场 CBA 比赛、12–20 个短片段，覆盖不同球队/场馆/镜头距离/遮挡/快攻/回放。
- 固定 train/tune/test 列表，test 不参与调参。
- 至少运行 1 场完整比赛 pilot。
- 记录 HOTA/AssA/IDF1/IDsw/recall、IDsw per player-minute、uncertain 数量和人工修正时间。
- 记录墙钟时间、FPS、显存、磁盘、失败重跑和断点恢复。
- 将通过 gate 的代码从 experiments 收敛到 consumers，补最小测试、配置和运行文档。
- 建立代码/权重/数据/license BOM；每项标 green/yellow/red 和处理人。
- 对 BoxMOT AGPL、Deep-EIoU license unknown、SportsMOT CC BY-NC 等风险给出替换/授权方案。

## Acceptance Criteria

- [ ] 验证集 manifest 与 split 固定并有 checksum。
- [ ] 12–20 clips 全部完成同口径评测。
- [ ] 至少一次完整比赛从输入到输出完成，故障和人工修正时间已记录。
- [ ] 稳定路径无硬编码机器路径，支持 resume，输入缺失时清晰失败。
- [ ] 核心 contract 有单元/round-trip tests。
- [ ] license BOM 覆盖代码、权重、数据三层。
- [ ] 输出按错误类别的质量报告和产品成本报告。
- [ ] 给出 Go / Conditional Go / No-Go 及理由。

## Decision Guidance

- `Go`：质量和人工成本达到用户认可门槛，核心许可证可商用，无阻塞性稳定性问题。
- `Conditional Go`：技术指标可用，但仍需许可证授权、更多场馆验证或人工流程优化。
- `No-Go`：跨比赛显著退化、整场人工成本不可接受，或商用核心无法合法部署。

