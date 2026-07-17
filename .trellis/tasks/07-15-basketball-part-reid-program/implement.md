# Implementation Plan

1. 执行 R1，冻结身份 GT 与 splits。
2. 完成当前 `07-15-sam-reid-dataset`，把人工审核结论转入 R2。
3. 执行 R2，先阻止污染样本和遮挡 appearance 更新。
4. 并行准备 R3/R4 资产审计；实现时一次只启动一个代码子任务。
5. R3/R4 过 gate 后执行 R5；否则保留最佳可用分支。
6. R6 仅在同队 hard-negative 仍是主错误时启动。
7. R7 使用固定 GT 和 manifest 微调、消融。
8. R8 接入现有 association，默认 uncertain-safe。
9. R9 完成长片段、跨比赛、许可证和交付。

每阶段结束必须记录：命令、环境、输入 checksum、产物路径、指标、错误例和 go/no-go。
