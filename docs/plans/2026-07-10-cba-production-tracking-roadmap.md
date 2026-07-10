# CBA 720P 单转播机位生产级追踪执行与代理交接计划

## 决策

本周期不再扩展 pose、号码 OCR、颜色修 ID 或 SAM 新路线。目标收窄为：离线、连续镜头内、匿名球员稳定追踪，并通过切镜、tracklet、离线关联和人工 QA 支撑可商用输出。

## 执行顺序

1. **A：HOTA baseline 收口**——修正 3 个现有短片段 GT，跑 fake-GT sanity 与当前 OccluBoost 指标。
2. **B：固定检测的 tracker A/B**——OccluBoost、OC-SORT、MixSort、Deep-EIoU；候选最多 3 轮参数。
3. **C：切镜与 tracklet**——切镜后重置在线 ID，稳定输出 shots/detections/tracklets。
4. **D：离线全局关联 + QA**——time/motion/team/court/appearance，证据不足标 uncertain。
5. **E：跨比赛与整场验收**——3+ 比赛、12–20 clips、1 场整场 pilot、人工修正时间、许可证 BOM。
6. **并行：Build vs Buy**——只核验公开能力并准备 POC 问卷，不代表用户联系供应商。

## 核心 Promotion Gate

- Tracker：AssA 或 IDF1 +3 个百分点；或者 IDsw -25%，且 recall 降幅不超过 2 个百分点、HOTA 降幅不超过 1 个百分点。
- 离线关联：held-out 上 IDsw -30%或 IDF1/AssA +3 个百分点；零跨队硬冲突。
- 所有候选未过 gate 时保留 baseline，停止继续调 tracker。

## 预算

- 10–15 个低成本代理工作日。
- 2–4 个 198 GPU 执行日。
- 2–4 小时人工 GT/QA 抽检。
- 实现任务串行；Build vs Buy 可并行。

## 代理纪律

- 先读父任务与自己的 PRD/design/implement，再动手。
- 固定视频、GT、检测缓存；禁止一个 A/B 同时换 detector 和 tracker。
- 198 只运行，不改代码；重活强制 `taskset -c 0-3 nice -n 10`。
- GT、视频、权重、大 jsonl/mp4 不入 Git。
- 安装阻塞超过 2 小时或调参 3 次不过 gate，记录负结果并停止。
- 不确定身份必须进入人工 QA，不得猜测。
- 每个结论必须附命令、指标、运行环境、失败样例与许可证状态。

## Trellis 任务树

- `07-10-cba-production-tracking-roadmap`（父任务，planning）
  - `07-03-hota-eval-gt300`（A，已有任务）
  - `07-10-sports-tracker-ab`（B）
  - `07-10-shot-tracklet-contract`（C）
  - `07-10-offline-global-association`（D）
  - `07-10-production-validation-licensing`（E）
  - `07-10-build-vs-buy-assessment`（并行研究）

## 推荐交接提示词

```text
进入 /Users/zhangwendong/basketball-sam。
Active task: .trellis/tasks/<分配给你的任务>
先读 AGENTS.md、.trellis/workflow.md、父任务 prd/design/implement/agent-handoff，
再读本任务 prd/design/implement 和 jsonl context。
只执行本任务，不扩展方向。达到 stop condition 就提交负结果。
完成时给出变更文件、复现命令、指标、运行成本、失败样例、许可证和未验证项。
不要 push，不要代表用户联系供应商。
```

完整细节已写入 basketball-sam 的 `.trellis/tasks/07-10-cba-production-tracking-roadmap/` 及各子任务目录。

