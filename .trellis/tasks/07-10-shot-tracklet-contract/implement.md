# Phase C Implementation

1. 建 cut GT：抽取 2–3 段，标 hard cut/fade/replay transition 帧。
2. 选择维护活跃且许可证可接受的轻量工具做 baseline；锁定版本。
3. 写统一 wrapper 输出 `shots.jsonl` 和 manifest。
4. 写 cut evaluation，容差 ±2 帧，报告 precision/recall/F1。
5. 调整最多 3 次；仍未达标则保留 uncertain cuts 并升级人工 QA，不训练新模型。
6. 修改 tracker orchestration：逐 shot 重置状态，写 `tracklets.jsonl`。
7. 写 schema/round-trip/edge-case tests。
8. 用阶段 A clips 和至少一段包含明显切镜的视频 smoke。
9. 输出 `docs/research/2026-07-10-shot-tracklet-contract.md`。

