# 成熟视频追踪方案调研

## Goal

在当前 `basketball-sam` 约束下，调研可直接借鉴或低成本接入的成熟视频追踪方案，评估它们对 **player persistent ID / id switch** 问题的真实帮助。产出是一份带优先级和适配判断的候选清单，不是新 tracker 实现。

## Background

- 当前主问题是 player id switch / 串号（593 次互换，几何相近 IoU 0.37、体型比 0.83）。
- 已验证的低成本路线大多为负结果：
  - `smooth_tracks.py` 只缓解框抖，不解决 id。
  - `team_cluster.py` 可分队但约 20% 误判，救不了 id 互换。
  - 免训练 jersey number ReID 在当前视频失效（域差距）。
  - 号码微调因数据/标注门槛放弃。
  - CourtDetector 与 YOLO-pose 场地标定都未达可用于约束追踪的稳定度（CV 256% / 341%）。
- 工作流约束：本机写代码；198 仅跑任务；不再用 BB3；198 重活必须 `taskset -c 0-3 nice -n 10`。

## Requirements

- **调研范围（开源为主）**：
  - 主池：体育专用、尤其篮球相关的开源 tracking 方案，与可复用 RF-DETR 的轻改方案**同等优先**，一起评估。
  - 次池：通用 MOT/tracker 主路替代（BotSort/ByteTrack/OccluBoost/BoostTrack 之外的更强关联或 ReID 方案）。
  - 对照（少量）：场地标定、号码识别、VLM/大模型视频理解、闭源/付费/云方案。
- **每个候选必须回答**：
  - 它解决的是检测、关联、ReID、号码识别、场地约束，还是仅离线理解/标注。
  - 与本项目相比最可能改善的环节。
  - 接入门槛：代码改造、权重、数据、算力、是否依赖云。
  - 主要风险：demo 幻觉、域差距、机位假设、闭源、费用、数据门槛。
- **输出**：按优先级排序的候选清单，每条带“值得试 / 不值得试 / 仅辅助用途”判断，不做纯罗列。
- 结论落回本项目约束：当前视频质量、当前机位、198 执行机、尽量避免大规模标注和重训练。

## Acceptance Criteria

- [ ] 给出按优先级排序的候选清单。
- [ ] 每个候选有适配结论、接入门槛、主要风险。
- [ ] 明确指出哪些只是 demo 强但不适合当前项目。
- [ ] 给出 1-3 个下一步建议：可试、可延后、应放弃。
- [ ] 结论沉淀到 journal / spec，供后续任务复用。

## Out of Scope

- 不直接实现新 tracker / 新训练流程。
- 不做新数据标注或模型微调。
- 不把“论文存在”视为“工程可用”。

## Open Questions

- 无。执行方式：inline 并行 WebSearch，结论落 `.trellis/tasks/06-30-mature-tracking-solutions-research/research/`。
