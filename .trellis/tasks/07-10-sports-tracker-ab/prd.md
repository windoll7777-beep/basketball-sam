# 阶段 B：体育专用 Tracker 低成本 A/B

## Goal

在同一 CBA 720P 视频、同一帧范围、同一 RF-DETR 检测结果和同一 GT 下，对比当前 OccluBoost、OC-SORT、MixSort、Deep-EIoU，确定是否存在值得进入下一阶段的关联方案。

## Requirements

- 必须先完成阶段 A baseline。
- 先生成只含检测的 `detections.jsonl`；不得把已有 track ID 当检测输入。
- 候选顺序：OccluBoost baseline → OC-SORT → MixSort → Deep-EIoU。
- Deep-EIoU 因许可证不明确，只能做研究比较。
- 每个候选先 100–150 帧 smoke，再跑 3 个 screening clips。
- 每个候选最多 3 组有理由的参数；禁止无界网格搜索。
- 安装或兼容性问题超过 2 小时，记录 blocker 后跳过。
- 不更换检测器、GT、片段或评分脚本。
- 输出准确率、关联指标、运行时间、FPS、显存、许可证和集成成本。

## Promotion Gate

候选必须满足任一项，且 recall 下降不超过 2 个百分点：

- AssA 或 IDF1 比 baseline 提升至少 3 个百分点；或
- IDsw 降低至少 25%，HOTA 下降不超过 1 个百分点。

## Acceptance Criteria

- [ ] 检测缓存具有 schema、checksum 和 round-trip self-check。
- [ ] 至少 baseline 与 OC-SORT 完成同口径评测。
- [ ] MixSort/Deep-EIoU 完成或有可复现的 blocker 证据。
- [ ] 输出逐 clip 和 combined 对比表。
- [ ] 输出至少 5 个 winner 改善案例和 5 个退化案例。
- [ ] 给出 winner / no-winner 明确结论。
- [ ] 商用推荐与研究推荐分开，未确认许可证的候选不得进入商用核心。

## Non-Goals

- 不做新 detector 训练。
- 不做 team/OCR/pose/SAM 身份修正。
- 不迁移整个 TrackLab 或 SoccerNet。
- 不在本任务做切镜和全局 ID。

