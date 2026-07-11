# E1：跨 Shot 身份 GT 与 QA 基准

## Goal

为 D 阶段离线关联建立最小但可审计的跨-shot身份真值，并测量 uncertain queue 的人工处理成本；在此之前不再调 global association cost。

## Requirements

- 从现有 3 live shots 抽 50–100 个候选 tracklet pairs，覆盖 same-team、cross-team、clear、occluded 和 hard-negative。
- 标签 schema：`same/different/uncertain` + reviewer + evidence frames + confidence。
- 允许 uncertain；禁止根据算法输出反推 GT。
- 至少 20 个关键 pairs 双人复核，冲突保留并进入 adjudication。
- 对 motion、+team、+court、+appearance 使用同一 link GT 做 ablation。
- 指标至少包括 pair precision/recall/F1、false merge、missed merge；可行时转换为 IDF1/IDsw。
- 对 20 个 uncertain case 记录真实 QA 秒/项和操作次数。

## Acceptance Criteria

- [ ] `tracklet_links_gt.jsonl` 有 schema、manifest、checksum 和 reviewer 信息。
- [ ] ≥50 个确定标签，另可有 uncertain。
- [ ] ≥20 个关键 pair 完成双人复核。
- [ ] 四组 ablation 使用相同 GT，输出指标和错误例。
- [ ] 给出 QA 秒/项和一场比赛人工成本估算。
- [ ] 明确自动关联 promote/keep fallback/stop。

## Non-Goals

- 不训练 ReID，不重新做号码 OCR。
- 不要求给球员实名；只判断两个 tracklets 是否同一人。

