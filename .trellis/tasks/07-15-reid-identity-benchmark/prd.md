# R1：ReID 身份 GT 与固定评测集

## Goal

建立后续所有 ReID、KPR、属性和融合实验共用的身份真值，禁止根据模型结果反推标签。

## Requirements

- 从至少 3 个 live shots 抽取 100–300 个 tracklet pairs。
- 标签为 `same/different/uncertain`，记录 reviewer、证据帧、遮挡类型和 confidence。
- 覆盖同队相似球衣、不同队、多人框、轻重遮挡、长断档和号码可见/不可见。
- 至少 50 个同队 hard negatives；至少 30 个 same-ID 跨遮挡 pairs。
- 按比赛或 shot 切 train/validation/test，禁止相邻帧泄漏。

## Acceptance Criteria

- [ ] `tracklet_links_gt.jsonl` 有 schema、manifest、checksum。
- [ ] ≥100 个确定标签；关键 pair ≥30 个双人复核。
- [ ] 输出固定 candidate list 和不可变 test split。
- [ ] 提供 pair precision/recall/F1、ROC/PR、false merge、missed merge 评测脚本。

## Non-Goals

- 不训练模型，不自动填写 GT。
