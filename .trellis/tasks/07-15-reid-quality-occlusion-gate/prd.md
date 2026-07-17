# R2：ReID 数据质量门与遮挡冻结

## Goal

把 tracking 可保留帧与 ReID 可训练帧分开，自动拒绝 bad bbox、多人框、严重遮挡、碎片 mask 和场外误检。

## Requirements

- 样本分类：`clean/partial_occlusion/heavy_occlusion/multi_person/bad_bbox/bad_mask/non_player`。
- 使用 bbox overlap、court region、SAM score、mask 连通性、pose 可见度、尺寸突变和历史 appearance 做质量特征。
- `heavy_occlusion/multi_person/bad_bbox/non_player` 禁止进入训练和 prototype 更新。
- 遮挡区间保留运动轨迹，appearance 状态冻结到最近 clean frame。
- 生成逐张审核页面和区间级 QA 记录。

## Acceptance Criteria

- [ ] #01–#05 类型样本均能进入正确拒绝类别或 uncertain。
- [ ] 人工审核 ≥100 张，危险污染漏放率低于 2%。
- [ ] clean 样本误删率有统计，不因过滤导致 track 坐标断裂。
- [ ] 输出可直接供训练读取的 clean manifest。

## Non-Goals

- 不尝试用 SAM 修复已串人的 tracklet 身份。
