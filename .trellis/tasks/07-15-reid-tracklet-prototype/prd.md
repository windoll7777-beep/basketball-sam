# R5：Tracklet 多帧 Prototype 融合

## Goal

用每条 tracklet 的多个清晰帧形成稳定身份 prototype，避免单帧模糊、遮挡或姿态导致错误关联。

## Requirements

- 每条 tracklet 按质量、可见度、姿态差异选 5–20 帧；去除连续重复帧。
- 比较 mean、quality-weighted mean、medoid 和 top-k consensus。
- global 与 part embeddings 分别聚合；号码和属性单独投票。
- 遮挡期间 prototype 冻结，不吸收 uncertain appearance。

## Acceptance Criteria

- [ ] 输出 deterministic tracklet prototype 与所用帧清单。
- [ ] 多帧方案在固定 GT 上优于最佳单帧方案。
- [ ] 单个污染帧不能明显拖动 prototype。
- [ ] 可解释每次相似度由哪些帧和部位贡献。

## Non-Goals

- 不跨 tracklet 自动生成 same-ID 训练标签。
