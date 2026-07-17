# 已确认轨迹两帧缺口插值

## Goal

为已经确认属于同一 ID 的轨迹内部 1–2 帧缺口补充可审计 bbox，改善遮挡期间 overlay 连续性。

## Requirements

- 仅插值同一分段内部、前后均有真实观测的缺口。
- `MAX_INTERPOLATE_GAP` 控制最多补几帧，默认 0 保持旧行为；本次运行设为 2。
- bbox 使用线性插值，score 使用前后端点较小值。
- 合成记录标记 `interpolated=true`，并记录前后 `tracklet_id`。
- 不补轨迹首尾，不创建新 ID，不让插值帧帮助短轨通过 `MIN_LEN`。

## Acceptance Criteria

- [x] self-check 覆盖两帧插值、超过阈值不插值、默认关闭。
- [x] 原始 625 行全部保留且字段不变。
- [x] 新增 `f61–62 / ID2` 两行，均带 `interpolated=true`，bbox 合法且帧号无重复。
- [x] player ID 数保持 11，不产生同帧同 ID 冲突。
- [x] 新 overlay 在 `f60–63` 连续，无明显跳框。

## Notes

- 诊断：高置信真实漏轨主要为 1–2 帧；降低 tracker 阈值会放大重复候选和裁判误检。
- 输出：`/home/d0ng/basketball-artifacts/production-chain-100-nms07-20260714-131615/tracks_production_interpolated.jsonl`。
- 500 帧验证：插值 7 行且行为正确；最终 33 IDs。发现 11 条轨迹最大内部断档超过 12 帧，`id12/id18/id24` 密度低于 0.2。下一步应按时间 gap 切段，再做短轨过滤；不应扩大插值阈值。
