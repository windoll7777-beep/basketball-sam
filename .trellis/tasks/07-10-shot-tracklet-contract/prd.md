# 阶段 C：转播切镜与 Tracklet 数据契约

## Goal

让 tracker 只在连续转播镜头内维护 ID，切镜后强制重置；产出稳定的 shot、detection 和 tracklet 数据契约，为离线全局关联提供可靠输入。

## Requirements

- 先评估成熟轻量 scene detection 工具，不从零训练切镜模型。
- 人工标注 2–3 段代表性视频的 hard cut、fade、replay transition 作为 cut GT。
- 切点允许 ±2 帧容差。
- 每个 `shot_id` 内 tracker ID 独立；切镜后不得延续旧 online ID。
- 输出 `shots.jsonl`、`tracklets.jsonl` 和 manifest。
- live/replay 分类初期允许 unknown；boundary 不能依赖分类成功。
- 所有数据契约有版本号、round-trip 测试和异常输入测试。

## Acceptance Criteria

- [ ] cut precision 和 recall 均不低于 0.95（±2 帧容差）或明确记录未通过原因。
- [ ] false cut 不得把正常 2 秒以上连续回合大量切碎；报告平均 shot 长度和短 shot 数量。
- [ ] 切镜后 online ID 必定重置。
- [ ] tracklet contract 保留原始 bbox/score/frame/shot 映射。
- [ ] 同一输入重复运行字节级或语义级一致。
- [ ] 单元测试覆盖首帧、末帧、相邻 cuts、fade 和空检测 shot。

## Non-Goals

- 不在本任务跨 shot 合并身份。
- 不做实名、OCR、动作或球追踪。
- 不要求准确区分每种节目包装/回放类型。

