# SAM 辅助 ReID 数据集与 100 帧 Smoke

## Goal

复用现有球员检测与短轨，用检测框提示 SAM 生成高质量球员 mask 和 masked RGB crops，建立可审计的篮球 ReID 训练数据流水线；先跑 100 帧 smoke，人工看清数据质量后再扩量。

## Requirements

- 输入复用现有视频、shot 边界、球员 detections/tracklets；不得重新训练检测器或 SAM。
- 选一个人员密集且含遮挡的连续 live shot，导出连续 100 帧；固定随机种子和输入 manifest，保证可重跑。
- 每个有效检测框作为 SAM box prompt，输出二值 mask、透明背景预览、masked RGB crop 和原始 bbox crop。
- 伪身份正样本只来自同一保守短轨内的不同帧；禁止自动跨 tracklet、跨 shot 或跨长遮挡生成 same-ID 标签。
- 同帧不同球员必须是 negative；优先生成同队、相似球衣、相邻位置 hard negatives。
- 每条样本记录：`frame_idx`、`shot_id`、`source_tracklet_id`、`sam_object_id`、bbox、mask area、crop size、visibility/quality、文件路径和 positive group key。
- 丢弃过小、严重截断、空 mask、mask 越界和明显多人粘连样本；阈值写入 manifest，不藏在代码默认值中。
- 输出 pair/triplet 索引，但不在本任务训练 ReID；先用数据审计证明标签没有明显泄漏。
- 生成 contact sheet：原帧、bbox crop、masked crop 三列，优先展示低质量、遮挡和 hard-negative 样本。
- 流水线放在现有 `courtstate/experiments/hota_eval/` 实验层，复用已安装依赖；Supervision 仅用于数据结构、裁剪、可视化或导出，不作为身份标签来源。
- 留一个可直接运行的自检：检查文件存在、mask 非空、group 内无同帧多人、negative 无同 ID、manifest 可确定性复现。

## Acceptance Criteria

- [ ] 100 帧 smoke 完成，输出目录包含 manifest、masks、bbox crops、masked crops、pair/triplet 索引和 contact sheet。
- [ ] manifest schema 有版本、输入路径、输入 checksum、参数、随机种子、生成时间和样本统计。
- [ ] 每个 positive group 同一帧最多一个球员；发现冲突时自检非零退出。
- [ ] 所有同帧不同球员 pair 标为 negative，且至少包含 50 个同队 hard-negative pairs。
- [ ] 100% manifest 样本文件存在、mask 非空且尺寸与来源帧/bbox 一致。
- [ ] 输出质量统计：检测数、SAM 成功率、过滤原因、有效 crops、positive groups、positive pairs、hard negatives。
- [ ] 人工检查 contact sheet 中至少 50 个样本，记录 pass/fail 原因；明显多人粘连和背景泄漏率均低于 5%。
- [ ] 对 generic OSNet 与 sports OSNet 各跑一次 masked/unmasked 检索对比；只报告指标，不据此自动扩量。
- [ ] 给出明确 go/no-go：通过才扩到 500 帧；不通过则列出 mask prompt、质量过滤或采样需修的唯一主因。

## Deliverables

- `sam_reid_dataset.py`：生成 mask、crops 和 manifest。
- `validate_sam_reid_dataset.py`：无训练依赖的数据一致性自检。
- `sam_reid_retrieval_eval.py`：masked/unmasked 现有 ReID 权重对比。
- 100 帧 smoke 产物与 contact sheet；大文件保存在远端产物目录，不提交 Git。

## Non-Goals

- 不微调 SAM，不新增检测器，不做端到端 tracker 重写。
- 不把 SAM mask、短轨 ID 或 Supervision tracker ID 当作跨断档真实身份。
- 不在没有人工 cross-tracklet links 前训练跨 shot ReID。
- 不做球衣号码 OCR；号码可作为未来人工辅助证据，不作为本任务标签。

## Notes

- 首轮上限固定 100 帧。先看数据，再决定是否扩量，避免生成大量错误身份伪标签。
