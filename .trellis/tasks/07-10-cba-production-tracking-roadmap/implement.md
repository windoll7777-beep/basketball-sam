# Execution Plan

## Cycle Budget

- 预计：10–15 个低成本代理工作日。
- GPU：2–4 个 198 执行日，按候选安装和视频长度浮动。
- 人工：2–4 小时用于 GT/整场 QA 抽检；身份真值不能完全交给文本代理。
- 并发：实现任务串行；Build vs Buy 研究可与 A/B 并行。

## Phase 0 — Freeze Context（0.5 天）

1. 确认分支 `feat/rfdetr-bytetrack`、工作区干净。
2. 记录 baseline commit、视频/权重/检测文件 checksum。
3. 将所有新运行输出放到 `/tmp/cba_tracking_cycle/`，不得覆盖旧产物。
4. 不升级 198 的 torch/boxmot/ultralytics 主环境。

Gate：上下文、输入路径和 checksum 落入 A 阶段报告。

## Phase A — Finish Baseline（1–2 天 + 人工校对）

执行 `07-03-hota-eval-gt300/implement.md`：

1. 跑 `annot_helper.py` self-check。
2. 审核现有 clip1/2/3 视频和 tracks window。
3. 用预标注修正 GT；GT 留在 `/tmp` 或个人数据目录，不入 Git。
4. 假 GT 自测必须得到近似满分、IDsw=0。
5. 跑当前 OccluBoost baseline，输出逐 clip 与 combined metrics。
6. 形成错误分类和 10–20 个代表性失败帧索引。

Gate：baseline 指标可复现，GT 审核通过。否则不得进入 B。

## Phase B — Tracker Screening（2–3 天）

执行 `07-10-sports-tracker-ab/implement.md`：

1. 先生成固定 `detections.jsonl` 并校验记录数/checksum。
2. 运行 OccluBoost 与 OC-SORT。
3. 低成本接入 MixSort；依赖问题超过 2 小时则记录 blocker。
4. Deep-EIoU 仅研究 A/B；许可证不明，不进入商用核心。
5. 同口径计算指标、速度、显存和错误类型。
6. 按 promotion gate 选择 winner；允许结论为“无候选胜出”。

Gate：有 winner 才把其适配层带入 C；无 winner 则 C 使用当前 baseline。

## Phase C — Shot + Tracklet Boundary（2 天）

执行 `07-10-shot-tracklet-contract/implement.md`：

1. 用成熟轻量场景切分工具做 baseline，避免从零训练切镜模型。
2. 人工标 2–3 段视频中的切点作为小型真值。
3. 输出 `shots.jsonl`，允许 ±2 帧容差。
4. 每个 shot 独立重置 tracker，输出 `tracklets.jsonl`。
5. 对数据契约写 round-trip 和边界测试。

Gate：切镜不得继续沿用旧在线 ID；cut detection 达到任务验收标准。

## Phase D — Offline Association + QA（3–5 天）

执行 `07-10-offline-global-association/implement.md`：

1. 先实现 hard constraints 和简单代价匹配。
2. 加球队、Kali 球场坐标、速度和清晰帧 embedding。
3. 输出 `accepted/rejected/uncertain` 及关联原因。
4. 建最小 QA 页面/命令：合并、拆分、改 global ID、回放相关帧。
5. 做 feature ablation；不允许只报告最佳组合。

Gate：held-out 达到 promotion gate；否则只交付 per-shot tracklets + QA。

## Phase E — Production Validation（3 天 + 1 场整场运行）

执行 `07-10-production-validation-licensing/implement.md`：

1. 构建跨比赛验证集，固定 train/tune/test 列表。
2. 跑至少 3 场比赛的短片段验证。
3. 跑 1 场整场 pilot，记录耗时、显存、失败恢复和人工修正时间。
4. 把通过 gate 的代码从 experiments 收敛到 consumers；补测试与文档。
5. 输出代码/权重/数据三层许可证 BOM。
6. 给出 Go / Conditional Go / No-Go。

## Parallel — Build vs Buy（1 个研究代理日）

执行 `07-10-build-vs-buy-assessment/implement.md`。只做公开资料和询价问题模板，不代表用户联系供应商。

## Stop Conditions

- GT 未完成或不可信：停止所有 tracker 排名。
- 候选安装超过 2 小时：记录并跳过。
- 同一候选 3 次调参仍未过 gate：停止。
- 候选依赖非商业数据/许可证不明：可以完成研究指标，但不得进入商用核心。
- 整场人工修正成本未下降：不得宣称生产可用。

