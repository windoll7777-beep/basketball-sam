# CBA 720P 单转播机位生产级球员追踪路线

## Goal

在仅有 CBA 1280×720 转播视频、单个移动机位、允许离线处理的约束下，建立一条可量化、可人工复核、许可证可商用的球员追踪路线。

本周期的 V1 产品定义为：

- 在连续转播镜头内，稳定检测并追踪场上球员，输出匿名但连续的 `track_id`。
- 输出可供后续实验使用的 bbox、球队属性、球场二维坐标和置信度。
- 遇到切镜、完全遮挡或身份不确定时显式断开或进入人工复核，不伪造连续身份。
- 先做离线批处理；实时处理、整场自动实名和球/动作识别不作为本周期目标。

## Success Definition

“生产级”不等于零错误，而是同时满足：

1. 在代表性 CBA 视频上有可复现的 HOTA、DetA、AssA、IDF1、IDsw、precision、recall。
2. 所有关键错误都有可视化和可追溯记录；不确定关联可以进入 QA 队列。
3. 至少完成一次整场 dry-run，并记录人工修正耗时。
4. 核心运行路径不依赖许可证不明、非商业数据或未经评估的 AGPL/GPL 组件。
5. 新模型或新规则只有在固定评测集上通过 promotion gate 才能进入稳定路径。

## Workstreams

### A. 评测基线收口

复用现有子任务 `07-03-hota-eval-gt300`。完成 3 个现成短片段的 GT 修正、TrackEval 自测和当前 OccluBoost baseline。

### B. 体育专用 Tracker 低成本 A/B

固定检测结果，比较 OccluBoost、OC-SORT、MixSort、Deep-EIoU。只比较关联层，禁止同时更换检测器或测试片段。

### C. 转播切镜与 Tracklet 契约

先检测 shot boundary，再让 tracker 在每个连续镜头内运行。定义 `shots.jsonl`、`detections.jsonl`、`tracklets.jsonl` 的稳定契约。

### D. 离线全局关联与人工质检

使用时间、球队、球场位置、速度和外观 embedding 做离线 tracklet 关联；强制输出置信度、拒绝原因和人工复核队列。

### E. 跨比赛生产验收与许可证收口

扩展到跨比赛、跨场馆、跨球队的固定验证集，做整场 dry-run、运行成本测量、故障恢复、测试和许可证清单。

### Parallel. Build vs Buy

只做公开资料核验和供应商问题清单，不代表用户联系外部公司。确认是否存在可直接接收既有 CBA 720P 转播流的商业服务，而不是必须安装场馆多机位硬件的系统。

## Requirements

### Product Scope

- R1. V1 仅承诺连续镜头内匿名球员追踪；跨切镜统一身份属于离线关联和 QA 范围。
- R2. 实名身份必须来自名单/换人信息/人工确认等额外证据，禁止把模糊号码 OCR 当作主要身份来源。
- R3. Kali 球场映射作为软特征和分析输出，不作为单独决定身份的硬规则。
- R4. pose 保留给动作分析，不再作为身份 ReID 主特征。

### Evaluation Discipline

- R5. 所有 tracker 使用同一视频、同一帧范围、同一检测缓存和同一 GT。
- R6. GT 与候选输出严格分离；禁止为了改善指标修改 GT。
- R7. 第一轮使用现有 3 个短片段做筛选；入选方案再扩展到至少 3 场比赛、12 个短片段。
- R8. 每次实验必须记录代码 commit、模型/权重来源、参数、随机种子、运行环境、耗时和显存。
- R9. 学术指标之外必须记录 `IDsw / player-minute` 和人工修正时间。

### Promotion Gates

- R10. Tracker 进入下一阶段需满足以下任一条件，且 recall 下降不超过 2 个百分点：
  - AssA 或 IDF1 相对 baseline 提升至少 3 个百分点；或
  - IDsw 相对 baseline 降低至少 25%，且 HOTA 下降不超过 1 个百分点。
- R11. 若所有候选都未过 gate，保留当前 baseline，停止继续接入 tracker，转向 shot/tracklet/QA。
- R12. 离线关联进入稳定路径需在 held-out 片段上使 IDsw 降低至少 30%或 IDF1 提升至少 3 个百分点，并且不产生跨队硬冲突。
- R13. 无法可靠判断的关联必须标 `uncertain`，不得强制合并。

### Engineering and Commercial Constraints

- R14. 本机负责代码和提交；198 只运行 GPU/视频任务，所有重活强制 `taskset -c 0-3 nice -n 10`。
- R15. 数据、GT、视频、权重和大产物不入 Git；脚本、轻量配置、指标 JSON 和结论可入 Git。
- R16. 新稳定脚本不得硬编码 `/Users/...`、`/home/...`、`/root/...`；路径走 env 或 argparse。
- R17. 任何候选进入商用核心前必须确认代码、权重、训练数据三层许可证。
- R18. SportsMOT 只用于研究比较；未经额外授权，不用于商业模型训练。
- R19. BoxMOT/AGPL 与 SoccerNet/GPL 只可在许可证评估后决定是否保留；不能默认为闭源商用可用。

## Agent Execution Rules

- 每次只启动一个实现子任务；`Build vs Buy` 研究可并行。
- 低成本代理先读父任务 `prd.md`、`design.md`、`implement.md`、`agent-handoff.md`，再读自己的任务文件。
- 代理不得自行扩展到新检测器、球追踪、动作识别、号码 OCR、前端重写或实时化。
- 安装/环境问题超过 2 小时仍未解决时，记录 blocker 并跳过候选，不允许无限修环境。
- 同一候选连续 3 次调参仍未过 gate 时停止，提交负结果。
- 完成必须有命令、日志、指标或产物证据；“看起来更好”不是验收证据。

## Acceptance Criteria

- [ ] A 阶段输出可信的 baseline 指标和 GT 质量说明。
- [ ] B 阶段输出同口径 tracker 对比表、候选许可证状态和明确 winner/no-winner 结论。
- [ ] C 阶段输出可测试的 shot/tracklet 数据契约，并证明切镜不会错误延续在线 ID。
- [ ] D 阶段输出离线关联、uncertainty/QA 队列和 held-out 指标。
- [ ] E 阶段完成跨比赛验证集、至少一次整场 dry-run、人工修正耗时和运行成本报告。
- [ ] 输出商用依赖清单：代码、权重、数据分别为 green/yellow/red。
- [ ] 输出最终 Go / Conditional Go / No-Go 决策及下一周期建议。

## Non-Goals

- 本周期不追求实时推理。
- 本周期不承诺跨切镜完全自动实名。
- 本周期不重启号码 OCR、pose ReID、简单颜色修 ID 或 SAM mask 大规模探索。
- 本周期不训练球检测、动作识别或战术模型。
- 本周期不代表用户联系、采购或签署商业供应商服务。

