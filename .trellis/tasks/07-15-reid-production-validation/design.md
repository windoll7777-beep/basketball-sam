# Design

## 验收边界

R9 只回答一个问题：R8.1 的保守 appearance 证据在更长片段和新比赛上，
是否能稳定改善身份接续，且不制造新的 false merge。R9 不改生产默认，直到
质量 gate、跨比赛 gate 和许可证 gate 同时通过。

整场比赛的运行恢复与消费者交付由 E2 任务负责；R9 只生成可被 E2 复用的
固定验证 manifest、评测脚本、GT 和结果包。

## 冻结数据集

### Game A：历史 500 帧回归输入

- 权威输入：
  `/home/d0ng/basketball-artifacts/production-chain-500-nms07-interp2-20260714-141758/input-500.mp4`
- 500 帧，1280x720，25 fps；当前 shot 文件把 25--488 标为一个连续 live
  shot，共 464 个 live frames。
- 这份编码按自身 SHA-256 固定。虽然 shot 边界和画面提示它与现有 CBA3
  资产有关，当前解码帧签名与 `input_video/cba_test3.mp4` 不相同；除非后续
  provenance 检查证明，否则不把二者写成同一逐帧输入。
- 此场只作历史回归和长连续片段验证，不参与阈值选择。

### Game B/C：跨比赛 held-out

- Game B：`/home/d0ng/basketball-sam/input_video/cba_test1.mov`，1280x720，
  约 25.02 fps，957 帧。
- Game C：`/home/d0ng/basketball-sam/input_video/testing.mp4`，848x478，
  50 fps，698 帧，且是不同联赛/转播域。
- 每场在不读取身份 GT 的前提下先审核 cut/live 状态，再固定至少 300 个
  可评测 live frames。若没有单段 300 帧 live shot，可由多个 shot 组成，
  但每个 shot 内连续、cut 处重置 ID。
- Game A/B/C 合计至少 1,000 个可评测 live frames。R9 manifest 固定每个
  shot 的源帧范围、fps、尺寸、文件 SHA-256 和边界解码帧 SHA-256。

R8/R8.1 已在 CBA3 相关素材上做过选择，因此 Game A 是 regression，Game
B/C 才是 R9 参数冻结后的 promotion set。这里的 held-out 指“不允许 R9
看指标调参”，不是声称素材从未被项目看过：`cba_test1.mov` 历史上用于
detector/tracker 研究，`testing.mp4` 才是更强的新比赛/新分辨率/fps 检验。
所有参数、权重、候选规则和随机种子必须在打开 Game B/C 的 GT 指标前锁定，
并分别报告两场结果，不能用 macro 掩盖 Game C 回归。

## 帧坐标与时间

- 原始 `frame_idx` 是唯一评测坐标，不对 50 fps 视频丢帧或转成 25 fps。
- 时间间隔统一由 `delta_frames / source_fps` 计算；tracker 的 frame-rate
  参数读取各视频 fps。
- 导出的 clip 可重新编码供审核，但 GT 和预测必须保留 `source_frame_idx`
  与 `clip_frame_idx` 的显式映射。
- 不允许只凭文件名、数字帧号或视觉相似度把两个视频的轨迹/GT 互相连接。

## A/B 与不可变输入

- A：当前 motion/team/court conservative association，appearance 关闭。
- B：相同 detections、tracklets、shot、team、court、motion、阈值、margin
  和 reciprocal-best 规则，仅启用 R8.1 A3 appearance。
- R8.1 的可靠 prototype eligibility、质量 gate、checkpoint 和权重全部冻结；
  缺 appearance 时 B 必须逐边回退为 A。
- A/B 都不得跨 team、跨 shot 或绕过 overlap/time-order/velocity 硬约束。
- 原始 detections 和 tracklets 只读；A/B 结果、QA 队列和 overlay 写到独立目录。

## GT 与人工审核

GT 分为两层，避免 tracker 预填结果自我评测：

1. **Tracking GT**：用冻结 detections/tracks 预填框，人工校正漏框、错框和
   `obj_id`；预填结果不是 GT，最终文件必须记录 reviewer、版本和 checksum。
2. **Association-event GT**：固定候选池后，分层抽取至少 100 个候选接续与
   100 个候选拒绝。人工只看证据帧/短视频并标记
   `same/different/uncertain`，不展示 A/B 最终决定。

候选池覆盖同队 hard negative、遮挡、多人框、短断档、长断档、边界进出和
两种 fps。抽样 seed 和 strata 在审核前写入 manifest。旧 CBA3 benchmark 的
189 次人工 review 可作回归证据，但其中有效 same/different 数不足，不能替代
R9 的 100+100 审核。

## 指标与决策

每个 clip/game 独立报告：HOTA、AssA、IDF1、IDsw、IDsw/player-minute、
pair precision/recall/F1、false merge、missed merge、uncertain 数、coverage
和 QA 秒/项。跨 clip 的 combined 指标单列为 diagnostic，绝不用于 promotion。

Promotion 必须同时满足：

- held-out pair precision 不下降，false merge 不增加，跨队硬冲突为零；
- 相比冻结 A，Game B/C 的无权重 per-game macro pair F1 或 IDF1 至少
  +3 pp；或者按人工标注 player-minutes 汇总的 IDsw rate 至少下降 20%；
- Game B/C 每场都必须保持 pair precision 不下降、false merge 不增加；
- tracking recall 不因 association 下降超过 2 pp；
- 三次完整确定性重跑中关键 JSONL/指标输出一致；
- 代码、checkpoint、初始化权重和训练数据许可证均允许目标使用。

任一质量 gate 失败为 `No-Go`；指标通过但许可证或交付条件未清为
`Conditional Go`；只有全部通过才为 `Go`。R8.1 当前低于 promotion gate，
因此 R9 的默认起点仍是 A。

## 产物与恢复

远端根目录使用独立的 commit/checksum 命名空间，例如
`/home/d0ng/basketball-artifacts/reid-production-r9/<git-sha>/`。每个阶段先写
临时输出，校验完成后再写 `stage.done`；manifest 记录命令、环境、输入/输出
checksum、wall time、GPU time、VRAM、磁盘和失败原因。中断后从最后一个
完整 stage 恢复，不覆盖上一版。

198 上 GPU 任务串行运行。任何 CPU 计算限制在 0--3 核、`nice 10`，数值库
线程数固定为 1；不重启或修改 EasyTier。大视频/embeddings 留在 artifact
目录，Git 只保存代码、配置、manifest 模板、指标和研究结论。

## 交付与回滚

- 本机交付：manifest、指标表、before/after overlay、错误接续页、运行说明、
  许可证清单和最终决策。
- Hermes 飞书只接收同一 checksum 的交付包；没有可用连接器或外部写入授权
  时先生成本机包并明确记录该验收项 blocked，不能伪称已发送。
- 回滚只需关闭 opt-in appearance 并继续使用 A；不得删除 GT、旧 artifact
  或失败证据。
