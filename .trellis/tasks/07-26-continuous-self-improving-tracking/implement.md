# Execution Plan

## 0. 总体策略

本任务作为新的总路线。旧任务不立即删除：先标记为 `keep / absorb / stop`，复用其代码和证据，避免重复实验。任何实现都必须从 Phase 0 开始，不能跳过 GT 直接训练。

目标交付顺序：

```text
可信评测 -> 轨迹不污染 -> 连续位置状态 -> 身份恢复
-> 全局离线回填 -> 受控自训练 -> 多场/整季扩展
```

## Phase 0 — 路线收敛和基线冻结（1–2 天）

### 工作

1. 冻结当前 motion-only baseline、代码 commit、权重、输入视频和检测 checksum；
2. 整理旧任务：
   - Keep：shot contract、检测缓存、court coordinates、QA、license/production validation；
   - Absorb：box GT、identity benchmark、evidence fusion、number anchor；
   - Stop：通用 ReID 扩张、无 GT 的 tracker sweep、全视频 SAM、GTA/长丢失强恢复；
3. 建统一 error ledger：lost、ghost、duplicate、within-track drift、wrong merge、missed merge、court error；
4. 固定实验目录、报告 schema、模型/数据版本和远程安全策略；
5. 修复并验证 198 GPU 驱动/NVML 后，才能安排 GPU 任务；不以重启 EasyTier 作为处理手段。

### 交付物

- `baseline_manifest.json`；
- 旧任务处置表；
- baseline 指标与已知失败案例索引；
- 远程运行 runbook。

### Gate

- 同一输入可重复得到同一 baseline；
- 旧任务不再并行追逐冲突方向；
- GPU/网络/产物路径完成安全检查。

## Phase 1 — Gold-0 密集真值（3–7 天，含人工）

### 工作

1. 完成现有 box-GT 工具的正式包、replay、导出和校验；
2. 选当前 CBA 比赛 4 个连续高风险窗口：内线堆叠、交叉、快攻、出入画；
3. 选至少 2 个不同比赛/转播条件作为 held-out；
4. 预标注后人工修 bbox、global ID、team、role、visibility、occlusion、ghost、duplicate；
5. 对高风险窗口双审，建立 disagreement queue；
6. 导出 TrackEval GT、court-position GT 和 atom-boundary GT；
7. 生成数据卡：帧数、身份数、遮挡长度、分辨率、场馆、split 和 checksum。

### 交付物

- Gold-0 v1：600–1000 密集帧；
- 真实 baseline HOTA/AssA/IDF1/IDsw、位置误差和事件指标；
- 20–50 个标准 failure clips；
- 固定 train/tune/test manifest。

### Gate

- 假 GT self-test 接近满分；
- replay 后标注无变化；
- 高风险双审一致率 >=98%；
- test 比赛从此冻结。

## Phase 2 — Baseline 分解和根因量化（2–3 天）

### 工作

1. 在同一 detections 上分别测 detection、online tracking、atomization、association；
2. 统计错误从何处首次发生，禁止只看最终跳号；
3. 量化低分辨率、相机运动、遮挡时长、同队交叉对指标的影响；
4. 对现有 generic ReID、number anchor、masked ReID 做冻结集复测；
5. 决定下一阶段预算优先级。

### Gate

- 至少 80% 的主要 ID 错误可归因到明确事件类别；
- 得到 `within-track drift` 与 `post-loss reassociation` 的独立基线；
- 未通过冻结集的旧候选正式停止。

## Phase 3 — Track Atomization（5–8 天）

### 工作

1. 建立规则版 drift/ghost/duplicate detector；
2. 输出可疑边界及前后各 1–2 秒证据窗；
3. 把 whole tracklet 切成 track atoms；
4. 在 Gold-0 上训练/校准轻量边界分类器；
5. 接入 QA：一键确认/移动边界/恢复合并；
6. 重跑身份 benchmark，确保后续节点身份纯净。

### Gate

- 污染边界召回 >=90%；
- 轨迹召回下降 <=2pp；
- atom 内身份纯度达到 99% 目标；
- 未达到 gate 则不进入自训练。

## Phase 4 — 球场几何和短遮挡连续状态（5–8 天）

### 工作

1. 为每个 shot 估计/平滑 homography 和置信度；
2. 统一 footpoint 计算和球场合法区域；
3. 分离相机运动与人员运动；
4. 对短遮挡使用 Kalman/IMM 等低成本运动模型并输出 covariance；
5. 根据 Gold-0 遮挡分布标定 1 秒门限；
6. 超时转 unknown，不允许 tracker 无检测无限漂移；
7. 离线前后向平滑，区分 observed/predicted/backfilled。

### Gate

- 可见 GT 帧状态覆盖 >=98%；
- 短遮挡位置误差和恢复率优于当前 baseline；
- ghost/lost 不因预测窗口而恶化；
- 标定无效时能安全降级到 image-space。

## Phase 5 — 篮球时间序列身份模型（2–4 周，依赖 Gold-1）

### 数据扩展

1. 主动学习选出同队交叉、遮挡前后、背面、低清、号码可见/不可见窗口；
2. 扩展到 3–5 场、3000–5000 密集帧；
3. 构造 same/different/uncertain 对，重点采同队 hard negatives；
4. 清除任何包含 drift 的未切分样本。

### 模型迭代

1. V1：预训练 backbone + 多帧质量加权池化；
2. V2：身体分区和可见性；
3. V3：team/role/orientation/number 多任务头；
4. V4：8–16 帧 temporal attention + uncertainty；
5. 每版做严格 feature ablation，不允许堆功能后只报最佳结果。

### Gate

- 同队 hard-negative AUC/PR 和 calibrated precision 明显优于 generic ReID；
- 在固定 recall 下错误合并低于 0.5%；
- 接入关联后 IDF1/AssA 至少 +5pp 或 IDsw/player-minute -50%；
- 连续 3 次实质性模型迭代无提升则停止扩大模型，转向数据/几何/QA。

## Phase 6 — 多假设关联和离线全局回填（7–12 天）

### 工作

1. 建窗口级 top-K hypothesis manager；
2. 加入运动、court、temporal identity、team/role、number、quality 的校准分数；
3. 硬约束先过滤非法边，再做 min-cost flow/factor graph/beam search；
4. 输出 accepted/rejected/uncertain 与完整 evidence trace；
5. 全场前后向回填短断裂，长出画保持 unknown；
6. QA 支持合并、拆分、改身份并局部重算。

### Gate

- 达到离线 MVP 全部指标；
- 不出现同一身份同帧双占；
- 号码锚点不得引入已知冲突；
- 人工修正时间下降 >=50%。

## Phase 7 — 自训练飞轮 v1（2–3 周）

### 工作

1. 建数据仓库和 label provenance；
2. 实现 gold/reviewed/consensus/raw 四级权限；
3. 实现多证据 pseudo-label gate；
4. 构建 active-learning queue 和样本去重；
5. 训练第一轮 teacher-student；
6. 建模型 registry、模型卡、指标面板、promotion/rollback 命令；
7. 做至少 3 轮受控循环，观察提升是否持续而非偶然。

### Gate

- 每轮只能在冻结 test 上晋升；
- 高置信伪标签人工抽检错误率低于预设阈值；
- 最差比赛/场馆分组不得退化；
- 未通过即回滚，且错误样本进入下一轮 active-learning queue。

## Phase 8 — 多场与整季 Pilot（1–3 周）

### 工作

1. 跑至少 5 场完整比赛，覆盖不同球队、场馆、分辨率和镜头风格；
2. 测速度、GPU 时长、缓存复用、断点恢复、磁盘和人工分钟/比赛；
3. 对漂移分组触发定向主动学习，而不是全量重标；
4. 只有离线准确率稳定后，才蒸馏轻量模型和优化实时路径；
5. 输出 Go / Conditional Go / No-Go 和剩余人工流程。

### Gate

- 整场无灾难性身份污染；
- 准确率和人工成本达到 PRD；
- 单场失败不影响其他场次，能从 checkpoint 恢复；
- 赛季成本可估算、可控制。

## 里程碑与预期

| 里程碑 | 预计时间 | 可证明的结果 |
|---|---:|---|
| M0 基准可信 | 1–2 周 | 知道错误到底发生在哪一层 |
| M1 轨迹不污染 | 2–3 周 | 漂移会被切断，不再把错误拖完整段 |
| M2 离线连续 MVP | 4–8 周 | 可见/短遮挡连续，跨断裂可解释恢复 |
| M3 自训练 v1 | 8–12 周 | 新比赛产生的数据能受控提升模型 |
| M4 多场 pilot | 10–16 周 | 得到赛季规模成本和可靠性结论 |

时间是工程估算，最关键变量是 Gold 数据完成速度与 198 GPU 可用性；不能用缩短标注换取虚假的确定性。

## 算力调度原则

- 198 CPU 默认 2–4 workers，动态看 load/RAM，禁止一次开高并发视频解码；
- GPU 任务串行排队，可并行的工作放到本地代码/标注/报告；
- 每个长任务每 5–10 分钟写 checkpoint/status；
- GPU 故障时停止 GPU 队列，不用 CPU 强行顶重模型；
- EasyTier 正常时不重启，网络抖动先暂停新任务并验证已有进程/产物。

## 立即开始后的前 10 个动作

1. 按用户已确认的“能识别就连接、不能识别不乱编、允许离线回填”定义冻结输出契约；
2. 把旧任务做 keep/absorb/stop 状态表；
3. 提交当前未提交的号码锚点和 box-GT 工具，建立干净基线；
4. 冻结 baseline manifest；
5. 确认 198 GPU/NVML 正常；
6. 用现有工具完成第一个 100–150 帧密集窗口；
7. 跑 GT self-test 和 replay；
8. 在真实 GT 上输出第一份分层错误账本；
9. 实现规则版 atom boundary detector；
10. 用 20 个最难事件检查“先切污染再关联”是否成立。

### 执行状态（2026-07-26）

- Phase 0 已完成：输出契约、旧任务分流、未提交工作收敛、baseline 冻结；
- 第 5 项的旧 NVML mismatch 据用户确认已恢复，GPU 可充分使用；但本轮 Mac 到
  `192.168.22.198` 的路由缺失，目标错误走 `172.20.10.1/en0`，SSH 在到达主机前
  超时。尚未完成 live `nvidia-smi`/CUDA 复验，也没有启动远端任务或重启 EasyTier；
- Phase 1 第一个 f300–420 窗口已完成第一轮视觉审核：accepted-v3 为
  71/121 reviewed、50/121 unreviewed，本地和 bb198 replay 哈希一致；
- 已确认 106 个 `not_target` 删除、43 个短遮挡漏框补录和 3 组身份合并/属性修正；
- 错把两个重叠球员当重复框的 pass1/pass2 已显式拒绝，不进入训练或评测；
- 第 8 项只在 71 个 reviewed frames 上生成诊断，不把部分 Gold 冒充全窗口 GT；
- 当前先处理剩余 50 帧的重遮挡 pair。输出仍是 box + global ID，mask 仅作为这些
  小窗的分离证据，不启动全视频 SAM；
- 双向 LK 光流 + detection 独立门控已验证：26 段缺口中严格安全建议为 0，说明
  普通运动传播已经到边界，不能再用插值强补；
- 已在 bb198 CPU 2–3 核单线程对 f334、f338 做两次有界 SAM2 单帧分离探针：
  前景人物 mask 尚可，但被遮挡人物出现碎裂、串人和外泄，0 帧可晋升；不扩大到
  剩余 50 帧，不把模型分数当成人工真值；
- window 1 冻结为 71 帧 partial Gold，剩余不可观测帧保留 unreviewed，下一步换取
  第二个更有信息量的连续窗口，继续扩充 Gold-0，而不是在同一不可分像素上反复调参；
- window 2 已选择 f150–270 并完成 evidence-v2：41/121 reviewed、80 unreviewed，
  本地/远端 replay 哈希一致；两窗累计 112/242 reviewed；
- window 2 首次确认 raw tracklet `0:7` 的真实 within-track drift：f150–169 是白衣
  gid 23，丢失后 f180 起恢复到蓝衣 gid 12；另确认 `0:13` 的晚段也需切 atom；
- 第二窗光流审计 39 个候选仅接受 32 个，明确拒绝 7 个错人/同候选双身份结果；
- 第 9 项已完成首个 gap-local smoke：14 条人工 atom ledger（2 个污染边界、12 个
  同人缺口）中，规则 detector 找全 2 个污染边界且未误报；但这是同窗小样本，不能
  晋升或改变生产默认；
- gap detector 的 0.55 score / 0.38 appearance 阈值已冻结，window 3 先盲跑再开 Gold
  做 held-out 检验；同时另建连续无缺口 drift detector，补齐当前规则明确未覆盖的事件；
- window 3 已完成 gap held-out：30 same、0 different、1 uncertain；冻结规则的 2 个
  候选均为 FP。因本窗没有正例，recall 未定义，不据此调阈值；
- f150–550 全扫补充确认 `0:38` f429→437 是第三个真实 gap 污染边界；6 个 gap
  候选中 3 true / 3 false，但连续 pair 的 FN 仍未知；
- 连续 detector v1 已实现并在 window 2 跑 744 个 split：召回 `0:24` 的白衣→深色
  3 号连续接力，但 1 TP / 7 FP，不能晋升。人工把 f226–231 保留 unknown；
- 跨窗口审计证明旧 identity 21 混入白衣球员、深色 3 号和深色 25 号，window 1/2
  身份层暂停进入训练或指标；框级证据保留，后续按 atom stable ranges 重放；
- reviewed boundary ledger 已确定性重放为 identity-unassigned atoms：三个 121 帧窗口
  分别得到 18/22/23 个稳定 atom；旧 `gid/team` 仅保留为 source provenance，全部
  `identity_eligible=false`，f226–231 的 6 个框保持 unknown；
- 三个 atom-safe 审核包已生成。页面只展示 `atom ...` 临时身份，并以 prefill +
  identities 数据指纹隔离 localStorage，旧页面 corrections 不会污染新身份审核；
- atom-safe 页面支持一次选择展开为整段逐框 relabel；若任一帧会造成同 gid 双占则
  整段拒绝，且批量改身份不会冒充逐帧 `reviewed`，避免把复核重新变成重复肉身工；
- 用户实测确认上述 Box-GT/atom-safe 页面作为日常边界复核入口仍然过于复杂。默认入口
  已收敛为盲审的一题一页：每侧最多 4 张放大连续 crop，只回答同人、不同人或看不清，
  支持键盘 1/2/3、自动续题、撤销上次和 JSONL 导出；高级页面仅保留给改框和工程排错；
- window 2 的 14 个 gap 边界和 8 个 continuous 边界已合并为 22 个第二审案例。公开页
  不含 raw track/frame ID、分数、首审标签和备注，私有 manifest 以 `review_id` 对账；
  整包由 tracklets、两份 ledger、所需原帧和上下文长度的内容 checksum 绑定；
- 用户已完成 22/22 第二审：16 `same_identity`、4 `different_identity`、2 `uncertain`，
  输入 binding、题目 ID 和顺序全部通过校验；与首审 18 项一致、4 项分歧。分歧暂按
  `uncertain` 断开且禁止进入 Gold，另生成只含 4 项的盲审裁决包；保守 ledger 将
  window 2 从 22 个 atom 更新为 25 个 atom，仍有 6 行 unknown transition；
- 四项盲审裁决已完成：3 项明确为 `different_identity`，1 项仍为 `uncertain`。最终
  22 项中 16 same、5 different、1 uncertain，21 项可作为边界 Gold，最后一项继续
  安全断开但不得进入训练；
- 最终 Gold 对冻结 detector 的复算推翻旧 continuous `1 TP / 7 FP`：该候选现为
  uncertain，不能算 TP，因此 continuous v1 为 0 confirmed TP / 7 FP / 1 uncertain；
  gap v1 在 14 个已复核事件中为 2 TP / 0 FP / 3 FN / 9 TN，已知正例 recall 40%。
  两个 detector 均保持 advisory-only，不进入生产，也不在 window 2 继续调阈值；
- 第 10 项已累计超过 20 个已审 gap/continuous 难事件，但 atom purity Gate 未通过；
  下一步是 GPU endpoint feature audit、新 window 4 盲测和身份层 supersede，不启动自训练；
- endpoint audit 输入已按最终 ledger 冻结：22 cases、122 个无标签 endpoint sample、85
  个唯一帧；其中 10 个主要错误（3 FN + 7 FP）、11 个 confirmed control、1 uncertain。
  `samples.jsonl` 不含 label/outcome，答案只保存在私有 ledger，整包重复构建字节一致；
- bb198 SSH 正常，但 GPU Gate 未通过：内核当前加载 535.309.01，用户态 NVML 和磁盘
  DKMS 已是 580.173.02，`nvidia-smi` 明确报 driver/library mismatch。设备仍被 WebKit
  使用，因此没有热卸载、重启、EasyTier 操作或 CPU fallback；GPU 特征任务尚未启动；
- 已复用 bb198 现成 KPR、YOLOv8m-pose、权重和专用 venv 设计 CUDA-only adapter；新增
  122 行无标签 pose 输入、batch=8、CPU threads=2 默认值和最小 CUDA tensor Gate。
  本地 evaluator 只在 embedding 回传后读取私有 ledger，只有 5 different 与 16 same
  完全分离且无缺失时才允许提出一个待冻结的 window 4 阈值，仍不改变生产身份；
- 无标签 samples、pose tracks、manifest、pose/KPR 脚本已同步到 bb198 隔离 staging，5 个
  文件逐一 SHA256 对账；私有 cases ledger 未上传。远端已存在同 checksum 的 121 帧，
  无需重复传图。GPU Gate 仍未通过，所以 pose/KPR 命令只冻结未执行。
- window 4 已在打开 detector 输出或人工答案前盲选冻结为 f740–860。选择器只使用
  observation bbox、observed team、raw-track gap 和 start/end churn；在 f551–912 的 242
  个 121 帧候选中按冻结字典序选出该窗，重复运行字节一致。选择报告明确记录
  `labels_used=false`、`review_opened=false`、`detector_outputs_opened=false`，下一步只能
  先盲跑冻结 gap/continuous detector，再建立独立人工 Gold；不能回到 window 2 调阈值。
- window 4 已使用 OpenCV JPEG quality 95 的冻结预处理完成 detector 盲跑，121 帧目录
  SHA256 为 `8983bdca82603d7fa53c4bc5397f56c455e53fd03f2eadb401d2626cd6ea35e7`；
  gap v1 在 38 个断裂中报 3 个候选，continuous v1 扫描 838 个连续切点并在抑制后报
  10 个候选，两者均无缺图，独立重复运行逐字节一致。当前仍只有 prediction，未打开
  Gold，不能报告 TP/FP/recall；
- 简化盲审器已增加显式 candidate-only 输入模式，可直接消费冻结 gap `events` 与
  continuous `candidates`，同时拒绝缺少 marker 的通用 event ledger。Window 4 已生成
  13 题三按钮匿名包，binding 为
  `d6148bb3dbb730845918fba77a445fc162922f9d43b14ac5f41aaa8fc8e8c86b`；页面 leak scan
  为空，重复构建字节一致。人工导出前不计算 detector 指标。
- 用户已完成 Window 4 的 13/13 单轮盲审：12 `same_identity`、0
  `different_identity`、1 `uncertain`，提交 SHA256 为
  `062fd18551b39f6a3a41c5dfcd567c15c9290fff056d3970c8e569bc57d7e59d`。确定性导入后
  gap 为 0 TP / 3 FP，continuous 为 0 TP / 9 FP / 1 excluded uncertain，合计可判
  candidate precision 0%。该结果只证明冻结规则在本窗的候选全部未获确认；由于
  non-candidate 未审，recall 仍未定义，单轮结果不冒充 Gold、不改变生产默认；
- Window 4 误报根因集中在不可靠的 observed-team/颜色变化：continuous 的 8 个
  team-flip 候选中 7 FP + 1 uncertain，6 个颜色候选中 5 FP + 1 uncertain；raw track
  `0:60` 单独贡献 5 个连续 FP，说明当前规则把同一球员在遮挡/光照/框串扰中的属性
  抖动反复当成换人。gap/continuous 颜色规则停止扩张，等待 GPU temporal endpoint
  feature 审计或改用完整轨迹完整性 Gold，不在 Window 4 回调阈值。
- 用户批准维护窗口后已对 bb198 做一次受控整机重启，未重启或修改 EasyTier。boot ID
  从 `46425436-ba98-4a7f-aea4-b6f95c19d8c7` 更新为
  `361fd9db-f236-42e7-ba23-c4b12cf15150`；NVIDIA 内核模块和 NVML 现均为
  `580.173.02`，`nvidia-smi` 与最小 CUDA tensor 均通过。原有 18 个容器全部恢复且无
  unhealthy，SSH、RustDesk 正常，IP 保持 `192.168.22.198`；重启前的 GPU
  driver/library mismatch 已闭环，不是 GPU 硬件故障。
- endpoint GPU 审计已在 bb198 的 `/home/d0ng/bb_venv` 完成：GPU 0、batch 8、CPU
  threads 2，并以 `taskset -c 0-2`/nice 10 限制 CPU。YOLO pose 覆盖 85/85 唯一帧、
  122/122 框，KPR 写出 122/122 embedding，target prompt 覆盖 122/122；没有安装新依赖、
  没有 CPU fallback。PyTorch 2.6+ 的 trusted-checkpoint 加载兼容只使用进程级
  `TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1`，且运行前已核对 KPR 权重 SHA256。
- 无标签 GPU 输出回传本地后才与私有 ledger 对账。初版 KPR pooled endpoint 距离在 21 个
  可评案例上的 rank AUC 为 0.725：5 个 different 的距离范围 0.134876–0.512907，16 个
  same 的范围 0.082473–0.292828；两个 different FN 分别为 0.134876、0.141956。该结论
  后续已被 final atom scope 审计 supersede，只保留为历史运行记录。初版报告状态为
  `development_signal_insufficient`，不产生 Window 4 threshold，不运行后续 SAM 或
  自训练，也不改变生产身份。
- 当前下一步从“继续换 endpoint 特征”转为建立 raw-track 全量完整性 Gold：除了 detector
  candidates，还要抽审/覆盖 non-candidate 边界，先得到真实漏检率、within-track drift
  recall 和错误首次发生层。只有这些 Gold 足以支撑训练/校准后，才进入篮球多帧时序身份
  模型；现阶段不能用伪标签放大未知错误。
- raw-track 完整性审核已先实现为两阶段流程，避免让人工逐一查看 Window 4 的 838 个
  连续 split：第一阶段对窗口内每条可判断 raw track 播放完整逐帧绿框序列，只回答
  `pure_track`、`impure_track` 或 `uncertain`；第二阶段只对 impure 轨迹二分定位具体换人
  边界并独立复核。第一阶段不读取 detector、score、team 或旧标签，因此能发现
  non-candidate 漏检，但单审 track 结论不能直接冒充 boundary Gold 或 recall。
- Window 4 完整性普查包已冻结：23 条活跃 raw track 中 19 条至少有 2 个观察并全部入包，
  4 条只有单帧、无法判断，保持 unknown；19 条覆盖 1133 个逐帧观察和 38 次可见断帧。
  公开页不含 track/frame ID、球队、detector 输出或分数，支持播放、暂停、拖动、逐帧和
  4/8/12 fps。binding 为
  `ec8f7a786c1f03db075cb43d07bfb516ef5f953d9b37eed689edcd9d795b2ebc`，两次独立构建
  整目录逐字节一致；下一步等待 owner 完成 19 条三按钮复核后确定 impure 定位队列。
- owner 已完成 19/19 whole-track 普查，提交 binding、ID 全集和顺序全部通过校验：16
  `pure_track`、2 `impure_track`、1 `uncertain`；18 条可判轨迹的 provisional purity 为
  88.89%。该结果先证明短帧对 candidate-only 审核没有完整表达整段身份变化，仍不直接
  计算 boundary recall 或进入训练。
- 两条 impure raw track 都各有一个冻结 continuous candidate，不是“完全无候选”的新
  漏检：上一轮短帧对分别被标成 `uncertain` 和 `same_identity`。已生成 label-informed
  定位裁决包，只含这 2 个冲突点、每侧 6 张放大连续帧；selection 明确
  `held_out_evaluation=false`。两次构建逐字节一致，binding 为
  `27e45de6a1ac40c6b695731036ef6f6a2667fd222030d95e544adfb7fbec3d87`。裁决后还要把
  分割出的前后 atom 再做整段 purity 复验，确认没有第二个变化，才能量化 reviewed scope
  内的 detector recall。
- 2/2 聚焦裁决已导入：raw track `0:46` 的候选确认 `different_identity`，raw track
  `0:71` 仍为 `uncertain`；后者不强判，但按身份安全契约同样断开。两条边界都使用冻结
  stable anchors 建保护带，f750–753 与 f851–854 共 8 个观察输出
  `track_atom_id=null` / `unknown_transition`，不分给左右 atom。
- 两条 impure track 已确定性派生为 4 个 identity-unassigned atom：观察数分别为
  10、9、19、6；全部 `identity_eligible=false`。4 条 whole-atom purity 复验包已冻结，
  binding 为 `5b28c4de726834f4112db9249b9de72fc18ed5dcbd0394106385d61db7b84f14`，atom builder
  和 review package 各自独立重复构建逐字节一致。只有 4 条都确认 pure，才能说明这两个
  candidate 保护带已阻断已观察到的整段污染；uncertain boundary 仍不能升级成精确身份
  different Gold。
- owner 已完成上述 4/4 whole-atom 复验，输入 binding、题目全集和顺序均通过：1 条
  `pure_track`、2 条 `impure_track`、1 条 `uncertain`，可判片段 provisional purity 仅
  33.33%。因此 purity Gate 明确未通过，不能计算 boundary recall、启动 ReID/伪标签或
  宣称候选保护带已经解决整段污染；uncertain 的 6 观察片段继续保持 unknown。
- 两条仍 impure 的 parent 已进入无损 purity-guided 二分，不在未确认的中点建立保护带：
  10 观察拆为 5+5，19 观察拆为 9+10，共 4 个 identity-ineligible child、29 个观察，
  `dropped_observations=0`，没有 unresolved short parent；此前 1 条 pure parent 只按
  provenance 保留，1 条 uncertain parent 不参与二分。child whole-segment 复验包 binding
  为 `c0af52c44ba4ce3fcab0a46d1fadda72fcfc938c5e046ac440112912b2d759c1`，二分产物和审核包
  均已独立重复构建并逐字节一致。下一步只复核这 4 个更短 child；若仍 impure 则继续
  二分，若 child 纯净也仍需单独判断相邻 child 是否同一身份，不能把中点自动当换人边界。
- 第一轮 purity-guided child 复验已完成 4/4；两次连续下载的导出文件 SHA256 相同，按
  同一份提交处理。结果为 2 `pure_track`、2 `impure_track`、0 uncertain：raw `0:46`
  的 f740–744 已纯净、f745–749 仍混人，raw `0:71` 的 f829+f833–840 已纯净、
  f841–850 仍混人。污染稳定地集中到两个右半段，说明粗到细方向有效，但 purity Gate
  仍未通过，不能把当前中点当身份边界。
- 第二轮无损二分只处理上述两个 impure 右半段：5 观察拆为 2+3，10 观察拆为 5+5，
  共 4 个 child、15 个观察、`dropped_observations=0`，上一轮两条 pure child 不再重复
  审核，也没有 unresolved short parent。新 whole-segment 复验包 binding 为
  `bbd2d65a43896b5e4721049272d01faceac3e7f416712659cf4405479cdda3ae`；二分产物与审核包
  均已独立重复构建并逐字节一致，下一步等待这 4 条更短片段的 owner 复验。
- 第二轮 child 复验已完成 4/4：只有 raw `0:46` 的 f745–746 两观察 child 为 pure；
  f747–749、f841–845、f846–850 三个极短 child 仍为 impure，分别含 3、5、5 个观察。
  其中 3 观察 child 已无法在保证两侧至少 2 个观察的前提下继续无损二分，因此停止机械
  切半，转入终端的穷举相邻观察对定位；purity Gate 继续保持失败。
- 终端定位对上述 3 个 impure child 穷举全部 10 个相邻观察对（2+4+4），每题只显示精确
  左右各 1 个观察，不读取 detector 分数或旧边界答案。初始 v1 自检发现复用了
  `boundary_candidate` 会混淆人工穷举与 detector 语义，因此未作为审核入口并被 v2
  supersede；v2 使用 `boundary_pair=true`、`source_detector=exhaustive_adjacent`，明确
  `held_out_evaluation=false` 且 detector recall 为 null。v2 binding 为
  `e3282fd585aab2dc8de84233514cef77a83ec6ee6db1b29879106c2fddf50536`，selection 和审核包
  均已独立重复构建逐字节一致，公开页 leak scan 未发现 atom、raw track 或帧号。
- 10/10 相邻对复验已导入：7 same、1 different、2 uncertain。raw `0:46` 的 f747→748
  为 same、f748→749 为明确 different，首次把该 3 观察 child 的变化定位到精确相邻边；
  raw `0:71` 的 f841→843 连续 same，f843→844 与 f844→845 均 uncertain，f846→850
  四对均 same。后者与先前 whole-segment `impure_track` 构成整体/局部判断冲突，不能
  直接翻成 pure，仍需独立冲突裁决。
- owner 明确说明两条 uncertain 的原因是绿色框没有唯一贴住人物，可能属于前面或后面，
  无法准确判断。两条原因以 append-only quality note 绑定原始 decisions SHA256；视觉
  核对也显示 f844 同时覆盖前景黑衣与后景白衣。两条 uncertain 共享 f844，因此把 f844
  登记为 ambiguous observation，但不凭推断把它分给任何身份；报告字段已从 candidate
  更正为 boundary pair，detector recall 继续为 null。
- 二分 lineage 合成前又发现 4 个 sibling child join 尚未复核：f744→745、f746→747、
  f840→841、f845→846。已与绕过 ambiguous f844 的 f843→845 stable-endpoint bridge
  合并成 5 题 follow-up 包；selection checksum 绑定 root atom、两轮 bisection manifest
  和相邻对 audit，自动证明 4 join + 1 bridge 无遗漏。审核提示已明确“框罩多人/前后归属
  不清选 uncertain”，并将 HTML template SHA256 纳入 binding，避免模板变更复用旧缓存。
  首个未绑定模板的 follow-up v1 未交付并 supersede；可用 v2 binding 为
  `5329a826a8fbbb34ab1895405061c61420a6adca9356170673e5879ed276de90`，重复构建逐字节一致，
  公开页 leak scan 通过。
- 本轮提交前完整执行 `track_atoms/test_*.py`：19 个脚本、66 项检查全部通过；变更 Python
  文件 Ruff、`py_compile`、Trellis task validate 与 `git diff --check` 均通过。未启动
  远端 GPU/SAM 任务，也没有增加 bb198 CPU 负载。
- lineage follow-up 的 5/5 结果已导入，提交 SHA256 为
  `28e083b7679163ffc0e4cbcb19baac7a467654ceaffd5919530a1e6ec7e5d8e3`：f744→745 与
  f746→747 为 same；f840→841、绕过 ambiguous f844 的 f843→845、f845→846 均为
  uncertain。raw `0:46` 因此已把 f740–748 的全部内部连接闭合，并在 f748→749 保留
  明确 different 边界；raw `0:71` 的三条连接继续断开为 unknown，不因 lineage 合成
  强行连人。该人工 follow-up 仍不是 detector，recall 保持 null。
- 唯一剩余的整体/局部直接冲突是 f846–850：旧 whole-segment 结论为 impure，但四条
  相邻对全部为 same。旧整段页面尚未明确区分“目标换人”和“框同时罩多人”，因此只对
  这 5 个观察生成 1 题的新语义冲突裁决包，不重复询问其余 uncertain 连接。binding 为
  `0ca652e93afd446a77cf07d56b0e951ae9aff8f5062b508833ae53eb35e7a628`，HTML template
  SHA256 已参与绑定，独立重复构建逐字节一致，公开页 leak scan 通过。
- owner 实测上述单题 v1 默认 8 帧/秒过快、看不清。whole-track 模板已改为默认 1 帧/秒，
  可主动切换 1/2/4 帧/秒，并显式提示暂停、逐帧按钮、空格和左右方向键。由于 template
  SHA256 参与 package binding，旧 v1 自动 supersede；慢速 v2 binding 为
  `a137e286a515045f3fb7670ad441041638941cc2cd534681d608095e8fc9dea5`，独立重复构建
  逐字节一致且公开页 leak scan 通过。
- 慢速 v2 冲突裁决已导入，提交 SHA256 为
  `7909f64ad30e5f8e2e786a2ab914b59c1221187ba961a999b01dbda83742ce1d`；f846–850 仍明确
  为 impure，证明问题不是旧页面播放过快。由于该段 4 个相邻对又全部为 same，当前证据
  无法给出可信单帧切点，停止重复二分和重复人工题，归类为
  `unresolved_distributed_identity_drift`。
- 失败关闭审计已把 f846–850 的 5 个原观察全部保留，但活动 `track_atom_id` 与
  `tracklet_key` 清空，统一输出 `unknown_transition`、`identity_eligible=false`、
  `training_allowed=false`，`dropped_observations=0`、detector recall 为 null。审计绑定
  慢速 whole-track audit、完整相邻对 audit 和源 tracklets，独立重复构建逐字节一致。
- 新冲突规则覆盖 distributed unresolved、confirmed-different localizable、uncertain
  boundary 和相邻覆盖缺失 fail-closed 四类合成回归；本轮提交前完整 direct suite 为
  20 个测试脚本、70 项检查，Ruff、`py_compile`、task validate 与 diff check 均通过。
- Window 5 已在排除 f740–860 后盲选冻结为 f619–739；选择只读 observation geometry、
  observed team、gap 与 churn，报告 `labels_used/review_opened/detector_outputs_opened`
  均为 false，双跑 SHA256 均为
  `49c73a22aeaf7d7eeac1102d1170c6fa08b971575cfa7dc4dd97824238c25b77`。原视频从 bb198
  只读传回本机且校验冻结 SHA256，无远端解码；本机 OpenCV q95 生成 121 帧，目录 SHA256
  为 `8c82ac8f0e61a9aefcf5592f2de87935fc9ed17f5be1439ff6c2c0e869b681f0`。
- Window 5 使用冻结参数的 gap detector 得到 27 个 gap event、0 candidate；continuous
  detector 在 839 个连续切点中得到抑制后 8 个 candidate。两类报告均独立双跑逐字节
  一致，SHA256 分别为 `787c9710ed244a108d9d1b726cd11622321ca9d6f085fa8f8affcb5782577000`
  与 `5ad28d4113168987e660b0b5e4984fde030fb9fe9b2b8502a5af1096d0fffabe`。全量 whole-track
  Gold 包覆盖 17 条 raw track 中 16 条至少双观察轨迹，1 条单帧轨迹保持 unknown；binding
  为 `b40e4427cf94d760e81519ef2edd3b5236eaebef7299a3a1291d4cd24d7bec47`，双构建整目录一致、
  公开字段 leak scan 通过，当前等待 owner 复核，尚无 Window 5 指标或训练资格。
- Window 5 owner 导出 SHA256 为
  `383692d6a5926a2c86d054333b1ae5bda9f13d3a0e98c6b9d4799da6afe2f1b8`，16/16 题、顺序与
  binding 全部校验通过：14 `pure_track`、0 `impure_track`、2 `uncertain`。正式 audit
  SHA256 为 `2bfd12de20b2256a454ba9cb824268c2f39d7ce444a5373de25104f571dfe889`，独立导入逐字节
  一致；eligible 轨迹 provisional purity 为 100%，但本窗没有 observed impure 正例，
  detector boundary recall 仍为 null，不能据此晋升或训练。
- 新增 whole-track/detector coverage 审计，严格区分整轨与边界粒度：8 个 continuous
  candidate 中 7 个落在 pure track，记为 provisional false positive；1 个落在 uncertain
  track，排除而不强判。candidate precision 与 boundary recall 均为 null；报告 SHA256
  `4abffabb9436d22b62609bbeabb06fe05d51095a38cd3abfae35004be272dcbe`，manifest SHA256
  `6a19421b412580d360b3857ccd9b42d2878e079acdb5ff8a59f18134c75b67db`，双跑逐字节一致。
  两条 uncertain 的视觉抽查分别显示断帧前后白衣目标难以唯一对应、以及绿框长期同时罩住
  前景黑衣与后方白衣并多次断开；不追加推断性 owner note，不重复逼审，继续保持 unknown。
- 跨比赛下一窗已在历史 CBA3 素材上按当前 detector 范围重新盲冻结为 f323–443：选择只读
  geometry/team/gap/churn，报告 SHA256
  `bfae46522ec730099899f06d50e8b3ced7a1cb13674bbefdcdcb61c4f467a69b`，双跑一致。冻结 gap
  detector 在 31 个 gap 中报 2 个 candidate；continuous detector 扫描 758 个切点并报 0
  candidate，两类报告 SHA256 分别为
  `54ddbafec5420eb67717af3357a9a02c18b932f54de3211d05d2009835bb7348`、
  `3883c2e63b36a9376baaa84f81ce1a000979b180003dded9e93b5056f4432a9b`，均双跑一致。
- CBA3 whole-track 匿名普查包覆盖 23 条 raw track 中 21 条至少双观察轨迹，2 条单帧轨迹
  保持 unknown；binding 为
  `82bc788a9649344ee484f59d775929168c214977cc5ccfc9a342f02e7d328a9f`，1,088 张证据图、公开
  字段 leak scan 与整目录重复构建均通过。当前等待 owner 导出，尚无 TP/FP、precision、
  recall 或训练资格。50 fps FIBA 素材需先补 fps-aware 时间合同，不能直接套 25 fps 帧数参数。
- CBA3 owner 导出 SHA256
  `e9ce182e8466eac4e18e522c1069c682354ebccf10e7af5492846a8d67b0f421` 已通过 21/21 题、
  顺序和 binding 校验：11 pure、6 impure、4 uncertain，可判轨迹 provisional purity
  64.71%。coverage 对账显示 2 个冻结 gap candidate 中 1 个落在 pure、1 个落在 uncertain，
  6 条 impure 全部无 candidate，track-level coverage 为 0%；报告 SHA256
  `3d339f79b1e1005e221db31d9e2a5000c98e0713ae982e72c64e69f95bdd44f4`，双跑一致。
- 6 条 detector-uncovered impure raw track 已进入新的首轮匿名无损二分：480 个观察物化为
  6 个 identity-ineligible root，并完整拆成 12 个 child，`dropped_observations=0`、无过短
  unresolved；manifest SHA256
  `b7ad1eca0789d034b077ae4910d54f7d7a5cf0b1f8327b78cd120891d33b0bf7`，重复构建逐字节一致。
  12 段 whole-segment purity 包 binding 为
  `feaa84b9d1f249746dad8321c5bdf4acc83b6f7010853e0274a934907ae04abe`，公开字段 leak scan
  与重复构建均通过；中点不是 identity boundary，当前等待 owner 复验后再递归定位。
- CBA3 首轮二分 child 的 owner 导出 SHA256 为
  `b3c9c9d0593e3f3d2a4008036558780e49cd799d68fa818815148b3d2c117575`，12/12 题、顺序与
  binding 全部通过：5 pure、7 impure、0 uncertain，可判 child provisional purity 为
  41.67%。正式 audit SHA256 为
  `825adad853ffe50278235bac5c193c3ce22c0bd6ab5baf1d776ffb2684a35b7d`，双导入逐字节一致；
  purity Gate 仍失败，中点仍不能升级为身份边界。
- 第二轮只对上述 7 条 impure child 做无损二分，产生 14 条更短 child、269 个观察，
  `dropped_observations=0`、无 unresolved short；已确认的 5 条 pure 只保留 provenance，
  不重复审。二分 manifest SHA256 为
  `e7cb0351b68977eb4810d59c63c72b02d1866bb6fb4a1bc3475f2e0e7fccd19e`，tracklets SHA256
  为 `35210e0b85d8414533db6c61f256d39a998971678c8aa8ff908d4c4db28ac327`。14 题复验包覆盖
  全部 269 个观察，binding 为
  `16676019bf229b19424b9be3d9b205d62e39cdec6ecb7adb70fcd1ebe8656d7b`；二分和复验包均
  独立双跑逐字节一致，下一步等待 owner 只复核这 14 条。
- 第二轮 14 条 child 的 owner 导出 SHA256 为
  `d1aee44971f36a77f198787eef9a3dc9a01581e132c33af7d262011fddd8fbfa`，全集、顺序与
  binding 均通过：7 pure、6 impure、1 uncertain，可判 child provisional purity 为
  53.85%。正式 audit SHA256 为
  `4e1099f0c234690940432992d7862c0f66bf597ae210e9d28a1f6d5890ee2028`，双导入逐字节一致；
  uncertain 不参与后续切分并保持 unknown。
- 第三轮只拆分 6 条 impure child，得到 12 条更短 child、121 个观察，
  `dropped_observations=0`、无 unresolved short；7 条 pure 停止递归，1 条 uncertain
  fail-closed 保留。二分 manifest SHA256 为
  `86e5afb086d1b8a30de3ee757be5d90cb0d80f88112f6adf3e2daaf7f3f58b3f`，tracklets SHA256
  为 `8af56a24a2b63c47abb4b0cd00843d20f685d08a074a1c453a3ea59c57884f99`。12 题复验包覆盖
  全部 121 个观察，binding 为
  `a3f1246935ba498481ec5ac4edb8d4e0f37171d5f4351811b70f319241bca784`；二分和复验包均
  双跑逐字节一致，下一步等待 owner 复核这 12 条。
- 第三轮 12 条 child 的 owner 导出 SHA256 为
  `fd7a831afd4d5538642d7eafa565548cfbcc2544118d299445985726a3cf66c7`，全集、顺序与
  binding 均通过：5 pure、6 impure、1 uncertain，可判 child provisional purity 为
  45.45%。正式 audit SHA256 为
  `8233ac0befe8215eca1cd37eece50bc11b93088c7bcfd0d63040a2182145d2f1`，双导入逐字节一致；
  uncertain 继续保持 unknown。
- 第四轮只拆分 6 条 impure child，得到 12 条更短 child、58 个观察，
  `dropped_observations=0`、无 unresolved short；5 条 pure 停止递归，1 条 uncertain
  不参与切分。二分 manifest SHA256 为
  `7f5e9d7d6d09295e695a9592f5aaf1a5fb8219f803e5e35f882dce788b8f4502`，tracklets SHA256
  为 `9979bcbcc99c8d94fd79c83a9e19a8e35f2a22671fc8e17b931a1dc9ae93450b`。12 题复验包覆盖
  全部 58 个观察，binding 为
  `bc4a65ddc531e6df472e0ba8bedf23e04a462d3127e35e25c0040f3a5ee35b9d`；二分和复验包均
  双跑逐字节一致，下一步等待 owner 复核这 12 条极短片段。
- 第四轮 12 条 child 的 owner 导出 SHA256 为
  `427b77dd9f22e161d5b593f8ada81cd1fdd4fa45e3b931671872b5ecbe55a7c8`，全集、顺序与
  binding 均通过：7 pure、5 impure、0 uncertain，provisional purity 为 58.33%。正式
  audit SHA256 为
  `39f13cf3a425bdd86cf72c59b6147890e47e50afac48bb259b3bed39020a8acf`，双导入逐字节一致。
- 第五轮中 4 条 impure parent 仍可无损拆成 8 条 child、23 个观察；另 1 条只有 3 个
  观察，按合同停止机械二分并登记为 terminal unresolved，全部 `dropped_observations=0`。
  二分 manifest SHA256 为
  `4538c784f4454c71f09e2ed44f938517a4a0a8071b441a02e96d2ecef09ce817`，child tracklets
  SHA256 为 `1f332dad4509c0b04b7c579371136d8266304f8b6fbd338c0eb25040e326bdc1`，unresolved
  ledger SHA256 为 `7078cee79b2c65b530c31d3d16a029e798c4af75ff4cc6d16ad345d7ae4ef2f3`。
  8 题 whole-segment 包 binding 为
  `17b61a91cced6f90a9390b94f9370c28974d33393852405aeb84422981ae44a1`，双跑一致；先复核
  这 8 条，3 观察 unresolved 另行进入终端相邻对定位，不混合题型。
- 第五轮 8 条 child 的 owner 导出 SHA256 为
  `f2c22cfcbab1a02ad48c724ec627dd0e0ce12052df4bb0053fa01af0a59dfaad`，全集、顺序与
  binding 均通过：4 pure、1 impure、3 uncertain；5 条可判 child provisional purity
  为 80%。正式 audit SHA256 为
  `e3e57a669fbef229e7dcc9d5e3d7972184153b1a49f532d2a34e3ec52501d3d3`，双导入一致。
- 唯一 impure child 只有 2 个观察，round 6 明确输出 0 child、1 terminal unresolved、
  `dropped_observations=0`；manifest SHA256 为
  `420e474ac3be0f87d0c62be6aee3d235a9b8a54079aa43268bf10378ba1d9e2c`。终端选择器新增
  checksum-bound unresolved scope，只选两代 ledger 中的 3 观察和 2 观察片段，不重复
  已成功二分的 parent；分别得到 2 题和 1 题，selection SHA256 为
  `c606fdd73c66dc98d46de33e94293e1689c255175c77fbcb42971ee00780466c`、
  `6ab7ce64c39f3ac121f544780574a214bb9dd124e8384dc14988e6e4145908ca`。首个 2 题包 binding
  为 `8ffa66c705d233ef25f8e1851a1f177e799ae39f45109defb0e4b266c0d63589`，完成后再交付
  binding `3b8102e40679780f2d0a7e41403ee317f30ce83aa3482319f9799a1671128e37` 的 1 题包。
- 两个终端包均已正式回收：round 5 为 1 different / 1 same，audit SHA256
  `fec5cdaf8c92148440587eb34a0ab1979c8848030df5b2e9a18a36c3457039f0`；round 6 为
  1 different，audit SHA256
  `4cc1bd1af6165da3f6fb73606976643ed13244215d35b055b3a736b265b2dfb3`；两者都无 uncertain，
  detector recall 仍为 null。lineage follow-up 改为重复接收并 checksum 绑定全部终端 audit，
  全局校验 review ID/边界唯一性和最终 leaf，且 uncertain bridge 可跨 audit 聚合。真实 6 root、
  35 leaf 生成 29 个未审 cross-leaf join、0 bridge，selection SHA256 为
  `55adbc37f5b675885bd9320eec30d687ae4149bd799332857ecfbae8ff40ddb1`。29 题盲审包 binding
  为 `b23a639d274a0875e31f1e3c5996e7c03c263cc21e899515be12b2f663d866d3`，58 个 crop 校验、
  leak scan 与整目录双跑通过；等待 owner 复核，尚未自动合并 leaf 或开放训练。
- 29 个 join 已回收为 22 same / 1 different / 6 uncertain，正式 audit SHA256
  `bf3c8b3a7d9fc8db72833f7829fb77b8bb05ef9a5fe8e82b96b0083fef7fbd61`，双导入一致。
  新增保守 component replay，沿完整 checksum 链读取 purity/terminal/lineage 证据，只应用
  两端安全的 17 条 same，另 5 条 same 因 uncertain leaf 被拦截；最终 6 root、35 leaf
  重放为 15 个 provisional component，480 个观察中 445 assigned、35 unknown、0 dropped。
  manifest SHA256 为 `4460659c05ebaa9a74f5de2061e783e14dacd122f0b7d187c9facf3475bd775c`，
  整目录独立双跑一致；关闭本窗口追加人工题，identity/training 仍不开放。
- 本轮完整 direct suite 为 23 个 `track_atoms/test_*.py` 脚本、86 项检查；变更文件 Ruff、
  `py_compile`、Trellis task validate、`git diff --check` 与最终真实 artifact 双跑均通过。
- CBA3 lineage component 已建立 label-separated 多帧 KPR 审计包：29 条 lineage join 与
  3 条 terminal adjacent 共 32 条关系完整入账，只有两端都安全的 18 same + 3 different
  入评；6 uncertain 与 5 条触及 unknown 的 same 显式排除。187 个无标签 sample、103 张
  唯一帧，package manifest SHA256 为
  `b5d093c1f9f721734b9fe64e787732d897e9817b373ff2dbe4d07ac91563dbab`，整目录独立
  双构建逐字节一致；私有 case ledger 未上传 bb198。
- bb198 live Gate 再次通过：driver 580.173.02、最小 CUDA tensor 成功、任务前 GPU 0% /
  15 MiB、load 0.24。初始 JPEG rsync 因链路慢只留下 3 个未使用的 staging 帧，没有当成
  完整输入；改为从 checksum
  `820e4935c77a8031f4bc4e2ea5c2efefe843d0a634cc73234c14f75b0fd90671` 的既有
  `cba_test3.mp4` 低 CPU 物化
  103 张远端帧，并由独立 manifest 绑定远端 JPEG/rebound samples，未伪装成 Mac JPEG
  的相同 SHA。
- GPU 运行仍为 GPU 0、batch 8、CPU 0–2 核、2 threads、nice 10：pose 187/187、KPR
  embedding 187/187、target prompt 187/187、无 CPU fallback。embedding SHA256 为
  `75fcf7304b00c11ec20786cc095da724e94627095f94a43d3d394e7245a2f2a8`，KPR manifest
  SHA256 为 `15ed0c9ab1f696e379474a6bb2bb96c1c6dd1c2c230da462d3420478958bea60`；任务后 GPU
  回到 0% / 15 MiB，load 0.59。
- CBA3 本机私有对账的单帧端点与质量加权多帧池化都完全分离，AUC 均为 1.0，但多帧
  没有排序增益；报告 SHA256 为
  `a87816f8f8e6787c25c0c59905047ba095e0e2d999cc89e4fcc06c78c38182fd`，仍固定
  threshold null、provisional single review、训练/生产关闭。
- 初版与 Window 2 按质量加权多帧口径合并的报告，后续被 final identity-atom 对账
  supersede：Window 2 三条 case 的同侧 raw-track pool 跨过已裁决的 different 边界，故
  combined AUC 0.863971、2/5 FN 与 0.134876/0.141956 hard-negative 结论只保留历史
  provenance，不能再作为当前模型或训练证据。旧报告 SHA256
  `96e8a422838ed0163bdccfcb623749e3aa09d7506711401b3d7cf8551ad9d03d` 未删除。
- 本检查点完整 direct suite 为 28 个 `track_atoms/test_*.py` 脚本、101 项声明检查；全部
  新增 Python 的 Ruff、`py_compile`、Trellis task validate、`git diff --check`、真实 package
  双构建、两份本机评估双跑与跨比赛报告双跑均通过。
- 已新增 `build_temporal_identity_benchmark.py`，把 Window 2 与 CBA3 的冻结端点/component
  审计转换成 game-separated、label-isolated 的篮球时序 benchmark seed。公开账本只保留
  220 个 checksum-bound observation 和 38 个 sequence，19 个 private pair 为 17 same +
  2 different；两场都保持 `development_audit`，训练/生产/Gold 权限全部关闭。
- benchmark seed 初版的 23 条 short exclusion、2 个 hard-negative candidate 与 manifest
  `fe4fb9667513c25669f5a0828ea86d2b1eb9b0e3fae2637ed8dd29a18109e54d` 同样被 atom-scope
  修正 supersede；旧目录已完整移入 `/private/tmp` 留作可恢复 provenance。
- 新增 `evaluate_boundary_anchor_kpr.py`，gap 只取精确 left/right frame，continuous 只取
  split 两侧最近 observation，不读取或池化混合上下文。Window 2 的 21 条 case AUC
  0.9875，different 0.346569–0.529145，same 0.096347–0.393923，仍重叠；报告 SHA256
  `b338968af5a6af4c8c76b4beb0ad0361070a228743ea0be74db1b79f733730fb`，独立复跑逐字节一致。
- 跨比赛改为两场统一精确 anchor：combined AUC 0.988971，same max 0.393923、different
  min 0.346475；CBA3 midpoint 0.306265 回测 Window 2 为 5 TP / 2 FP / 0 FN。误切风险仍
  禁止生产阈值，通用 KPR 继续只作 weak evidence。v2 报告 SHA256
  `cb9ace7f0f8cb4ec7674d04364e1ff2abcccb71ccb10a041f6f7de06de8be555`，规范路径复跑逐字节一致。
- benchmark adapter 新增 final atom `sequence_scope` Gate：排除 3 条跨 atom Window 2
  sequence，再排除 20 条短 sequence；最终仍为 19 pairs（17 same、2 different）、
  220 samples、38 sequences，但 identity-pure hard-negative 仍为 0，不能训练。修正后
  manifest SHA256 为 `7e3815ea0cb75371f57bd0eb75df8c36ae420a60deb267a773f9beb2450be070`，整目录独立
  双构建逐字节一致，公开字段泄漏扫描通过。
- 纠错检查点完整 direct suite 为 30 个 `track_atoms/test_*.py` 脚本、110 项声明检查，全部
  通过；6 个变更 Python 文件 Ruff、`py_compile`、Trellis task validate、`git diff --check`
  和三份正式 artifact 的规范路径复跑也全部通过。未启动 GPU/SAM，没有 CPU fallback，
  没有重启 EasyTier。
- 新增跨 FPS 时间合同与失败关闭 bundle validator，将参考 25.0196 FPS 的 121 帧盲选窗
  等时缩放到目标素材帧率；score/appearance threshold 保持 0.55/0.38，不因帧率回调。
  selection、物化帧与两个 detector 由 bundle validator 做 checksum 和参数闭环。
- 用户确认 `testing.mp4` 不是 CBA 后，该素材及其 6 题审核立即退出活动计划：没有人工标签、
  没有训练或生产改动，53 MiB artifact 可恢复隔离到
  `/private/tmp/rejected-noncba-testing-fiba-20260729`，不再计入项目进展或效果证据。
- 新增 CBA-only 双层 Gate：冻结 CLI 强制 `--competition CBA` 并写入 selection，bundle
  validator 再次校验；非 CBA 即使已有预测和 tracklet 也会失败关闭。跨 FPS 合同只保留为
  CBA 素材的通用安全能力，后续只继续 `cba_test1`、`cba_test3` 或新增 CBA 比赛。
- 范围纠正后完整 direct suite 为 32 个 `track_atoms/test_*.py` 脚本、116 项声明检查；
  Ruff、Trellis task validate 与 `git diff --check` 均通过。新增回归分别证明非 CBA selection
  在冻结入口和 bundle validator 失败关闭。
- CBA3 保守 component 已在不追加人工题的条件下构造新的同时互斥难例：9 个 disjoint
  same pair + 15 个同帧、同队、空间分离 hard negative，共 24 pair、237 个匿名 sample、
  48 个 sequence；35 个 unknown 观察继续排除，所有 Gold/identity/training/production
  权限保持关闭。公开 GPU ledger 不含 component、pair 或 label，私有答案未上传 bb198。
- bb198 live Gate 为 RTX 3060 Ti / driver 580.173.02，最小 CUDA tensor 通过。远端只用
  CPU core 0、1 thread、nice 15 从 checksum-bound `cba_test3.mp4` 物化 108 张所需帧；
  pose 237/237、KPR embedding 237/237、target prompt 237/237，任务后 GPU 回到 0% / 15 MiB，
  load 0.25，未运行 SAM、未 CPU fallback、未重启 EasyTier。
- 首次 KPR 运行在写 embedding 前因旧 runner 强制读取 `tracklet_key` 安全停止；新匿名合同
  只公开每 sample 唯一 `source_tracklet_id`，不能上传 component grouping key。runner 已改为
  同时兼容旧 raw-track sample 与新匿名 sample，并增加回归；第二次运行完整成功。
- 本地在打开私有 pair 后完成完整 checksum 链对账。质量加权时序 KPR 的 hard-negative
  rank AUC 为 0.844444；same 距离 0.078434–0.453676，hard negative 距离
  0.216172–0.514330，15 个 hard negative 有 11 个落进 same 范围，9 个 same 有 3 个落进
  hard-negative 范围。报告 SHA256 为
  `b9c72d6c21ef6e13d6b1fd133a840b1ed0a27fab30137f7784bd46d09feceaaa`，独立复跑逐字节一致；
  `threshold=null`，generic KPR 继续只作 weak evidence，不能解决同队跳号。
- 本检查点完整 direct suite 为 34 个 `track_atoms/test_*.py` 脚本、129 项声明检查；新增/
  变更 Python 的 Ruff、`py_compile`、真实 evaluation 双跑与完整 checksum 对账均通过。
- 跨比赛时序 seed 已升级为 CBA-only v2：config 顶层强制 `schema_version=1`、
  `competition=CBA` 与非空 sources，非 CBA 在读取 source 前失败关闭；正式 manifest
  SHA256 为 `e19646707120b45bf5cbb321d8ab3ceadcdff8dccb0fce7616b89567937b88d7`。
  v2 仍只有 2 场 development-audit：19 pairs（17 same / 2 different）、220 samples、
  38 sequences、0 个通过 atom/长度 Gate 的 hard negative；Gold/training/production 全部
  保持关闭。本检查点不实现或启动训练，精确训练就绪 Gate 与后续步骤已写入
  `research/2026-07-30-cba-temporal-training-handoff.md`，供下一平台 agent 直接接手。
  CBA-only v2 独立复建与正式目录逐字节一致；完整 direct suite 为 34 个脚本、130 项
  声明检查，Ruff、`py_compile`、Trellis task validate 与 `git diff --check` 全部通过。
  本轮没有远端任务、CPU fallback 或 EasyTier 操作。

## Stop / Pivot Conditions

- Gold-0 不可信：停止模型训练；
- atom 内仍有污染：停止 ReID 和伪标签扩张；
- mask 连续两次冻结 A/B 无提升：从生产主线移除；
- generic/temporal identity 连续三次无增益：转向数据质量、geometry 和 QA；
- pseudo-label 高置信错误率上升：立刻回滚教师；
- 整场人工成本不降：不得宣称生产可用；
- 单镜头不存在信息：输出 unknown，不用模型置信度掩盖不可观测性。

## Review Boundary

连续性定义已获用户批准，用户已于 2026-07-26 明确开始实施；任务状态为
`in_progress`，当前正在执行 Phase 1。后续阶段仍须逐项通过各自 Gate，不因任务已启动
而跳过 GT、冻结集或回滚门槛。
