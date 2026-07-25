# Technical Design

## 1. 核心判断

主线应从“在现有 tracker 上继续补丁”转为“分层的比赛状态重建”：

```text
原始视频
  -> 固定检测与质量评估
  -> 镜头/球场标定
  -> 在线短轨迹
  -> 轨迹污染检测与切分
  -> 身份一致的 track atoms
  -> 时间序列身份/号码/球队/几何证据
  -> 窗口级多假设关联
  -> 离线全局优化与前后向回填
  -> person_state + QA
  -> gold/pseudo 数据闭环
```

检测框仍是生产主表示；mask 是可选的局部证据和离线教师，不是整个系统的基础。

## 2. 为什么先拆轨迹再做 ReID

现有长 track 可能先后包含 A、B 两名球员。若直接提取整段 embedding 或号码：

- 特征会混合两个人；
- 多帧投票会把错误变得更“自信”；
- 图优化会错误合并更多片段；
- 伪标签会把污染传播进训练集。

因此图关联的节点必须从 whole tracklet 改成 identity-homogeneous `track_atom`。atom 的边界由以下信号共同触发：

- 帧间位移/速度/加速度异常；
- box IoU、尺度、脚点或球场坐标突变；
- 两个候选人在遮挡后发生接力；
- 外观时间序列出现 change point；
- 球队、号码或角色证据突变；
- 同一位置出现 duplicate/ghost；
- detector 消失而 tracker 独自漂移。

边界模型首版用可解释规则+轻量分类器；有足够 gold 后再训练时序 change-point 网络。

## 3. 分层架构

### 3.1 Observation Layer

输入：原始帧、固定检测缓存。

输出：bbox、检测分数、类别、脚点、清晰度、可见性、遮挡、边界截断、ghost/duplicate 风险、crop 引用。

原则：

- 保留原始解码和视频时间戳；
- 小目标可使用更高 detector 输入、ROI/tiling 或多尺度，但不能用生成式超分当真值；
- 裁判、替补席/场外人员和场上球员必须分角色，避免错误参与人数约束。

框级 GT 和 QA correction 使用稳定 `box_key` 指向一个具体框；`gid` 只表示人物。
同帧存在 duplicate/ghost 时，禁止按 gid 默认修改第一个框。新日志必须携带
`box_key`，老日志只有在目标 gid 唯一时才能兼容回放，否则 fail closed。

### 3.2 Camera and Court Layer

每个 shot 估计相机模型或 homography，并输出置信度。人员位置取脚点映射到球场坐标。若标定无效，只使用图像坐标，不伪造 court_xy。

相机运动与人员运动分离：

- 镜头平移/缩放由静态场线或全局特征估计；
- 人员速度在球场坐标系约束；
- 切镜时在线 filter 重置；
- shot 内标定平滑，异常帧可插值但标注来源。

### 3.3 Online Atom Builder

在每个 shot 内运行轻量 tracker，目标不是直接给最终永久 ID，而是产生高召回短轨迹和候选边。

维护多假设而非单次贪心：

- `active`：当前有检测支持；
- `predicted`：短遮挡，仅运动预测；
- `ambiguous`：存在多个匹配候选；
- `terminated`：越过时间/不确定度门限；
- `suspect_drift`：可能已漂到另一个人，触发 atom 切分。

### 3.4 Temporal Identity Encoder

不再依赖单帧全身通用 ReID。训练篮球专用的 8–16 帧序列编码器，输入包括：

- 全身和身体分区 crop；
- 可见性 mask/区域质量；
- 姿态/朝向或廉价代理特征；
- 球队颜色、角色；
- 多帧号码证据；
- 短时运动上下文。

训练目标：

- 同人/异人对比学习；
- 同队 hard negative 强化；
- team、role、visibility、orientation、number 的多任务辅助头；
- 质量感知聚合，模糊/遮挡帧权重更低；
- 显式输出 embedding uncertainty。

该模块从预训练 backbone 微调，不从零训练底层视觉网络。只有当数据量达到量级且分层方案遇到明确上限，才评估 MOTR/MeMOT 类端到端记忆模型。

### 3.5 Association Engine

分两个时间尺度：

1. 窗口级（约 1–3 秒）：处理遮挡、交叉和短断裂，保留 top-K 假设；
2. 全 shot/全场离线：利用前后文做 min-cost flow、factor graph 或 beam-search 回溯。

边代价由校准后的证据组成：

```text
cost = motion/court feasibility
     + temporal identity distance
     + team/role compatibility
     + jersey evidence
     + visibility/quality penalty
     + ghost/duplicate penalty
```

硬约束优先于学习分数：

- 时间重叠的两个 atom 不得是同一人；
- 同一时刻一个身份只能占一个位置；
- 高置信球队冲突禁止合并；
- 球场速度/位移超出合理范围禁止合并；
- 高置信号码冲突禁止合并，高置信一致仅是强锚点而非绝对真值；
- 场上人数和角色约束作为全局因子，但允许检测漏失。

所有分数先在 tune 集做校准，输出概率/margin 和 evidence trace。

### 3.6 State Smoother and Backfiller

对最终身份序列运行前后向平滑：

- 可见帧使用观测；
- 短空洞用运动模型插值并输出 covariance；
- 长空洞保持 unknown；
- 若之后身份被可靠恢复，可回填 identity，但只有满足运动可达性时才回填 position；
- 在线输出和离线修订输出分别版本化。

## 4. SAM/mask 策略

根据当前 masked ReID A/B 下降的证据，不进入每帧主路径。只保留三种有明确价值的使用方式：

1. 标注辅助：在复杂重叠帧给人工提供轮廓建议；
2. 离线教师：生成可见区域/遮挡边界，用于训练轻量 visibility 或 segmentation head；
3. 事件触发：只有 association margin 低且轮廓信息可能区分两人时，对小窗口运行。

上线前必须完成同检测、同 GT、同计算预算的 A/B；若 IDF1/AssA 不升或整场成本过高，mask 永久退出生产路径。

## 5. 自训练系统设计

### 5.1 数据等级

- `gold`：人工确认，可进入训练/tune/test；test 一经冻结永不参与训练；
- `reviewed_pseudo`：模型提出、人工确认，可按 gold 近似权重训练；
- `consensus_pseudo`：多证据自动一致，只能以较低权重训练；
- `raw_prediction`：仅供候选和分析，禁止直接训练。

每条样本保存 `source_model`、规则版本、证据、置信度、人工操作和父样本。

### 5.2 伪标签门控

一个 identity pseudo-label 至少需要满足：

- 运动/球场可达；
- 无时间互斥；
- team/role 一致；
- 两个独立证据源一致，例如时序外观 + 号码，或前向 + 后向关联；
- 非 ghost/duplicate/严重遮挡区；
- margin 超过在 tune 集标定的阈值。

模型自身的 softmax 高分不算独立证据。低 margin 样本进入 active-learning queue，不进入伪训练集。

### 5.3 Teacher–Student 循环

1. 冻结教师生成预测和不确定性；
2. 门控器产出 consensus pseudo-label；
3. 主动学习挑选信息量最高的难例供人工审阅；
4. 学生用 gold + capped pseudo 训练，pseudo/gold 比例分阶段上升；
5. 在完全冻结的跨比赛测试集评估；
6. 通过所有安全门才将学生晋升为新教师；
7. 记录模型卡和回滚点，失败版本保留证据但不得替换生产教师。

### 5.4 防确认偏差

- 训练、调参、测试按比赛隔离；
- 伪标签不能进入测试集；
- 每轮限制 pseudo/gold 比例和同一场比赛占比；
- 监控不同场馆、球队、分辨率和镜头类型的最差分组；
- 定期人工抽检高置信伪标签；
- 若高置信错误率或 ghost 指标变坏，立即停止本轮并回滚；
- 不将 unknown 强制赋成某个身份作为训练标签。

## 6. 人工标注策略

不是让人逐场“肉身画完”，而是把人工放在机器最缺信息的地方：

- Gold-0 密集标少量但完整的连续窗口；
- 预标注由现有 detector/tracker 提供，人主要修错；
- 高风险事件双审，普通帧抽检；
- 修改一个 atom 的身份后，工具自动建议整段传播；
- 主动学习按预期信息增益排序，避免重复标大量容易帧；
- mask 只在轮廓确实影响身份判断的难例上标。

## 7. 训练模块顺序

严格按瓶颈和依赖关系训练：

1. 可见性/ghost/duplicate/质量头；
2. track drift / atom boundary 分类器；
3. 篮球时间序列身份编码器；
4. association score calibrator / window model；
5. 可选轻量 mask 学生；
6. 数据规模足够后再研究端到端 memory tracker。

每一步都要求独立 ablation；前一模块没有在冻结集证明价值，后一模块不得依赖它。

## 8. 算力与部署

- CPU 198：限制并发，避免多进程解码/数据加载压垮机器；默认 2–4 个 CPU worker，根据 load/memory 自动退让；
- GPU：批量 detector、temporal encoder 和训练优先使用 GPU，任务设置 checkpoint/断点恢复；
- 当前 NVML/驱动状态需在任何 GPU 大任务前修复和验证；
- 不重启 EasyTier 作为普通排障步骤；远程链路不稳时先停止发新任务，保存现有结果；
- 全场处理以缓存和事件触发控制成本，SAM 等重模型不得逐帧常驻。

## 9. 代码边界建议

```text
courtstate/
  contracts/            # observation/atom/identity/person_state schema
  geometry/             # shot camera model, court projection, footpoint
  tracking/             # online atom builder, drift detector
  identity/             # temporal encoder, jersey/team/role evidence
  association/          # window hypotheses and offline global solver
  uncertainty/          # score calibration and covariance
  training/             # datasets, teachers, pseudo-label gates, registry
  qa/                   # review queues, replay, audit log
  evaluation/           # TrackEval, court-position, event/error metrics
  experiments/          # candidates only; promotion required for production
```

旧脚本先作为数据来源和 baseline，不直接大规模重构；每个新模块先通过 adapter 接入，过 gate 后再收敛到生产目录。

## 10. 关键风险与缓解

| 风险 | 结果 | 缓解 |
|---|---|---|
| 单机位完全不可见 | 无法知道真实位置 | unknown 状态、短期概率预测、离线回填，不伪造 |
| GT 太少或泄漏 | 指标虚高 | 跨比赛冻结测试、密集连续窗口、双审 |
| track 污染 | ReID/伪标签全部被污染 | atomization 先于关联和自训练 |
| 同队外观相似 | 通用 ReID 无效 | 时序/身体分区/号码/几何、多任务 hard negative |
| 伪标签确认偏差 | 越训越差 | 多证据门控、比例上限、固定测试、晋升门、回滚 |
| SAM 成本过高 | 无法赛季扩展 | 标注/教师/事件触发，A/B 不过即移除 |
| 追求实时导致精度妥协 | 主目标失败 | 先离线高精度，再蒸馏和优化 |
| 198 机器不稳定 | 任务丢失 | 低 CPU 并发、GPU 优先、断点、状态监控、不可随意重启网络 |

## 11. 架构决策记录

- ADR-1：生产主表示使用 box + footpoint；mask 非必需；
- ADR-2：track_atom 是身份图的最小节点；whole tracklet 不可信；
- ADR-3：身份和位置均输出 uncertainty/status；
- ADR-4：先离线全局最优，再做实时近似；
- ADR-5：从预训练视觉 backbone 微调，不从零造基础模型；
- ADR-6：自训练是受控数据工程系统，不是模型自动吃自己的输出；
- ADR-7：冻结 GT 指标和人工修正成本共同决定是否晋升。
