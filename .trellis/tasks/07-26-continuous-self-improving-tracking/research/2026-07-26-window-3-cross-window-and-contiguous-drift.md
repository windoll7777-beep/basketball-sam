# Window 3、跨窗口身份与连续漂移审计

Date: 2026-07-26

## 结论

window 3 对冻结 gap detector 的盲测没有出现可评估的正例：30 个缺口确认同人，1 个
缺口因画面边缘只见小腿保持 uncertain；规则提出的 `0:47` 两个候选均为误报。不能在
本窗报告 recall，也不能据此调整已冻结阈值。

更重要的发现来自 f150–550 连续审计：旧 Gold 只检查了窗口内同帧十个 gid 唯一，
没有检查 global gid 在窗口之间是否仍指同一人。`0:24` 还在连续相邻帧内完成了
白衣球员到深色 3 号的接力，随后旧 motion identity 又把深色 25 号 `0:37` 接入同一
gid 21。也就是说，一个旧身份实际混入至少 3 个人。window 1 accepted-v3 和 window 2
evidence-v2 暂停进入训练/身份指标；框、删除项和 frame-status 仍可保留，身份层必须
在 atom 化后重放。

## Window 3 held-out gap 结果

选择 f430–550 前，先按轨迹密度、重叠、运动和 raw gid 数做无标签排序；冻结 detector
先运行，之后才打开 identity strip 和 31 个缺口证据页。

- 31 个缺口：30 `same_identity`、0 `different_identity`、1 `uncertain`；
- `0:47` f502→514 与 f519→539 是同一深色球员，颜色变化来自姿态、前景球员和 LED
  背景污染；
- decided events 上 TP=0、FP=2、FN=0、TN=28；由于人工 Gold 中没有正例，recall
  未定义，不写成 0 或 1；
- blind report SHA-256：
  `1bcdf3d6042bc38a2705e8d07fcd4dc2b7d37bd7b1b1c9c5c3969b2cecc27f5c`；
- reviewed ledger SHA-256：
  `915215dd7cbcc65104a7bf3c38472f48e18aa5cb00f604f1a0044a63709a0b94`；
- held-out status SHA-256：
  `ee922cadb0fcaee76c6625f0d7ff0b32f8be456764c73df1145fca5f6083293d`。

window 3 prepare 为 121 帧、1150 个预填框、21 个 raw gid；本地与 bb198 的 manifest、
frames、thumbs、prefill、identities 和 detections 哈希逐项一致。v0 replay 为 1150 boxes、
0 reviewed、121 unreviewed，证明未把机器预填冒充 Gold。

## f150–550 gap 全扫

将已有 gap detector 以 `min_missing_frames=0` 跑过 f150–550 的 3851 个相邻 pair，
得到 6 个候选，但没有一个候选来自真正的连续相邻帧：

- `0:7` f169→180：different identity；
- `0:13` f179→202：different identity；
- `0:38` f429→437：different identity，深色球员恢复成白衣球员；
- `0:26` f309→319：same identity；
- `0:47` 两个候选：same identity。

候选集内 precision 为 3/6，但 recall 不可报告，因为非候选连续 pair 未做穷尽 Gold，
而且随后人工检查确实发现 `0:24` 的相邻帧换人未被该规则召回。报告 SHA-256：
`28f5c5ba7d59acd52c4b7dd53da34ddc5e34bd5fa3ef39d7bc759fb24054810e`。

## `0:24` 连续换人真值

逐帧 dense strip 与原图共同确认：

- f200–225：框稳定跟随白衣球员；
- f226–231：白衣球员与深色 3 号重叠，框的像素归属逐步转移，精确身份不可观测；
- f232–361：框稳定跟随深色 3 号；
- `0:37` f372 起为另一名深色 25 号，不是 `0:24` 的同一人。

因此原 motion identity `{0:24, 0:37}` 无效。f226–231 必须保留 unknown，不能为了得到
一个整齐切点硬写身份。这个事实也解释了旧号码锚点的 A25 冲突：VLM 以前把 `0:19`
和 `0:37` 都读成 25，但 motion 链把 `0:37` 错接给了已污染的 `0:24`。现在 `0:19`
与 `0:37` 的号码、队伍、体型和时间互斥证据一致，可进入离线合并候选；仍需经过全局
约束 replay 后才能写入最终 global ID。

另外确认：

- `0:34` f304–420 是同一个白衣 1 号，与 `0:5` f250–276 的号码、体型和时间连续证据
  一致，可进入离线合并候选；
- `0:7` f180 后、`0:28`、`0:32` 的 window 1 临时 gid 分别与 window 2 的 canonical
  身份不一致，证明旧 QA 只验证了唯一性，没有验证跨窗口语义；
- `0:38` 必须在 f429→437 缺口拆 atom，前段深色与后段白衣不能共享 gid。

## 连续 drift detector v1 smoke

新增 advisory-only 连续 detector：候选点两侧各取 4 个稳定帧，中间留 2 帧保护带，
一次解码每个输入帧；只输出候选、稳定边界和 ambiguous interval，不自动切轨或赋 ID。

在 window 2 的 744 个可评连续 split 上提出 8 个候选。逐个视觉审核后：

- TP=1：`0:24` split after f226；人工稳定左界 f225、稳定右界 f232，f226–231 unknown；
- FP=7：`0:13`、`0:20`、`0:23`、`0:6` 及 `0:7` 三处均为同人；
- candidate precision=0.125；recall 不可测；
- 3 次运行字节一致；单次 1.2 秒、峰值 RSS 约 73 MB、0 swap（本机运行，未占 bb198
  CPU）；
- report SHA-256：
  `60e9c16ed70ba1718c961d79364ef2a41740f4ac554849ac20873670941fc2b1`；
- reviewed ledger SHA-256：
  `adf664d8fe2e3e414b0819717cf44c19cf152b459746297d2c326345c37bd53c`。

该结果只证明稳定窗能召回已知连续换人，HSV/观察队伍不足以判定身份。它不通过晋升
门槛，也不能继续在 window 2 调阈值后宣称泛化提升。

## GPU 与 SAM 决策

用户确认 bb198 GPU 已恢复，可充分使用；CPU 仍应限制在 0–3 核和低线程。本轮从 Mac
发起的 live check 在 SSH 前即超时，路由表显示 `192.168.22.198` 错走 Wi-Fi 网关
`172.20.10.1/en0`，本机也没有 EasyTier 进程，因此没有启动任何远端 GPU/CPU 任务，
也没有重启 EasyTier。

GPU 恢复连通后的顺序：

1. 先用 `nvidia-smi` 和最小 CUDA tensor 验证 GPU，不用 CPU fallback；
2. 对 8 个连续候选和 stable endpoints 批量提取多帧 ReID/身体分区特征；
3. 只在人体框严重串色且 mask 可能改变证据时运行事件级 SAM2，不跑全视频；
4. 以 window 2 作为开发集，冻结 v2 后在新 window 4 盲测；
5. 若 GPU 特征不能显著压低 7 个同人误报且保持 `0:24` 召回，停止该特征路线。

既有冻结证据仍有效：generic OSNet 对同队球员区分不足；SAM2 masked ReID 曾使 AUC
从 0.947 降至 0.901。GPU 的用途是事件级多帧证据和后续篮球专用训练，不是重跑已
证伪的全量 generic ReID/SAM 主路径。

## Identity-safe atom 重放（2026-07-26）

已把 gap、continuous 和 uncertain 决策合并为 5 条 reviewed boundary ledger，SHA-256
为 `7f955a5d96f59a6aa2ddc75ceeb3dc92ed5ad2a01726360278c0024830acf1ed`。确定性 builder
对三个 121 帧窗口分别输出：

- f150–270：1114 行、19 个 raw track、22 个稳定 atom、6 行 unknown transition；
- f300–420：1241 行、18 个 raw track、18 个稳定 atom、0 行 transition；
- f430–550：1150 行、22 个 raw track、23 个稳定 atom；`0:45` uncertain gap 两侧断开。

所有 atom 行均移除了活动 `gid/team`，只保留 `source_gid/source_team` 作为不可训练的
provenance，`identity_eligible=false`。审核适配层再为稳定 atom 分配窗口内临时数值
handle；f226–231 使用 gid 0，不把不可观测归属分给任一人。三个新网页各绑定精确数据
指纹并使用独立 localStorage 命名空间，旧全局 ID 页面产生的 corrections 不会串入。

## 下一步

1. 用 atom ledger supersede window 1/2 的身份层，只重放可证明的 stable ranges；
2. f226–231 和其他不可观测帧维持 unknown，离线证据充分后再回填；
3. 恢复 bb198 路由后跑 GPU endpoint feature audit，并冻结连续 detector v2；
4. 新选 window 4 作为连续 detector held-out，不再用 window 2 调参报成绩；
5. Gold-0 继续扩展到 600–1000 密集帧；在 atom purity Gate 前不启动自训练。
