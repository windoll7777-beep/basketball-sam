# 自动身份 benchmark schema 盘点（2026-08-06）

## 结论

现有 7 场 Gold 适合评估 raw-track 内纯度和切点，不具备真实跨 raw-track 身份连接 Gold。
因此不能直接用它给 GTA connector 或全局身份图做生产晋升结论。

## 1. Gold component 结构

绑定配置：`number_anchor_gold_regression_config.json`。

| game | observations | assigned | components | raw keys | impure raw keys | component 跨 raw |
|---|---:|---:|---:|---:|---:|---:|
| test3 | 1083 | 849 | 23 | 15 | 3 | 0 |
| test4 | 1057 | 1054 | 18 | 18 | 0 | 0 |
| test5 | 1063 | 983 | 25 | 16 | 5 | 0 |
| test6 | 1017 | 757 | 25 | 15 | 4 | 0 |
| test7 | 1132 | 874 | 18 | 13 | 2 | 0 |
| test8 | 1313 | 1177 | 13 | 13 | 0 | 0 |
| test9 | 1231 | 913 | 15 | 13 | 1 | 0 |

合计 137 component/7896 observation。每个 component 的 observations 都只来自一个
`source_tracklet_key`；部分 raw track 被 Gold 切成多个 component，但没有多个 raw track
被 Gold 认定为同一身份。

含义：

- 可以评估：是否错误切开同一 raw track、是否漏切 raw track 内换人。
- 可以派生：同帧且空间明显分离的不同 Gold component 是跨 raw-track hard negative。初始
  780 对未过滤统计含同一球员的重叠重复框；修正门后为 716 对可靠 hard negative。
- 不可以评估：两个不同 raw track 是否属于同一个真实球员。没有跨轨 same positive，就不能
  诚实评估 connector 的召回和 wrong split。

## 2. Temporal ledger 结构

- 总计 101 pair；排除 7 个 questionable held 后为 94 clean。
- clean label：50 different identity、44 same identity。
- event：69 contiguous boundary、25 gap boundary；same gap 只有 7 对。
- 每条 row 只有一个 `tracklet_key`，left/right 都是该 raw track 内边界两侧。
- test4 没有 temporal pair；clean 分布为 test3=18、test5=12、test6=27、test7=19、
  test8=7、test9=11。

含义：94 clean 能评估 boundary classifier/LR 排序，不能代替跨 raw-track connector Gold。

## 3. Team / court / named identity 缺口

- 当前绑定 Gold `component_tracklets.jsonl` 的 assigned rows 中 `team_id` 全为空。
- `court_x/court_y` 全为空。
- Gold component 没有 jersey number 或真实 player identity。
- 各场存在独立 team evidence / roster / number votes，但尚未与 Gold observation 做一条新的
  checksum-bound 评估包。

## 4. 可以立即做的 benchmark

1. purity/splitter：137 components + 94 clean boundary pairs，game-disjoint。
2. connector proxy：
   - 把 pure component 人工拆成两个片段做 unit reconnect；
   - 使用 7 个 same gap clean pair；
   - 同帧且空间分离的 716 对 unique hard negative。
3. 上述 proxy 必须标记 `proxy_only=true`，因为没有覆盖真实 raw ID 断裂和重新进场。

## 5. 必须新增的最小 Gold

- 在 7 场 development 视频中按同队、时间不重叠、外观/号码候选生成跨 raw-track pair。
- 冻结候选后盲审 `same_identity/different_identity/uncertain`；模型分数、号码和 raw ID
  不在公开审核页泄漏。
- 必须补真实跨轨 same，并增加非同时出现的困难同队 different、长间隔重新入场和遮挡后碎轨；
  现有 716 对空间分离同帧 hard negative 可直接复用，不必让人工重复判断明显不同人。
- 只有该 Gold 建成后，GTA connector/全局图才允许报告生产 wrong merge/split。

## 6. Test boundary

- test3–9：development benchmark。
- test11：已知失败 smoke。
- test10：未读取，继续封存。

## 7. Readiness audit 实跑

命令：

```bash
.venv/bin/python \
  courtstate/experiments/hota_eval/track_atoms/audit_automatic_identity_benchmark_readiness.py \
  --config courtstate/experiments/hota_eval/track_atoms/number_anchor_gold_regression_config.json \
  --repo-root . \
  --output outputs/automatic-identity-benchmark-readiness-v3
```

结果为预期 exit 1（输入有效，但 promotion 未就绪）：

- `splitter_bakeoff_ready=true`
- `proxy_connector_bakeoff_allowed=true`
- `real_cross_track_connector_ready=false`：v3 readiness 有 716 对空间分离同帧跨轨 hard
  negative，但原 component/temporal config 自身跨轨 same=0
- `named_identity_ready=false`
- `team_evidence_ready=false`
- `court_evidence_ready=false`
- `production_promotion_ready=false`
- `test10_opened=false`

报告 SHA256：`8ddd236006593d2ffb282a45d247e6afa16a3eae9f6aca9b5109c3a114ebf57c`。

## 8. 冻结 drift baseline 正式评估

新增 `evaluate_automatic_identity_purity_candidates.py`，checksum 绑定 6 场冻结 candidate
report、各自 source tracklets 和 7 场 Gold config，并按候选左右 stable endpoint 的 Gold
component 分类。实跑：

- candidate 87；
- Gold 可判 32；
- correct cut 2；
- wrong cut 30；
- unknown/outside 55；
- candidate precision = 6.25%；
- detector recall = null（未审 non-candidate，禁止外推）；
- 旧候选 report 没有 frames content manifest，故 `input_binding_complete=false`；
- `promotion_allowed=false`、`test10_opened=false`。

报告：`outputs/automatic-identity-purity-benchmark-v2/purity_candidate_evaluation.json`，
SHA256=`c11a320cc5e0390575309c2ada42d8ece561b19f24da22f57a74c790cfb8fe61`。

## 9. 真实 cross-track Gold 候选包

新增 `build_cross_track_identity_review.py` 和 checksum-bound 配置
`cross_track_identity_review_config.json`，实跑输出：

`outputs/cross-track-identity-review-v2-owner-a/`

- 现有物化证据覆盖 96/137 个 Gold component；其余 41 个没有足够的既有确定性特征样本，
  本轮不假装已经覆盖。
- 枚举全部跨 raw、Gold component 时间范围不重叠、两侧至少 8 个特征样本的 pair：138 对。
- 不再用 team 作硬门：75 对同队、62 对异队、1 对 unknown。原因是 team 正是当前待修模块，
  若先用它筛 Gold，会把 team 错误永久藏在评估之外。
- 确定性 LR 与 team 只给盲审排序，不做 top-k/阈值删选；因此候选全集不由待评模型预测决定。
- 从 7 场 dual-review component Gold 派生 716 对空间分离同帧 cross-raw hard negative，
  人工无需重复审。780 是修正前含重叠重复框的 unfiltered 数字。
- 人工页隐藏 game/raw/component/team/LR/frame/source path，只展示两侧各 6 个绿框主体 crop；
  支持 `same/different/uncertain`、进度保存和导出。
- `global_candidate_universe_complete=false`：当前只是冻结 feature scope 的完整全集，尚不能外推
  到 41 个无特征 component 或未覆盖的范围相交 pair。
- 候选生成时固定 `gold_eligible=false`、`production_change_allowed=false`；评审层级由后续
  明确合同决定，不允许模型自动回填。
- package binding：`23eb00ae2cb1f84f77647546a7ac5bde693fd2b979d9bac3c6098122baaa2cda`
- manifest SHA256：`8f6c6f5e8123a64106d7178b9f4f4fde85baafa137029c068a92d90241f95187`
- `test10_opened=false`。

## 10. Owner blind review A 导入

2026-08-07 已校验并 byte-for-byte 保存 138/138 条 owner review A：

- same identity：29；different identity：100；uncertain：9；coverage=100%。
- 7 场都有单审 same 候选：test3=7、test4=2、test5=5、test6=7、test7=1、
  test8=1、test9=6。
- soft team relation 为 opposite 的 62 对里，单审仍出现 3 same / 6 uncertain。这是直接证据：
  当前 team 输出不能作为 cross-track Gold 候选硬过滤，否则至少会藏掉这些潜在正样本。
- priority tier 0 的 45 对里单审 same=16；tier 1 的 22 对里 same=10；tier 2 的 71 对里
  same=3。机器排序有浓缩作用，但不应代替标签。
- submission：`outputs/cross-track-identity-review-v2-owner-a-submission-v1/`；
  submitted decisions SHA256=`9b41fc088ab9a60e86f33da2855c34b08bc0c4bc8a8d564f049f0ae90b6f3baa`。
- 用户在 2026-08-07 明确决定本轮一位 reviewer 足够，因此不再把独立二审设为阻塞项；最终
  review tier 必须诚实写 `owner_single_review`，不得写 independent dual review。
- 单审 same edge 做传递闭包一致性审计后发现 4 个 closure 与同帧 hard negative 冲突；涉及
  11 条原始 same edge。已生成不显示旧答案/冲突原因的 owner consistency recheck：
  `outputs/cross-track-identity-consistency-recheck-v1-owner/`。

## 11. Consistency recheck 与 owner Gold 冻结

- 11/11 consistency recheck 完成：10 same、1 uncertain；其中 1 条从原 same 改为 uncertain。
- 复核反向暴露了审计 bug：4 个冲突中的 3 个所谓同帧 hard negative 实际 bbox IoU 为
  0.21–0.57、中心距仅 0.14–0.31 个框高，属于可能的同人重复检测，不能当逻辑负样本。
- hard negative 合同修正为 `IoU<=0.10` 且中心距至少 `0.50` 个平均框高；7 场计数从
  780 unfiltered 收紧为 716 spatially separate。
- 修正后仅剩 1 个真实空间互斥 closure；同一 reviewer 对其中两条边仍均判 same，因此不替
  reviewer 猜哪条错，保守排除两条关系。
- 最终 owner-single-review development Gold：26 same、100 different；10 uncertain 与
  2 unresolved conflict edge excluded；identity group=19；remaining consistency conflict=0。
- 另合入 716 对逻辑 hard negative，总 connector Gold pair=842。
- 输出：`outputs/cross-track-identity-owner-single-review-gold-v1/`；
  manifest SHA256=`794c511694d71ab5ef1efd95283b9f3481c54643f5eb8e124aeb6666793e9217`；
  connector ledger SHA256=`0a01427a19bff3fffba23caaf85b6d2a9ab4c7563d4ac5f3041faf131cef0ee9`。
- review tier=`owner_single_review`、`independent_dual_review=false`、
  `global_candidate_universe_complete=false`、`test10_opened=false`。

## 12. Cross-track connector 正式 baseline（2026-08-07）

新增 checksum-bound 配置 `owner_cross_track_connector_benchmark_config.json` 与评估器
`evaluate_cross_track_connector_baselines.py`。输入固定为上面的 26 same / 100 different owner
Gold、716 spatial hard negative、138 对 source candidate 和 Gold 前已冻结的六特征 visual LR
report；test3–9 是 development，`test10_opened=false`。

评估必须区分**直接 pair 判断**和**把 same edge 做传递闭包后的真实身份组件**。后者更接近
全局 identity 的错误风险：multi-cue LR 直接为 4 wrong merge，朴素 union 后实际扩散为 6；
结构规则直接 24 wrong merge，闭包后扩大到 42。只报 pairwise 会系统性低估串人。

| 方法 | direct same 正确/错并 | closure same 正确/错并 | closure wrong split | spatial constraint violation |
|---|---:|---:|---:|---:|
| frozen visual threshold | 6 / 1 | 6 / 1 | 20 | 0 |
| frozen visual + opposite-team reject | 6 / 0 | 6 / 0 | 20 | 0 |
| LOO frozen threshold | 1 / 1 | 1 / 1 | 25 | 0 |
| LOO multi-cue LR pairwise/naive union | 8 / 4 | 9 / 6 | 17 | 2 |
| LOO multi-cue LR + constraint graph | 7 / 3 | 7 / 3 | 19 | 0（阻断 2 edge） |
| same-shot + gap/distance 结构规则 | 15 / 24 | 18 / 42 | 8 | 43 |

客观结论：

1. 当前**非空且 closure wrong merge=0** 的主表方法只有
   `frozen_proxy_plus_team_reject`，但只连回 6/26（23.1%）。
2. 这 6 对使用的 visual score/threshold 确实早于新 cross-track Gold 冻结；但
   `opposite-team hard reject` 这个组合是在本 development review 后才正式形成的消融，不能把
   整套方法包装为真正 pre-frozen/unseen 结果。
3. team 不能升级为绝对真值：26 个 true-same 中有 3 个当前 team relation 为 opposite。
   硬拒能消掉这次唯一 visual false merge，同时也给未来召回设置错误上限。
4. multi-cue LR 从 pairwise 8/26 same 提到较高直接覆盖，但有 4 个 wrong merge；hard-negative
   图只把它压到 3 个，仍未达到零错门。图约束有用，但不能替代更强的正/负证据。
5. 全 development Gold 上调阈值的乐观 oracle：visual+team 可到 13/26 且直接/闭包均零错，
   all-data multi-cue LR 为 7/26 且零错；两者均同数调参同数评估，明确不可晋升。

输出：`outputs/cross-track-connector-baselines-v1/`：

- `connector_baseline_evaluation.json`
  SHA256=`03aaf20714813f318a25bfd6fe7abfb22c74ba5a60e30825179a6d1a32ab34d5`
- `pair_predictions.jsonl`
  SHA256=`247ff3d2e8a8914cfe7e62346d9b10e9b078f045db83874456c94dba9aa88d36`
- `development_threshold_curves.jsonl`
  SHA256=`84ea91bc618de33e87a394d8948c4000e392d9829ef92b1f2deb1216a2425044`
- `manifest.json`
  SHA256=`fc217906a13fc3f60e6f9aee877128ecd76fd079222bd6027338f5b5e93376d7`

所有结果继续固定 `global_candidate_universe_complete=false`、
`production_change_allowed=false`、`training_allowed=false`、`unseen_claim=false`。下一步应先把
GTA 官方 splitter/connector 作为隔离候选接入相同 Gold 口径；开发候选冻结前不申请 test10。

## 13. GTA 官方 connector 隔离实跑（2026-08-07）

官方来源：`https://github.com/sjc042/gta-link.git`，冻结 commit
`e4d5cc4065ceb1ec3fa9dc7478455f13a8d7f9ca`。没有把 torchreid 或依赖安装进项目环境；只在
`outputs/external-method-audit/` 保存 checksum-bound 官方 source/weight：

- `generate_tracklets.py` SHA256=`e6d5d763f43302c611d5d83c4174025cca14045acd9d234d74567b68acdd5771`
- `refine_tracklets.py` SHA256=`0e928dd507a0a9e39347db986013edb63c144394c4b53bc5d7119ad35cabeac9`
- official OSNet source SHA256=`c7c1c29187d6330f859c91da229271531920464c7011aec13842a086b2263cae`
- `sports_model.pth.tar-60` SHA256=`8d5b2fd8763db34c2aad69810466adf413f0426d9f8119d322227e0e639c5fbd`

从 source candidate 已绑定的原始帧 + bbox 重裁 342 个干净 crop（不是审核页带标记的图），覆盖
126 个 eligible pair 中 57 个 `(game, component)` 节点；component ID 字符串跨场并非全局唯一，
所以所有聚合都必须带 game。CPU 明确冻结为 4 threads/batch16，官方 565/567 层匹配，丢弃的
2 层仅为分类头；输出仍是 feature cache，不训练。

严格重放官方 connector 的 all-instance mean cosine distance，结果：

| GTA 方法 | direct same 正确/错并 | closure same 正确/错并 | closure wrong split | spatial violation |
|---|---:|---:|---:|---:|
| SportsMOT 官方默认 `<0.4` | 26 / 41 | 26 / 77 | 0 | 85 |
| LOO zero-train-merge threshold | 3 / 1 | 4 / 1 | 22 | 0 |
| LOO + 本项目 hard-negative graph | 4 / 1 | 4 / 1 | 22 | 0（blocked=0） |
| all-development oracle | 3 / 0 | 3 / 0 | 23 | 0 |
| post-Gold cross-cue candidate | 8 / 0 | 9 / 0 | 17 | 0 |

GTA distance 排序 AUC=`0.933077`，明显高于现有 frozen visual score 在这批 cross-track Gold 的
`0.847692`，说明 SportsMOT OSNet 有排序信号；但这不等于可用自动 merge：

1. 官方 0.4 阈值在 CBA 上 direct wrong merge=41，做 identity closure 后扩大到 77，绝对不能
   搬进生产。
2. game-disjoint 重新选零训练错并阈值仍在 held games 留下 1 个 wrong merge；spatial graph
   没有阻断它，因为该错并不是现有同帧空间负约束能覆盖的类型。
3. 即使拿同一批 development Gold 做乐观 oracle，zero wrong merge 也只连回 3/26，低于当前
   development-only `frozen visual + team reject` 的 6/26。因此 GTA connector 不晋升。
4. 本轮只精确重放官方特征 + pair distance；没有冒充重放完整 greedy merge distance update、
   full-track `spatial_factor` 或 DBSCAN splitter。splitter 仍需用完整 raw-track observation 做
   单独 Gold benchmark。
5. 两路安全证据具有互补性：GTA oracle 的 3 条 same 与 frozen visual+team 的 6 条只重叠 1 条。
   据此冻结一个**供未来 unseen 首考的开发候选**：保留 frozen visual+team 分支；GTA 只补充
   `distance<=0.22080547279781762`、旧 visual LR 自然判别边界 `<0`、team 非 opposite 的边。
   当前 Gold 上 direct 8/26、传递闭包 9/26、wrong merge=0，比旧 6/26 提升到 34.6%。但是这个
   OR 规则正是看过本批错误后形成，`test10_release_allowed=false`；必须另获用户批准后才能首考。

Feature cache：`outputs/gta-official-feature-cache-v1/`：

- `feature_cache_report.json`
  SHA256=`6d1beaa275d5889fd4e0587936d77d5596f012eeda8179ff771a307d72a06c8c`
- `gta_official_features.jsonl`
  SHA256=`d6e23cbcb2a519e1cc46710158e76d5750b1801c393e888cfd32deac08bc390f`
- `manifest.json`
  SHA256=`3aad083d6e87cd20bddd37c5868901c25b9f1253e02ac1670a14cce7426004f1`

Connector report：`outputs/gta-official-connector-benchmark-v1/`：

- `gta_connector_evaluation.json`
  SHA256=`4754bfa1aa2b7a0314e3827bf8e474ae20c6eac40fa2cd52e0ebb2f3b92f2346`
- `pair_predictions.jsonl`
  SHA256=`afc0cb54b0da3fa0de463bec70c268610b6abd01d6ec9a3e06620bd8e054e0c8`
- `development_threshold_curve.jsonl`
  SHA256=`c11831726774d39579be2df5574329a35ccbef32c40224ba60ef17cfe4b69a4e`
- `manifest.json`
  SHA256=`3783b5803981d5f2cd9fe1ee47ab9ebde94664f06528475a253acf2a305a4003`

全部固定 `production_change_allowed=false`、`training_allowed=false`、
`global_candidate_universe_complete=false`、`unseen_claim=false`、`test10_opened=false`。

## 14. GTA 官方 splitter full-track 实跑（2026-08-07）

本轮不再用 connector 的 342 个端点 crop 近似 splitter，而是从 7 场 Gold 完整读取
7896 observation / 144 raw track / 895 个唯一原帧时间点。每张原帧先与封存
materialization manifest 的 SHA256 对账，再按 Gold bbox 裁剪；feature model 只收到
game/raw/frame/bbox，不收到 component/identity/temporal label。`bb198` 的 RTX 3060 Ti 明确
通过 CUDA Gate，SportsMOT OSNet 全量抽取在隔离目录完成；没有安装或改变项目依赖。

评估严格重放官方 `StandardScaler -> cosine DBSCAN -> noise reassignment -> max_k`，并补上
94 clean temporal pair 单独看不到的完整 component 内部过切门：137 个纯 Gold component 中，
只要 observation 被分到多个 cluster 就算 fragmented component；偏离多数 cluster 的 observation
计 wrong-cut observation。test4 虽没有 clean temporal pair，仍进入 component safety LOO fold。

| 方法 | boundary wrong/true cut | fragmented component | wrong-cut observation | split raw track |
|---|---:|---:|---:|---:|
| 官方默认 `min_len=100, eps=0.6, min_samples=10, max_k=3` | 1 / 4 | 36 / 137 | 2084 / 6607 | 40 / 144 |
| LOO zero-train-wrong-cut 选择 | 0 / 1 | 1 / 137 | 12 / 6607 | 按 fold |
| all-development zero-wrong-cut oracle | 0 / 1 | 0 / 137 | 0 / 6607 | 1 / 144 |

客观结论：

1. 官方默认迁移明显过切：43 条达到 `min_len=100` 的轨中拆了 40 条，137 个纯 component
   切碎 36 个，组件 observation accuracy 只有 68.46%；不能用于 CBA 自动切轨。
2. 如果只看 94 个边界 pair，会得到“LOO 0 wrong / 16 true”的虚假乐观结论；加入完整
   component gate 后，LOO 只剩 1/50 true cut，而且在 held test6 仍切碎 1 个 component、
   错放 12 个 observation。`automatic_split_allowed=false`。
3. all-development oracle 为 `min_len=100, eps=0.8, min_samples=5, max_k=2`，只拆
   `test9 raw 0:4`，恰好命中 `atom-595de595d5620407` different 边界，且当前 137 component
   零碎裂。但该点看过全部 development Gold 才选出，只能作为未来方法候选，不能晋升或释放
   test10。
4. 特征 cache 两次隔离 GPU 抽取的 `features.npy` SHA256 完全一致；最终 evaluator 连续 3 次
   五个输出逐字节一致。观察守恒 7896→7896，questionable held 7 对未进主分。

Feature cache：`outputs/gta-official-splitter-feature-cache-v2/`：

- `features.npy`
  SHA256=`e35fe8b353527dcdc02f5f01e065610ccd8db3beb4a44395ee219704bcecefba`
- `samples.jsonl`
  SHA256=`d44c36758c24af29c2e9f8bb87e0f5e05128b2028b926c8074e822e99fa1b324`
- `feature_cache_report.json`
  SHA256=`0811a8df96e9255649186f260bb36872ca4116347f1afa1df07992938cd2f06f`
- `manifest.json`
  SHA256=`6db9a088ea26b6c616e3da66d49b5665f936af0bb53db85104af19bcd4e5c544`

Splitter report：`outputs/gta-official-splitter-benchmark-v2/`：

- `evaluation_report.json`
  SHA256=`b17fd0dd2108ae5eed953918e2feb2544086813180beb489059e76aa944b7524`
- `official_default_assignments.jsonl`
  SHA256=`b20f7a2288144de6c62f900c5b50d281bc68c7a7af3f2d41deafbe720a09fb78`
- `pair_predictions.jsonl`
  SHA256=`61968d0cd2c3bdbeda738b45b0a8d35b5434bcddebad8fbb1783159caa50551e`
- `parameter_curves.json`
  SHA256=`a37ae9ea6f5b1a66f9f35563b0c0a5b2dc7991327c60767b15561d7d25b884b3`
- `manifest.json`
  SHA256=`639b9a8b78eed8c2b004915d87a1fbcb3b44c2b2f097d4978f3fbb571dda0f99`

配置 SHA256=`ed134cd118d84de3d85f02f09c25a779a6745c14dd6d1da2b4536a44ceb0e010`；
全部固定 `production_promotion_allowed=false`、`training_allowed=false`、
`unseen_claim=false`、`test10_opened=false`。
