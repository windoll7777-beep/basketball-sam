# CBA 时序身份训练交接（2026-07-30）

## 交接结论

当前数据只能用于 `development_audit`，不能训练、调生产阈值或冒充 Gold。下一步先实现
训练就绪 Gate；Gate 未通过时不得创建训练命令，也不得继续围绕 generic KPR 阈值做优化。

## 已落地的 CBA-only 数据合同

- 基线提交：`97de218`（CBA 范围 Gate）、`f240860`（CBA 同时互斥难负样本）。
- v2 config：
  `/Users/zhangwendong/.codex/visualizations/2026/07/17/019f6da6-2357-7780-86ae-fb0ea1133e37/crossgame-temporal-identity-benchmark-seed-v2-config.json`
- v2 artifact：
  `/Users/zhangwendong/.codex/visualizations/2026/07/17/019f6da6-2357-7780-86ae-fb0ea1133e37/crossgame-temporal-identity-benchmark-seed-v2`
- config SHA256：`8ba5b0e9c49fb25b63098c91ea6b03a6c0d0d6b4ba27cab39c4240725dec903b`。
- manifest SHA256：`e19646707120b45bf5cbb321d8ab3ceadcdff8dccb0fce7616b89567937b88d7`。
- v2 明确写入 `competition=CBA`；builder 要求顶层 `schema_version=1`、
  `competition=CBA`、非空 sources，其他联赛失败关闭。

v2 共 2 场、19 pairs（17 same / 2 different）、220 samples、38 sequences。两个 game 都是
`development_audit`；`gold_eligible=false`、`training_allowed=false`、
`production_change_allowed=false`。经 final identity-atom 与每侧至少 4 帧的 Gate 后，
hard-negative pairs 为 0；长度 Gate 前也只有 1 个 candidate。

## 可复用但仍不可训练的难负样本

CBA3 同时组件 benchmark v2：

- artifact：
  `/Users/zhangwendong/.codex/visualizations/2026/07/17/019f6da6-2357-7780-86ae-fb0ea1133e37/crossgame-cba-test3-v1/impure-localization-v1/simultaneous-component-benchmark-v2`
- evaluation：上述目录下 `gpu-run-v2/evaluation.json`。
- package manifest SHA256：
  `db8a124c048c60cba5948718d9acecd21c3cb2b59f5e186f999814f646d6c1f8`。
- evaluation SHA256：
  `b9c72d6c21ef6e13d6b1fd133a840b1ed0a27fab30137f7784bd46d09feceaaa`。
- 24 pairs（9 same / 15 同队同时互斥 hard negative）、237 samples；pose/KPR prompt
  237/237。质量加权 KPR rank AUC 为 0.844444，但 15 个 different 有 11 个落入 same
  距离范围，9 个 same 有 3 个落入 different 范围，`threshold=null`。

这些 component 来自单轮人工审查的 provisional lineage，仍然
`training_allowed=false`，只能证明“已有困难样本且 generic KPR 不够”，不能作为训练 Gold。

## 当前缺口

1. 只有两场 CBA，没有第三场，不能做 game-separated train/tune/test。
2. 全部数据都是 development audit，没有独立双审 Gold，也没有冻结 test。
3. 两场 seed 在 atom 与长度 Gate 后没有可用 hard negative，类别和难度不满足训练/评估。
4. CBA3 同时组件虽有 15 个同队 hard negative，但 provenance 仍是 provisional single review。
5. 现有 sequence 每侧允许 4–8 帧；目标 temporal attention 需要验证 8–16 帧的数据覆盖。
6. 当前 inventory 不是可训练 dataset，禁止按 pair 随机切分或把已看过指标的数据当 test。

## 下一位 agent 的唯一首要实现

新增 `audit_temporal_identity_training_readiness.py`，只读取 checksum-bound 的 CBA benchmark
package，输出确定性的 fail-closed readiness report。它只审计，不训练、不改 label、不打开任何
权限。至少实现以下 Gate：

1. 所有 package 与 source 都必须显式为 `competition=CBA`，输入/输出 checksum 完整闭环；
2. 至少 3 个按比赛隔离的 game，并且显式分配 train/tune/test；同一 game 不得跨 split；
3. 开放训练的数据必须达到指定 Gold/review tier，`development_audit` 与 provisional
   single-review 一律不合格；
4. 检查 identity、sample、frame、sequence 与 provenance 的跨 split 泄漏；
5. tune/test 都必须同时含 same 与同队 hard-negative，不得只看总体类别数；
6. 报告每侧 8–16 帧的 readiness；4–7 帧可保留审计，但不能声称目标模型数据就绪；
7. 任一输入仍为 `training_allowed=false` 时，报告必须保持 not ready，不能由汇总器反向
   打开源权限；
8. 输出目录已存在时拒绝覆盖，独立双跑必须逐字节一致。

## 必须补的测试

- 非 CBA、competition 缺失；
- package/manifest/checksum tamper；
- 只有 2 个 game；
- 全部为 development audit；
- source 的 training flag 为 false；
- 同一 game、identity、sample 或相邻帧跨 split 泄漏；
- tune/test 缺 same 或缺同队 hard negative；
- 只有 4–7 帧而不满足 8–16 目标；
- CLI 失败码、已有输出目录、独立构建逐字节一致。

Gate 实现并证明当前数据 `not_ready` 后，才设计 temporal model/data loader。先补第三场 CBA、
独立双审 Gold 和 game-level 冻结 split；不要训练当前两个 package，不要继续调 generic KPR
生产阈值，也不要把私有 label 上传 bb198。

## 运行边界

- 远端重任务只用 bb198 GPU；GPU Gate 失败就停止，不允许 CPU fallback。
- bb198 CPU 保持低并发（默认 2–4 workers，实际视频物化优先 1–2 threads）。
- 不重启 EasyTier。
- 当前交接不需要远端运行；先在本机完成 readiness audit 和单元测试。
