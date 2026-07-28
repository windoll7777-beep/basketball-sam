# Window 4 单轮盲审候选精度审计

## 完成态

用户完成 f740–860 candidate-only 匿名包 13/13 题。导出文件 SHA256：
`062fd18551b39f6a3a41c5dfcd567c15c9290fff056d3970c8e569bc57d7e59d`；
source binding 与冻结包一致：
`d6148bb3dbb730845918fba77a445fc162922f9d43b14ac5f41aaa8fc8e8c86b`。

导出标签：

- 12 `same_identity`；
- 0 `different_identity`；
- 1 `uncertain`。

13 个 review ID 唯一、review order 完整、schema keys/标签/binding 均通过严格校验；
提交文件在结果目录中按原始字节保存。两次独立导入的整个结果目录逐字节一致。

## 指标

这是单轮 candidate-only 盲审，不是完整 Gold：

| detector | reviewed | eligible | TP | FP | uncertain excluded | candidate precision | recall |
|---|---:|---:|---:|---:|---:|---:|---:|
| gap v1 | 3 | 3 | 0 | 3 | 0 | 0% | 未定义 |
| continuous v1 | 10 | 9 | 0 | 9 | 1 | 0% | 未定义 |
| 合计 | 13 | 12 | 0 | 12 | 1 | 0% | 未定义 |

审计报告 SHA256：
`fded69c62d0c205aa4f50f2c7fa0e1e9b42e7a54c6d115734222dce4d86b6771`；
manifest SHA256：
`5202c4d3b5116919dbea42d64ae308f07f86aabae1a81e5a83afeb27fa0188ff`。

`uncertain` 没有被算作 TP 或 FP。non-candidate 尚未复核，所以两个 detector 都只能
报告 candidate precision，不能报告 recall、F1 或完整 held-out identity accuracy。
报告明确写入 `provisional_single_review=true`、`gold_eligible=false`、
`production_change_allowed=false`。

## 误报集中性

gap 的 3 个 FP 中：

- 2 个由 observed-team flip 触发；
- 2 个由 jersey-colour change 触发；
- 其中一个同时含两种理由。

continuous 的 10 个候选中：

- sustained observed-team flip：8 个，其中 7 FP、1 uncertain；
- stable-window colour change：6 个，其中 5 FP、1 uncertain；
- raw track `0:60` 连续报 5 次，5 次全部是 FP；
- raw track `0:61` 报 2 次，2 次全部是 FP。

这说明主因不是阈值略偏，而是信号语义错误：遮挡、框串扰、同队接触和转播色彩变化
会让同一球员的 observed team/torso histogram 抖动，规则把这些抖动反复解释成换人。

## 决策

1. gap v1 与 continuous v1 继续 advisory-only，不自动切轨、不进入生产；
2. 停止在颜色/observed-team 规则上加权或回调 Window 4 阈值；
3. 本窗不因 0 TP 强行制造 positive，`uncertain` 继续安全断开但不进入 Gold；
4. 下一条有信息量的模型验证是 GPU temporal endpoint/body-part feature；bb198 的
   NVIDIA module/userspace mismatch 未恢复前不 CPU fallback；
5. 如果需要完整 recall，另建 raw-track 完整性/非候选 Gold 审核，不能用这 13 题反推；
6. 高风险 Gold 的最终数字仍需独立复审，本单轮结果只作为明确的停止/否证证据。
