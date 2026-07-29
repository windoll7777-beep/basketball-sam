# Window 4 whole-track 完整性普查

## 为什么从 boundary candidate 转到 whole-track

Window 4 的 13 个冻结 detector candidates 已完成单轮盲审，但 12 个是 same、1 个
uncertain，没有 confirmed different。这个结果只能证明 candidate precision 为 0%，
不能说明 detector 是否漏掉 non-candidate 身份污染，也不能计算 recall。

连续 detector 在窗口内评估了 838 个连续 split。逐 split 人工审核既低效，也会让使用者
在大量几乎相同的帧对中疲劳。新流程先按人类实际观察方式播放每条 raw track 的完整绿框
序列，做全轨迹纯度普查；只有标记为 impure 的轨迹才进入边界二分定位和第二审。

## 冻结规则

输入：

```text
gold0-cba-test1-w4-f740-860/inputs/tracklets.normalized.jsonl
gold0-cba-test1-w4-f740-860/frames-cv2-q95/
```

窗口固定为 f740–860。选择规则只有：raw track 在窗口内至少有 2 个观察。构建器不接收
detector report、人工标签、team 或 feature score；因此 candidates 和 non-candidates
都在整段序列中被观察。

Window 4 实际统计：

- 活跃 raw tracks：23；
- 可审核 tracks：19；
- 排除短轨迹：4，均因观察不足，保持 unknown；
- 公开逐帧 observations：1133；
- 序列中的断帧提示：38；
- 单条最少/最多 observations：3 / 121。

## UI 与隐私边界

每题只显示一条匿名 raw track 的 720×540 绿框序列，支持：

- 自动播放、暂停；
- 拖动时间轴；
- 左右逐帧；
- 4 / 8 / 12 fps；
- `pure_track`、`impure_track`、`uncertain` 三按钮；
- 撤销、自动续题和 JSONL 导出。

序列中发生 raw-track 观察断裂时只显示 `GAP BEFORE`，不显示具体帧号或缺失时长。
公开 HTML/JSON leak scan 确认不含 raw track/frame ID、team、detector output 或 score。
track key、源帧和 box provenance 只保存在 `private_manifest.jsonl`。

## 冻结 artifact

主包：

```text
gold0-cba-test1-w4-f740-860/track-integrity-review-v1/
```

独立重复包：

```text
gold0-cba-test1-w4-f740-860/track-integrity-review-repeat/
```

- binding SHA256：
  `ec8f7a786c1f03db075cb43d07bfb516ef5f953d9b37eed689edcd9d795b2ebc`；
- manifest SHA256：
  `7768c61e2915537c71f8503c349d30f7f5ccbca5873d5dc84ca18690ec6a587b`；
- evidence tree SHA256：
  `495dadf1968c558704acc5d1a70a64184228906a19b05292c989dc06f1e62aae`；
- 两次独立构建整目录 `diff -qr` 无差异；
- evidence importer 会重新校验 HTML、公开/私有 manifest 和全部 1133 张 crop；任意 crop
  改动都失败关闭。

## 指标边界与后续

第一轮 owner review 仍是 provisional：

- `pure_track` 只表示本轮未观察到换人，不直接成为训练真值；
- `impure_track` 表示轨迹内至少存在一个待定位身份污染区间；
- `uncertain` 保持 unknown；
- track-level 结果不能直接计算 boundary recall；
- 不改变生产关联，也不启动自训练。

收到 19 条导出后，先生成 impure-only 定位包，用二分/分段证据定位具体边界；随后做独立
第二审。只有定位后的 same/different/uncertain boundary ledger 才能与冻结 detector
candidates 对账，给出真实 TP、FP、FN 和 recall。

## Owner 导入结果

owner 导出文件已通过以下校验：

- 19/19 review IDs 精确覆盖；
- review order 为 1–19 且唯一；
- binding 与冻结包一致；
- evidence tree 未被修改；
- 原始提交按字节归档。

结果：

- `pure_track`：16；
- `impure_track`：2；
- `uncertain`：1；
- eligible tracks：18；
- provisional track purity：88.89%；
- boundary recall：仍为 `null`。

归档：

```text
gold0-cba-test1-w4-f740-860/results/owner-track-integrity-v1/
```

## Impure candidate 冲突定位

对两条 impure track 与冻结 gap/continuous reports 对账后，两条都各自存在一个 continuous
candidate；没有“impure but no candidate”的 unresolved track。上一轮 candidate-only
短帧对审核中，这两个点分别被标成 `uncertain` 和 `same_identity`，因此当前问题是证据
展示/裁决冲突，而不是直接证明 detector 漏报。

选择器只在 whole-track impure 标签已打开后运行，因此输出明确标记：

```text
label_informed_selection=true
held_out_evaluation=false
```

selection：

```text
gold0-cba-test1-w4-f740-860/impure-boundary-selection-v1/selected-candidates.json
```

- impure tracks：2；
- selected candidates：2；
- tracks with candidates：2；
- unresolved impure tracks：0；
- selection SHA256：
  `f0bf233ed7d64900c87c3f2947d93c4d7123f07102677532032361cc5918677e`。

聚焦裁决包：

```text
gold0-cba-test1-w4-f740-860/impure-boundary-review-v1/
```

- 2 题，每侧 6 张放大连续帧；
- binding：
  `27e45de6a1ac40c6b695731036ef6f6a2667fd222030d95e544adfb7fbec3d87`；
- manifest SHA256：
  `9fe8e823dd2597e5eda9d5744713c4299c03eeac2d1c0474221f75d488a17a06`；
- 独立重复构建逐字节一致；
- 公开页不含 track/frame ID、score、team、detector outcome 或旧审核答案。

该轮若确认 `different_identity`，仍只代表定位到至少一个 candidate boundary。后续必须按
保护带切分并对左右 atom 重新做 whole-atom purity review；只有所有派生 atom 均为 pure，
且 uncertain scope 被排除后，才能量化该 reviewed scope 的 boundary recall。

## 聚焦裁决结果与 atom 派生

owner 完成 2/2 聚焦裁决，binding、ID、顺序和输入 checksum 全部通过：

- raw track `0:46` candidate：`different_identity`；
- raw track `0:71` candidate：`uncertain`；
- confirmed localized tracks：1；
- still unlocalized by exact identity label：1；
- boundary recall：仍为 `null`。

`uncertain` 不会被强制改为 different，但按 identity-safe 规则仍触发安全断开。localized
atom builder 对两条边界使用 stable anchors；anchor 之间的原始观察不进入任何 atom：

- f750–753：4 个 unknown-transition observations；
- f851–854：4 个 unknown-transition observations；
- 合计：8。

派生 artifact：

```text
gold0-cba-test1-w4-f740-860/localized-atoms-v1/
```

- source tracks：2；
- split boundaries：2；
- derived atoms：4；
- derived observations：44；
- atom observation counts：10、9、19、6；
- `localized_atom_tracklets.jsonl` SHA256：
  `21144e60f98fbb88919fdcfaeda770bc8365510e03c249101c698c6bc412d0c6`；
- `unknown_transitions.jsonl` SHA256：
  `2c4f48c5770635bd9893be7dde26c5203b35e1a83cd6950e070396389a4020d4`；
- manifest SHA256：
  `52694799973817007707a505d2d08f7d6112fca9626ebad7fe182ea157f7e5dc`；
- 独立重复构建逐字节一致；
- 所有派生 atom 仍为 `identity_eligible=false`。

whole-atom purity 复验包：

```text
gold0-cba-test1-w4-f740-860/localized-atom-purity-review-v1/
```

- 4/4 atom 入包，无短 atom 排除；
- binding：
  `5b28c4de726834f4112db9249b9de72fc18ed5dcbd0394106385d61db7b84f14`；
- evidence tree：
  `201837f72be738e11c80c8f7d54dfa433aadf2e3b42f74f6081b8afeaee50a20`；
- manifest SHA256：
  `33a5e19a9b9a399878ed148914e45887a1ae9cc868cbbaf7fab8bfdb31978001`；
- 公开页不含 source track、atom ID、帧号或 boundary label；
- 独立重复构建逐字节一致。

下一 Gate：4 个 atom 全部为 `pure_track`。若任一 atom 仍 impure，则继续在该 atom 内粗到细
定位；若 uncertain，则保持 ineligible。即使全 pure，`0:71` 的边界身份关系仍是 unknown，
只能报告安全污染覆盖，不能冒充 confirmed different boundary Gold。
