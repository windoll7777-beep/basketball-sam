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
