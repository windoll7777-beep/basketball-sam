# Window 4 盲选冻结

## 结论

新的 held-out Window 4 在任何 detector 输出或人工答案打开前冻结为 **f740–860**，
共 121 帧。它用于独立检验内线重叠、短断裂和 raw-track 换人边界，不用于继续调
window 2 阈值。

选择输入为 cba-test1 冻结 normalized tracklets，SHA256：
`5fbb6ac742ab2250437b293d5aa32e98965156245ce2254ec056006197db53ec`。
选择报告 SHA256：
`fae1fd6d7190d2681da613f1099d430483f4814287dfcd14b59aab0a08913149`。

## 冻结选择规则

- 候选范围：f551–912；窗口长度：121；stride：1；
- 排除已经打开 Gold 的 f150–550；
- 只读取 `frame_idx`、`shot_id+tracklet_id`、bbox geometry 和 observed `team`；
- IoA >= 0.10 计接触，IoA >= 0.30 计高重叠；
- 按同队接触数、高重叠数、gap 数、track churn、全部接触数、observation 数排序，
  最后用更早 start 做确定性 tie-break；
- 报告明确记录 `labels_used=false`、`review_opened=false`、
  `detector_outputs_opened=false`；
- 同一命令运行两次，输出逐字节一致。

242 个合法候选中，f740–860 的冻结统计为：

- 1,137 个 observation，23 条 raw tracks；
- 400 个接触 pair event，覆盖 120/121 帧；
- 250 个同队接触 event，覆盖 116/121 帧；
- 165 个高重叠 event，覆盖 97/121 帧；
- 38 个 gap event，22 个 track start/end churn event。

这些都是选窗难度指标，不是身份正确率，也不能证明存在多少真实换人边界。

## 冻结后的执行顺序

1. 不改阈值，先运行已冻结 gap v1 与 continuous v1；
2. 保存输出、命令、代码 commit 与 checksum；
3. 输出冻结后才能生成无答案盲审包并进行人工复核；
4. 只在复核完成后计算 held-out precision/recall；
5. `uncertain` 继续安全切分但排除在模型 TP/Gold 之外；
6. GPU KPR Gate 未通过时，不用 CPU fallback，也不让 Window 4 等待 GPU 才推进规则审计。
