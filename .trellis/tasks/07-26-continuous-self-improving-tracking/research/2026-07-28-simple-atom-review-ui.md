# 极简轨迹边界双审页

## 问题

Box-GT/atom-safe 页面同时承担改框、属性、身份和整段 relabel。它适合工程排错，但让用户
只判断遮挡前后是否同人时认知负担过高，也容易把首审信息带入第二审。

## 收敛后的默认流程

- 一次只显示一个边界事件；
- 左右各显示最多 4 张放大的连续 crop，绿框标明目标；
- 只允许 `same_identity`、`different_identity`、`uncertain`；
- 按键 1/2/3 后自动前往未完成案例，支持撤销上次和左右翻页；
- 结果存在内容 checksum 隔离的浏览器命名空间，导出规范 JSONL；
- 公开页面不包含 raw track/frame ID、分数、首审标签或首审备注；
- 私有 manifest 保存 `review_id` 到原事件的映射，用于后续双审分歧对账。

## Window 2 实包

- 输入：14 个 gap 边界 + 8 个 continuous 边界；
- 输出：22 个盲审案例、169 张证据 crop；
- 每侧上下文：最多 4 帧；
- binding SHA256：
  `46cacfe0c823fd6b445112571a6512b7e89413e27ca032863bd3783d4a05d367`；
- 本地包：`atom-safe/simple-review-v1/`（真实比赛 artifact，不提交 Git）。

该页面只降低人工复核成本，不改变 detector、atom builder 或生产 tracking 默认行为。
第二审结果在与私有 manifest 对账并解决冲突前，不得直接进入训练。
