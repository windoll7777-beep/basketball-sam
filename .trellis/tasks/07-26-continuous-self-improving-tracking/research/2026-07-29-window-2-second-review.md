# Window 2 轨迹边界第二审导入

## 原始提交校验

- 文件：`atom_boundary_second_review.jsonl`；
- SHA256：`dc403b4ec5dcf07a2fab78920d169905016c688d6c272e197c2cd97152f7983e`；
- 22/22 题，22 个唯一 `review_id`，无缺失、无额外项；
- review order 1–22 完整，schema version 1；
- binding：`46cacfe0c823fd6b445112571a6512b7e89413e27ca032863bd3783d4a05d367`；
- 第二审分布：16 same、4 different、2 uncertain。

## 双审对账

- 一致：18；
- 分歧：4；
- 分歧题号：5、8、13、18；
- 题 5/13 为首审 same、第二审 different；
- 题 8 为首审 same、第二审 uncertain；
- 题 18 为首审 different、第二审 uncertain。

分歧不自动选择任一审。用于 atomization 的保守 ledger 将四项解析为 `uncertain` 并
断开，防止身份污染；四项均保持 `gold_eligible=false`，进入单独盲审裁决队列。
原始用户提交按字节归档，并在 manifest 中记录输入和全部派生产物 checksum。

保守 ledger 重放后，1114 行输入得到 25 个 identity-unassigned atom、1108 个稳定行和
6 个 unknown transition 行；此前首审 ledger 为 22 个 atom。新增的 3 个切分来自第二审
对首审 `same_identity` 的否定，符合“有分歧先断开、不强连”的安全策略。

四题盲审裁决包位于 `atom-safe/disagreement-review-v1/`，binding SHA256 为
`153b7063707d97c6d7a8e0843c7a81cb0f6fbe92dfd201b1abe46c62fa69d857`。

## 分歧裁决结果

- 提交 SHA256：`b0fa2e2b509449e63cbb4a1416f37dd86942975bfd550fd21c8458b79864e324`；
- 4/4 题、ID/顺序/binding 完整；
- 原题 5、8、13 裁决为 `different_identity`；
- 原题 18 仍为 `uncertain`；
- 最终分布：16 same、5 different、1 uncertain；
- 21 项 `gold_eligible=true`，最后一项继续 split 且禁止进入训练。

裁决不会改变保守 atomization 的切点数：最终仍为 6 个边界、25 个 atom 和 6 行
unknown transition；它只把其中 3 个分歧从临时 uncertain 提升为明确 different。
