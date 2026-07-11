# Phase D：离线全局关联与人工质检

> task `07-10-offline-global-association`（父 `07-10-cba-production-tracking-roadmap`）。2026-07-11。

## 结论：V1 自动关联 team 改进落地，uncertain 待更强身份特征

D 按路线 1（QA 闭环 + 特征 ablation）推进。结论：
- **team 硬约束是净改进**：砍过合并（9 组→4 组，大组消失），不增误合并。
- **court/appearance 叠 cost 反升 uncertain**（黑盒），停用。
- **uncertain 剩 69% = 同队内球员难分**，osnet 通用域 cos 同队不同人 med=0.682，区分不出，验证 B 阶段结论。
- **回退 per-shot IDs**（prd 回退策略）：V1 不强行自动合并，uncertain queue 保留，待号码 OCR / 专用篮球 ReID 重训（超出 V1 范围）。

## 设计

```text
tracklets (C) + court (Kali H) + team (HSV/LAB) + appearance (OSNet)
  -> tracklet summary (逐帧特征聚合)
  -> candidate graph (跨 shot 边)
  -> hard constraints 剪枝 (同 shot/时间/速度/跨队)
  -> motion cost + ablation features
  -> union-find 合并 + uncertain queue
  -> QA patch log (append-only) -> corrected tracks
```

## 实现

- `tracklet_summary.py`：逐帧聚合 bbox/motion/court/team/appearance。team 逐帧投票多数，appearance 面积×score 加权均值。
- `associate_global_motion.py`：hard constraints（同 shot/时间/速度/gap/跨队）+ motion cost（外推误差）+ ablation（court/appearance 可选）+ union-find 贪心 + uncertain queue。
- `court_project_tracklets.py`：每 shot 抽帧算 Kali H，投 bbox 底中到 court cm。
- `apply_qa_patches.py`：patch log（merge/split/set_global/reject）+ replay → corrected tracks，原始不覆盖。
- `extract_embeddings.py`：OSNet 逐帧 512d embedding（boxmot ReID，GPU）。
- `test_association.py`：synthetic tests（同 shot 互斥/时间/速度/gap/遮挡恢复/ambiguous）全过。

## ablation（GAP_MAX=500）

| 配置 | edges | global_ids | uncertain | 合并组(>=2) | 最大组 |
|------|-------|-----------|-----------|------------|--------|
| motion only | 2422 | 174 | 132 | 9 | 23（gid36）|
| motion+team | 1185 | 192 | 133 | 4 | 2 |
| motion+team+court | 1185 | 223 | 144 | - | - |
| motion+team+appearance | - | - | 140 | - | - |

- team 砍跨队边一半，过合并清零。
- court/appearance 叠 cost 抬 uncertain（黑盒，停）。
- osnet 同队不同人 cos med=0.682 → 区分不出，appearance 硬 filter 也无阈值空间。

## Acceptance（prd）

- [x] synthetic tests 覆盖同帧互斥/跨队禁止/速度越界/遮挡恢复/ambiguous。
- [x] accepted/uncertain/manual 状态及原因输出。
- [x] QA patch 可重放（self-check 过）。
- [ ] ablation held-out 指标：**算不出**（缺跨 shot 身份 GT，promotion gate IDsw/IDF1 无法量化）。
- [x] uncertain 比例统计（69%）。
- [x] 未过 gate 明确回退 per-shot IDs + QA。

## 未解 blocker

- **缺跨 shot 身份 GT**：同球员在 shot1/3/5 是否同一人，无真值。promotion gate（IDsw -30%/IDF1 +3%）算不出。这是 D 自动质量评估的根本缺口，非代码问题。
- **uncertain 69% 真难题**：同队球员区分需号码 OCR 或专用篮球 ReID 重训（B 阶段已证 osnet 通用域无效）。
- court/appearance cost 设计粗（标量速度、叠加而非替代 motion），无 GT 黑盒调参无意义。
- QA 人工成本未统计（飞书传输 SSL 坏 + uncertain 量大，未真实闭环）。

## Deliverable

- experiments：`tracklet_summary.py` / `associate_global_motion.py` / `court_project_tracklets.py` / `extract_embeddings.py` / `apply_qa_patches.py` / `test_association.py`。
- `/tmp/cba_c/`：tracklets_court / court_H / embeddings / tracklet_summary / assoc / team 全产物。

## 下一步

- D V1 收口，回退 per-shot IDs（C 产物）+ uncertain queue。
- 解 blocker 需：① 人工标少量跨 shot 身份 GT；② 号码 OCR 或篮球专用 ReID（超 V1，新任务）。
- E（整场验证 + licensing）。
