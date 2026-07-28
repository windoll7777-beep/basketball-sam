# Experiments 包规范（R&D 阶段脚本集）

> 定位：`courtstate/experiments/` 是 **R&D 阶段脚本集合**——探索性、演进性、与稳定消费者代码并存但**不是稳定路径**。所有探索在 experiments 验证 → 收敛到 `consumers/` 后，旧实验代码保留做对照参考但不再迭代。

---

## 与 consumers 包的边界

```
experiments/                          consumers/
├── 探索性脚本                        ├── 稳定路径
├── 多个版本演进（v2..v8）            ├── 单文件（可能多版本 v9/v10）
├── 硬编码 /tmp 或 /root 路径常见     ├── 路径走 env / argparse
├── print + 实验性 logging            ├── 规范的 print/logging 约定
└── 实验失败可丢弃                     └── 失败前必须回滚
```

**判断规则**：当实验代码稳定、参数收敛、路径规范化后，**迁出**到 `consumers/`。原 experiments 文件保留做对照，但 spec 标注"已迁出"。

---

## 子目录清单

| 子目录 | 行数 | 职责 | 状态 |
|--------|------|------|------|
| `sam3_inference/` | 2 | SAM3 推理策略对比（per-frame vs video-predictor） | 实验中 |
| `sliding_window/` | 7 | patch sliding window 的 7 个版本演进；小目标召回候选路线 | 收敛中 |
| `team_clustering/` | 3 | 队伍聚类工具（full/red/render）；未来输出 `team_id` | 工具集 |
| `court_calib/` | 7 | 球场标定实验（CBA/kali 数据 + mask inpaint）；homography 前置 | 实验中 |
| `jersey_number/` | 4 | 号码 OCR 诊断/多帧叠加/锐化超分/VLM/去模糊 6 路验证 | ❌ 已关闭（负结果） |
| `hota_eval/box_gt/` | 7 | 密集框级身份 GT 准备/修正 UI、append-only correction、回放和光流缺口审计 | 实验中 |
| `hota_eval/track_atoms/` | 11 | raw-track 污染边界排序、reviewed-ledger 原子化和安全审核输入 | 实验中 |

---

## 跨目录决策

### 小目标 / 球 recall

篮球小目标 recall 低时，优先在 `experiments/sliding_window/` 或独立 supervision A/B 脚本里验证切片方案；不要直接改 `consumers/rfdetr_botsort_run.py` 主路。

升级路径：

1. 实验脚本证明 recall 提升。
2. 参数收敛到 ≤5 个。
3. 输出仍兼容 `tracks.jsonl`。
4. 再迁到 `consumers/`。

### 球队聚类

`team_clustering/` 只能产出队伍属性，不能改变对象类别。未来接入主路时写 `team_id` / `team_score`，不写 `cls=player_red`。

### 战术板依赖

`tactics_board.py` 的可信输出依赖稳定 court keypoints / homography。`court_calib/` 未收敛前，不要在 consumers 里扩大战术统计范围。

---

## Pre-Development Checklist

修改 `experiments/` 下任何文件之前，**必读**：

1. 本文件 + 对应子目录的 layer spec
2. `../../spec/consumers/scripts/index.md` — 消费者代码规范（实验代码迟早要迁过去）
3. `../../spec/guides/spec-layout-thinking-guide.md` — 避免 layer 错放根目录
4. `../../spec/guides/code-reuse-thinking-guide.md` — 写新工具前先搜是否已有
5. 上一任务的 `prd.md`（`.trellis/tasks/`）—— 看相关历史决策

---

## Quality Check

提交前自检：

- [ ] 路径硬编码已标注（`/root/autodl-tmp/` 或 `/Users/d0ng/...`），issue 链接到后续规范化 PR
- [ ] 若是 `sliding_window/` 新增版本 → 已更新 `sliding-window/index.md` 演进表
- [ ] 若是 SAM3 策略改动 → 已对照 `consumers/sam3_run_v9/v10.py` 决定是否迁出
- [ ] `print()` 用于状态行（带 `flush=True`）；调试 `print("DEBUG: ...")` 必须删
- [ ] 跨文件共享依赖（如 `CourtDetector`）写在文件顶部 import 块，并加注释说明来源
- [ ] 不在 experiments 写固定测试——实验代码可被丢弃；只在"即将迁出到 consumers"时再补测试

---

## 何时从 experiments 迁到 consumers

满足以下**全部**条件时考虑迁出：

1. 脚本连续 3 次以上运行结果稳定（无随机性差异）
2. 输入/输出路径规范化（无硬编码 `/Users/...` 或 `/root/...`）
3. 参数收敛（argparse 或 env 固定集合）
4. 已写最小测试或 smoke test

迁出步骤：
1. 在 consumers 创建新脚本（参数 + 路径规范化）
2. 跑 smoke test，对比输出与 experiments 原版
3. 在 `experiments/<subdir>/index.md` 加"已迁出"标注
4. 不删 experiments 原文件（保留做对照）

---

## 何时更新本规范

- 新增/删除子目录 → 更新子目录清单表
- 跨包边界规则变更（如 consumers 迁入新领域）→ 更新边界说明
- "实验 → 稳定" 流程规则变更 → 更新迁出条件
