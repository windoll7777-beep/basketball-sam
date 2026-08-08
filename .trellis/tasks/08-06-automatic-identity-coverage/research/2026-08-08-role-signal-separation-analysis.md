# Role 拒识信号分布分析（2026-08-08，28 负样本校准前置）

## 目的

用 5 场 role Gold（271 标注 / 28 裁判负样本 / 19 unknown）做无参数信号分布分析，
判断现有可观测信号能否区分 player vs 非球员。不训练分类器（样本太少 + 禁止学习型外观路线）。

## 1. 信号候选与可用性

每个 role 标注对应一个 observation（bbox + frame + tracklet）。可观测信号：

- bbox 高度 / 宽高比
- detector score
- 是否触帧边界
- 同帧球员数（真实，从 production-tracklets 算）
- deterministic Lab features（component-sample 粒度，逐 obs 缺失，不可用）
- court_x/court_y（**全 None，不可用**）
- team evidence（A/B，但裁判多为 missing）

## 2. 按 role 分组的信号分布

| role | n | h_med | score_med | touch% | real_sf_med |
|---|---:|---:|---:|---:|---:|
| player_candidate | 224 | 162 | **0.920** | 2.7% | 8 |
| non_player_candidate | 28 | 138 | **0.829** | 10.7% | 9 |
| unknown | 19 | 130 | 0.694 | 21.1% | 8 |

## 3. 关键负面结论（必须诚实报告）

### 3.1 同帧球员数无信号（纠正初始假象）

初始用 review 包内 co-occurrence，裁判同帧中位=0（看似强信号）；但那是包内假象——
候选 tracklet 的帧常只有它一个 obs 被裁进包。用 production-tracklets 算**真实同帧球员数**后，
裁判中位=9、球员=8，**无分离**（裁判出现时场上球员反而更多）。

**结论：不能靠"孤立出现"判裁判。**

### 3.2 detector score 分布重叠，无零错阈值

score 阈值扫描（低 score = 非球员嫌疑）：

| thresh | player 误标% | 裁判召回% | unknown 召回% |
|---:|---:|---:|---:|
| 0.90 | 19.6% | 78.6% | 84.2% |
| 0.86 | 12.9% | 57.1% | 68.4% |
| 0.82 | 10.7% | 46.4% | 63.2% |
| 0.80 | 8.9% | 35.7% | 63.2% |

player score 0.383–0.930，裁判 0.526–0.918，**严重重叠，无零错阈值**。
score 更像"是不是误检"的信号（unknown 最低 0.694），不是"是不是裁判"的信号。

### 3.3 bbox 高度/宽高比/触边信号弱

裁判偏小（138 vs 162）、触边略多（10.7% vs 2.7%），但分布重叠大，单独不足以区分。

## 4. tracklet 级角色一致性

多 obs 候选 tracklet：73 纯角色 / 3 混合（test9 t17、test9 t6、test6 t17）。
绝大多数 tracklet 整轨同角色，支持"tracklet 级判 role"对多数情况有效；但 3 个混合证明
**不能全按 tracklet 假设 role**，仍需逐观察（与 SESSION_HANDOFF §8 决策矩阵一致）。

## 5. role 拒识校准的前置依赖（未到位）

本分析证明：**现有可观测信号（bbox 几何 + score + co-occurrence）不足以零错区分 role**。
要建可校准的 role 拒识门，需要联合多证据，但关键依赖缺失：

- **court 坐标**：5 场 Gold 的 court_x/court_y 全 None。裁判/场边的位置特征（边线、中圈、
  场外）是最强 role 信号之一，但没有 court 坐标无法提取。这是 role 拒识的最大前置缺口。
- **颜色/纹理证据**：未从 crop 提取裁判服色 vs 球衣色差异。
- **样本量**：28 负样本分 5 场，LOO 的 held-out 场仅 2–10 个负样本，统计不稳健。

## 6. 结论与下一步

- role Gold（271 标注 / 28 负样本）本身是有价值的开发 Gold，但**当前信号不足以校准生产
  role 拒识门**——这印证 SESSION_HANDOFF §7 A1 的判断：role 需要联合 detector class、
  pose 区域、颜色 outlier、roster 冲突、court 共现等多证据。
- 下一步 role 拒识要推进，**必须先补 court 坐标**（让位置信号可用）和颜色证据；
  否则只能停留在 advisory。
- 本分析为 ad-hoc 脚本输出；后续若要用，应固化成 checksum-bound evaluator
  `evaluate_role_signal_separation.py`（绑定 role Gold + tracklets，输出 separation 报告）。
- 全程 `test10_opened=false`，未改 production 默认。
