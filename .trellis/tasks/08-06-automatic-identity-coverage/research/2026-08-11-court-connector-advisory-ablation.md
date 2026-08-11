# Court advisory 对 connector 的实际增量（2026-08-11）

## 范围

- owner eligible Gold：126 对。
- 有 v46 court 的 test5–9：96 对。
- 两侧 component 都能找到 usable inside court endpoint：89 对
  （18 same / 71 different）。
- 输出：`outputs/court-connector-advisory-diagnostic-v1/`，manifest 绑定 owner
  Gold、原 pair predictions 和五场 court manifest。

## 证据信号

以两 component 时间上最接近的 usable court observation 计算所需速度：

- same：median 1.6715 m/s，max 7.518 m/s。
- different：median 2.119 m/s，max 219.295 m/s。
- 8 m/s 仅作为物理可达性诊断，不是从当前 Gold 校准的 promotion 阈值。

分布高度重叠：court 能发现少量明显物理不可能边，但不能单独判断同人。低速 different
很多，因此“court 可达”绝不能作为 positive edge。

## without / with court

对已有 predicted-same edge 仅施加 `speed<=8m/s` advisory reject：

| method | without court (same/wm/ws) | with court (same/wm/ws) | 变化 |
|---|---|---|---|
| frozen proxy + team reject | 3 / 0 / 15 | 3 / 0 / 15 | 无 |
| LOO multi-cue pairwise | 9 / 3 / 12 | 9 / 3 / 12 | 无 |
| structural continuation | 23 / 15 / 10 | 22 / 14 / 10 | 阻断 1 条 wrong merge |

## 结论

当前 v46 court 对安全 visual/team baseline 的边际增量为零；它没有改善 6/26 的低覆盖
瓶颈。不可为了“用上 court”把它接成 hard constraint，也不可用低速作为 positive。
保留为 advisory 诊断字段，global graph 首版优先解决完整候选范围、team/role/number
Gold 与约束求解；court 只在明显物理不可能时提供软拒绝证据。

## Owner 要求后的追加 tuning

进一步允许放宽 visual 分数，但每条边仍需：

1. team relation 不是 opposite；
2. 按 visual score 从强到弱确定性排序；
3. 合并前检查整个 component closure，不得触碰 716 对 spatial hard negative；
4. 分别比较不使用 court 与只接受 `speed<=4m/s` 的 court advisory 版本。

round threshold 扫描：

| visual threshold | closure same | closure wrong merge |
|---:|---:|---:|
| -0.70 | 8/26 | 0 |
| -0.65 | 9/26 | 0 |
| -0.60 | 9/26 | 0 |
| -0.55 | 9/26 | 0 |
| -0.50 | **10/26** | **0** |
| -0.45 | 10/26 | 1 |
| -0.40 | 11/26 | 1 |

`-0.50` 下 constraint graph 接受 10 条 same edge、阻断 3 条会造成空间互斥
closure 的候选。without court 与 with court(4m/s) 均为 **10/26、wrong merge=0**，
所以 court 没有贡献增量；真实提升来自 visual 门放宽并由全局空间约束兜底。

该点是在当前 owner Gold 上扫描得到，属于 post-Gold development oracle。它比此前
post-Gold GTA 组合 closure 9/26 多 1 对，但不能称 LOO/unseen/calibrated。可将
`visual<=-0.50 + team reject + spatial constraint graph` 冻结为下一份未见开发材料的
候选，若下一评估出现任一 wrong merge 立即回退到 6/26 安全基线。

## 根因追查：为什么简单 court gate 不生效

原实现只问“从 A 末点跑到 B 起点是否小于速度上限”。这类 boolean reject 与 visual
baseline 已选出的强边高度重合，因此 baseline 的 3 条同人边全部本来就物理可达，court
没有任何机会改变结果。

更细的 motion 特征审计：

| court 特征 | lower=same AUC |
|---|---:|
| endpoint required speed | 0.653 |
| 5 点线性外推 residual | 0.684 |
| velocity difference | 0.406 |
| direction cosine | 0.507 |

线性速度/方向失败的原因也明确：v46 H 约 25px 关键点误差与 bbox foot 抖动经逆投影后会
放大为数米，same pair 的外推 residual median 仍约 279cm，不能当 hard continuity。
短 gap 的 endpoint speed 更有信息，但不同球员同样可能物理可达。

## 让 court 真正进入模型

不再把 court 只做末端 boolean reject，而是把：

- `log1p(min(required_speed_mps, 20))`
- `court_available`

作为 soft feature 加入原 11 维 multi-cue LR；缺失只用 training fold court-speed
中位数填补，并单独带 availability，仍按 7 场 LOO、train fold 零错并阈值评估。

结果：

| 方法 | direct same | direct wrong merge | wrong split |
|---|---:|---:|---:|
| 原 LOO multi-cue | 8/26 | 4 | 18 |
| LOO multi-cue + court soft feature | **11/26** | **2** | **15** |

说明 court **不是无效**：它在严格 LOO 下把 same 覆盖 +3、wrong merge -2。问题是仍未达到
零错并门。两个剩余 wrong merge 都集中在 test6，team relation=same，所需 court speed
也合理；它们不是 court 能单独排除的“瞬移”。

再接 spatial hard-negative constraint graph 会阻断 1 条 true-same，却保留这 2 条
wrong merge，closure 为 10 same / 2 wrong merge。因此当前正确用法是：

1. court speed 进入 soft ranking，证明并保留其增量；
2. court unavailable/outside 不作负证据；
3. 不用 noisy velocity/direction 作 hard gate；
4. 最后 2 个错并必须靠更强 number/role/appearance 或新的真实约束解决，不能继续压
   court 阈值硬切，否则先伤 true-same。

## 正式固化与复现

`evaluate_cross_track_connector_baselines.py` 已正式消费 checksum-bound
`court_pair_diagnostics.jsonl`，不再依赖一次性 inline 分析。配置冻结：

- speed 先 clip 到 20m/s，再取 `log1p`；
- unavailable pair 用当次 training fold 的 available log-speed 中位数填补；
- availability 单独作为特征，held game 不参与填补或标准化；
- court 只参与 soft LR score，缺失不拒边，spatial hard negative 仍是独立约束；
- 输出目录：`outputs/cross-track-connector-baselines-with-court-soft-v1/`。

正式报告复现：

| 方法 | direct same | direct wrong merge | closure same | closure wrong merge |
|---|---:|---:|---:|---:|
| 原 11 维 LOO multi-cue | 8/26 | 4 | 9/26 | 6 |
| LOO multi-cue + court soft | **11/26** | **2** | **11/26** | **2** |
| + spatial constraint graph | **10/26** | **2** | **10/26** | **2** |

因此“让 court 有效”的正确含义已落实为：它确实改善排序和 LOO 覆盖，而不是强行把它
升级成身份裁决。剩余两条误合并均在 test6；两者同队、同镜头、短 gap，court speed
分别为 1.722m/s 与 1.321m/s，属于物理可达的不同球员，必须交给号码/角色/更细局部
外观证据。当前推荐基线不变，仍为 6/26、wrong merge=0。
