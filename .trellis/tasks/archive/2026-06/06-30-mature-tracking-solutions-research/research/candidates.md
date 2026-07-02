# 成熟视频追踪方案调研 — 候选清单

> 调研日 2026-06-30。来源：gh API repo 元数据 + README 关键段。firecrawl/WebSearch 当日挂了，结论基于领域知识 + repo 活跃度交叉验证。

## 结论先行（TL;DR）

**没有现成成熟方案能直接消灭你的 player id switch。** 所有篮球/体育 repo 的 tracking 层都在用同一批通用 tracker（ByteTrack / DeepSORT / BoT-SORT），id switch 是关联算法的结构性盲区，换哪个 repo 都绕不开。真正有增量价值的只有两类：**(A) 更强的关联/ReID tracker**（OC-SORT、Hybrid-SORT、StrongSORT，作为 boxmot 的对照或替代）和 **(B) 端到端参考工程**（abdullahtarek 那套，验证你当前架构方向对、但 tracker 天花板一致）。

你的负结果路线（team clustering、号码 ReID、场地约束）在这些 repo 里**同样没有解**——它们要么没做，要么也卡在同样的地方。

---

## 主池：体育专用 + 可复用 RF-DETR 方案

### 🏀 abdullahtarek/basketball_analysis — 173★, MIT, 2025-05 活跃
**判断：值得试（作参考工程，非 tracker 替代）**

- 技术栈：YOLOv8 detector + ByteTrack/DeepSORT + YOLOv8 court keypoint + homography + zero-shot team + possession/speed/distance。
- **这几乎就是你当前架构的“成熟版镜像”**：检测→tracking→场地标定→分队→指标，全链路工程化。
- 对你的价值：
  - ✅ 验证你方向对（RF-DETR+tracker+keypoint+homography+team 是正路）。
  - ✅ possession 估计、speed/distance 在真实单位（英尺）的实现可抄。
  - ✅ court keypoint 训练 + homography 的工程封装比你 `court_keypoint_calib.py` 完整，可对照优化。
  - ❌ **tracker 仍 ByteTrack → id switch 天花板和你一样**，不会因为换这套就变好。
  - ❌ zero-shot team 分类和你 team_cluster 同层，救不了 id。
- 接入门槛：低。思路/模块可抄，无需整体替换。

### 🏀 RoyFerguson0/basketball-analytics — 1★, 2026-06 活跃
**判断：仅辅助用途（关键点数据来源已用过）**

- 你已用其 YOLO-pose 思路训 reloc2 关键点；阶段1过、阶段2（homography 稳定）挂。
- 无新增量，作为对照参考。

### ⚽ SoccerNet/sn-tracking — 101★, 2023-07（benchmark，不活跃）
**判断：仅辅助用途**

- SoccerNet Tracking challenge 官方 baseline + 数据/评测协议。
- 价值：提供 player tracking 的**标准评测指标**（HOTA/IDF1/IDsw）和 ReID 基准。
- 你缺的正是定量评测——现在 id switch 只能“看着乱”，SoccerNet 协议能给硬指标。
- ❌ 足球场域，basketball 域差；不提供可直接用的篮球 tracker。

---

## 次池：通用 tracker 主路替代（boxmot 里都已有或可加）

| repo | ★ | 活跃 | 对你 id switch 的增量 | 判断 |
|---|---|---|---|---|
| **OC-SORT** `noahcao/OC_SORT` | 1113 | 2026-04 | 观测中心 + OOS 抗遮挡/非线性运动，专为遮挡设计 | **值得试**：boxmot 已含，切 `VISION_TRACKER=ocsort` 即可对照 |
| **Hybrid-SORT** `ymzis69/HybridSORT` | 263 | 2024-04 | 弱线索（不确定性+速度）抗遮挡，AAAI2024 | **值得试**：boxmot 可能无，需自接；理论对你遮挡场景对症 |
| **StrongSORT** `dyhBUPT/StrongSORT` | 941 | 2024-05 | 外观+EMA+AFLink 长时关联，强 ReID | **可延后**：你 ReID 权重弱（OSNet 足球域），外观层未必救得回 |
| **BoT-SORT** `NirAharon/BoT-SORT` | 1471 | 2024-08 | 相机运动补偿(GMC)+ReID | 你已用 boxmot 的 botsort/occluboost，这是其源头 |
| ByteTrack `ifzhang/ByteTrack` | 6515 | 2024-06 | 仅低分关联，无外观 | 你的 baseline，已知天花板 |

### boxmot 生态提醒
你当前 `rfdetr_botsort_run.py` 走 boxmot，**OccluBoost/BoostTrack 已是较新的 occlusion-aware tracker**。OC-SORT 在 boxmot 里现成可切；Hybrid-SORT 需看 boxmot 是否收录。先把 **boxmot 内已收录的 tracker 全跑一轮 A/B**（ocsort / botsort / occluboost / boost / strongsort），成本最低、信息量最大。

---

## 对照池（少量，结论已知，不深挖）

- **场地标定**：KaliCalib / 传统 Hough+RANSAC / YOLO-pose keypoint → 你已全验证，CV 256-341%，精度天花板，**应放弃**。
- **号码 ReID**：uncertainty-jnr / SoccerNet 号码 → 你已验证域差距致失效，**应放弃**（除非换高清源）。
- **VLM/大模型（Gemma4/Falcon）**：仅辅助（难例复判/伪标注/质检），**不替代 tracker**，见会话前段结论。
- **闭源/付费/云**：开源为主原则下不做主推荐。

---

## 下一步建议（按优先级）

1. **【可试·成本最低】boxmot 内 tracker 大轮 A/B**：同视频同 RF-DETR，跑 ocsort / botsort / occluboost / boost / strongsort，用 HOTA/IDF1/IDsw 定量比（借 SoccerNet 评测口径）。先建评测脚本，把"看着乱"变硬指标。
2. **【可试·中成本】Hybrid-SORT**：若 boxmot 未收录，自接 AAAI2024 实现，针对你遮挡+相机运动场景。
3. **【可延后】参考 abdullahtarek 工程**：抄 possession/speed/distance + 更完整的 keypoint→homography 封装，改善分析层但不解决 id。
4. **【应放弃】场地约束、号码 ReID、team 修正 id**：已三条全负，不再投入。
