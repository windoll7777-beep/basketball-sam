# Phase 0 — 旧任务 keep / absorb / stop 处置

Date: 2026-07-26

## 规则

- `KEEP`：成果和契约继续有效，但不代表与新总任务并行运行；
- `ABSORB`：工作并入新总任务对应 Phase，旧任务只作历史证据；
- `STOP`：已有证据显示当前路线不应继续投入；保留代码和报告，不删除；
- `DEFER`：方向可能有用，但前置 GT/数据/主线 Gate 未满足；
- `SUPERSEDED`：旧总规划由本任务替代。

## 基础设施和非主线

| 旧任务 | 处置 | 去向/理由 |
|---|---|---|
| `00-bootstrap-guidelines` | KEEP | Trellis/项目规范基础设施，不属于追踪模型竞争路线 |
| `07-06-session-crash-handoff-0706` | STOP | 战术板旧会话交接，不再占用当前追踪主线 |
| `07-10-build-vs-buy-assessment` | DEFER | 商业替代方案可后续研究，不阻塞 Gold-0 与连续追踪 |
| `07-11-198-recovery-artifact-durability` | KEEP | 仅在远端故障/产物恢复时触发；当前 GPU 健康问题另见 runbook |

## 评测、数据和 GT

| 旧任务 | 处置 | 新总任务位置 |
|---|---|---|
| `07-03-hota-eval-gt300` | ABSORB | Phase 1 Gold-0；由现有 box-GT 工具替代旧的最小标注流程 |
| `07-06-shortseg-gt-density-window` | ABSORB | Phase 1 高风险连续窗口选择 |
| `07-11-cross-shot-identity-gt-qa` | ABSORB | Phase 1/5 Gold-0、Gold-1 和主动学习 |
| `07-15-reid-identity-benchmark` | ABSORB | Phase 1/5 same/different/uncertain 与冻结跨比赛 split |
| `07-15-reid-production-validation` | KEEP | R9 冻结证据已收口；不再继续 R9 模型扩张 |

## Tracker、轨迹和几何

| 旧任务 | 处置 | 新总任务位置 |
|---|---|---|
| `07-10-sports-tracker-ab` | KEEP | 已完成的候选筛选证据；不再无 GT 扫 tracker |
| `07-10-shot-tracklet-contract` | KEEP | shot 内追踪、cut 重置和 `(shot_id, tracklet_id)` 契约继续使用 |
| `07-10-offline-global-association` | ABSORB | Phase 6；节点从 whole tracklet 改为 identity-pure track atom |
| `07-14-rfdetr-detection-cache-nms` | ABSORB | Phase 1/3 duplicate/ghost 观测与固定 detection cache |
| `07-14-track-temporal-gap-split` | ABSORB | Phase 3 track atomization 的时间边界信号 |
| `07-14-same-shot-manual-merge` | ABSORB | Phase 3/6 QA 与局部重算 |
| `07-14-short-track-gap-interpolation` | ABSORB | Phase 4，仅用于短遮挡并输出 predicted/covariance |
| `07-14-court-coordinate-association` | ABSORB | Phase 4 球场脚点、homography 和可达性 |
| `07-14-court-region-player-filter` | ABSORB | Phase 1 observation quality/角色过滤；不得静默丢人 |

## 外观、号码、SAM 和身份

| 旧任务 | 处置 | 新总任务位置/理由 |
|---|---|---|
| `07-06-pose-jersey-ocr-proof` | STOP | 720p 单帧号码主路线已证伪；仅保留多帧高置信锚点 |
| `07-06-pose-team-vs-v2-benchmark` | ABSORB | team/role 作为硬约束或辅助头，Phase 1/5 |
| `07-15-basketball-part-reid-program` | STOP | 停止大范围候选扩张；Gold-1 后只训练明确需要的时序身份模块 |
| `07-15-reid-tracklet-prototype` | STOP | whole-tracklet prototype 会混合漂移前后两个人；只能在 atom 后复用池化逻辑 |
| `07-15-reid-kpr-ambiguity` | DEFER | pose/KPR 仅在时序模型的难例 A/B 中作为可选证据 |
| `07-15-reid-part-visibility` | DEFER | Phase 5 Gold-1 后评估身体分区与质量加权 |
| `07-15-reid-basketball-attributes` | DEFER | Phase 5 多任务辅助头，不能早于 Gold-1 |
| `07-15-reid-quality-occlusion-gate` | ABSORB | Phase 3/5 visibility、ghost、duplicate、低质量门控 |
| `07-15-reid-evidence-fusion` | ABSORB | Phase 6 多证据校准、uncertain 和 evidence trace |
| `07-15-sam-reid-dataset` | STOP | masked ReID AUC 下降；SAM 只保留标注辅助/离线教师/事件触发 |

## 生产和扩展

| 旧任务 | 处置 | 新总任务位置 |
|---|---|---|
| `07-10-cba-production-tracking-roadmap` | SUPERSEDED | 由 `07-26-continuous-self-improving-tracking` 取代 |
| `07-10-production-validation-licensing` | ABSORB | Phase 8 跨比赛、整场、人工成本与许可证 Gate |
| `07-11-commercial-core-hardening` | ABSORB | Phase 8 稳定模块、模型/数据许可证和回滚 |
| `07-11-multigame-validation-fullgame-pilot` | ABSORB | Phase 8 至少 5 场整场 pilot |

## 执行约束

从本记录起，所有旧任务默认不再单独发计算任务。只有新总任务的某个 Phase 明确引用
其资产时才复用代码/报告；不得以“旧任务仍显示 in_progress”为理由并行继续已经
STOP/DEFER 的路线。
