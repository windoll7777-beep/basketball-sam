# CBA 球员追踪阶段成果复盘与下一阶段计划

> 日期：2026-07-11
> 分支：`feat/rfdetr-bytetrack`
> 适用场景：CBA 1280×720 单路转播视频，离线批处理优先

## 1. 阶段结论

当前项目已经完成从“不断换 tracker/补启发式规则”到“有固定评测、分镜内追踪、tracklet 契约、离线关联回退”的关键转型。

现阶段最合理的产品定义是：

```text
live shot 检测
  -> RF-DETR player detections
  -> OccluBoost per-shot anonymous IDs
  -> team hard constraint + Kali court coordinates
  -> uncertainty / QA
  -> downstream analytics
```

跨 shot 自动统一球员身份目前没有足够证据支撑，V1 应保持 per-shot ID。除非补充跨 shot 身份 GT 和篮球专用身份特征，否则不应继续黑盒调 cost。

## 2. 已完成成果

### A. 评测基线

- 已建立 3 clips × 100 帧的固定 detection cache、MOT/TrackEval 工具和 `v1_cleanmerge` GT 版本。
- 当前可信 screening baseline：OccluBoost combined HOTA 49.55、DetA 82.38、AssA 29.85、IDF1 43.14、IDsw 51、recall 93.97。
- 早期 HOTA 95.61 是 predictions 自评同源虚高，已明确废弃。
- 风险：GT 仍只有 300 帧，且主要由预测修正而来；只能用于 screening，不能代表生产质量。

### B. Tracker A/B

- 固定检测比较 OccluBoost、OC-SORT、ByteTrack、DeepOCSORT、StrongSORT、SFSORT。
- 所有候选 per-clip 均未通过 promotion gate；OccluBoost 保留。
- MixSort 未接入；Deep-EIoU 因许可证/环境成本未接入。
- 结论：通用 bbox tracker 已到当前数据条件下的局部瓶颈，不值得继续无 GT 调参。

### C. Shot / Tracklet

- 已实现 `detect_shots.py`、`run_tracklets_per_shot.py` 和契约测试。
- `cba_test3` 上识别 3 个 live shots，切镜后 tracker 强制重置；输出 12170 行 tracklets。
- 本机直接运行契约测试全部通过。
- 风险：cut P/R=1.0 只来自单视频，而且 GT 被重新定义为“tracker 语义 live 边界”；需要跨视频复验，不能作为通用性能结论。

### D. Offline Association / QA

- 已实现 tracklet summary、motion candidate graph、Kali court projection、team 硬约束、OSNet embedding、uncertain queue 和 append-only QA patch replay。
- team 硬约束将候选边 2422 降到 1185，并消除 23/18-tracklet 的明显过合并组，是结构性净改进。
- court/appearance 直接叠 cost 使 uncertain 上升；OSNet 同队不同人 cosine median 0.682，区分力不足。
- 无跨 shot 身份 GT，无法计算 D 阶段 IDF1/IDsw promotion gate。因此“team 不增误合并”只能视为结构检查，不能视为身份精度证明。
- 正确回退：保留 per-shot IDs + uncertain queue，不强制全局合并。

### Build vs Buy

- 公开资料未发现可直接购买、可自助接收任意 CBA 720P 视频并导出 per-frame tracking 的产品。
- Stats Perform AutoStats 最接近，Genius Sports 次之，但都需要销售/POC 确认。
- 自研主线不应等待采购；现有 TCO 仅为粗略占位，不是财务预算。

## 3. 198 当前 blocker

- 只读健康检查结果：`192.168.22.198:22` 可建立连接，但 SSH 立即返回 `Connection closed`。
- 这说明主机/端口可达，但 sshd、登录 shell、系统资源或启动脚本存在问题；当前无法从远端会话继续诊断。
- 历史记录还显示 198 重启后 `/tmp` 已被清空，并存在 `CUDA_VISIBLE_DEVICES=cuda` 非法值、boxmot device 必须为 `0` 等环境坑。
- 本机仍保存关键实验产物：`/tmp/cba_tracking_cycle` 136 MB、`/tmp/cba_c` 184 MB，共 293 个文件。
- 这些文件仍位于本机 `/tmp`，同样不耐久，必须优先迁到持久目录并生成 checksum。

## 4. 可信度分级

| 结论 | 可信度 | 说明 |
|---|---|---|
| OccluBoost 在现有 6 个候选中最好 | 中高 | 固定检测、3 clips 同口径，但样本小 |
| 通用 OSNet 对同队篮球身份不足 | 中高 | A/B 与 embedding 分布一致 |
| per-shot 重置 ID 是正确边界 | 高 | 信息论约束 + 契约测试 |
| team 硬约束可防跨队过合并 | 中 | 结构正确，但缺跨-shot身份 GT |
| cut detector 已达到生产水平 | 低 | 仅单视频、语义 GT 重定义 |
| 当前系统已生产可用 | 低 | 未跨比赛、未整场、未测人工成本/许可证 |

## 5. 下一阶段执行顺序

### E0 — 198 恢复与产物持久化（P0）

198 恢复前：

1. 将本机两个 `/tmp` 目录复制到持久目录，生成 SHA-256 manifest。
2. 保存当前代码 commit、环境版本和产物 provenance。
3. 通过 198 本机控制台检查 sshd、磁盘/inode、内存、用户 shell 和启动脚本。

198 恢复后：

1. 先只读 health check，不先升级包。
2. 验证 `bb_venv` / `sam3_venv`、GPU driver、torch CUDA。
3. 同步代码，跑 100 帧 smoke；通过后才恢复批量任务。
4. 远端产物改放 `~/basketball-artifacts/<run-id>/`，`/tmp` 仅作 scratch。

### E1 — 跨 Shot 身份 GT 与 QA 基准（可立即本机做）

1. 从现有 cba_test3 的 3 个 live shots 抽 50–100 个候选 pair。
2. 标签只允许 `same/different/uncertain`，并保存 reviewer/evidence。
3. 至少双人复核 20 个关键 pair；无法判断不得猜。
4. 用 GT 重新评估 motion、+team、+court、+appearance，给出 pair precision/recall 和 ID 指标。
5. 对 20 个 uncertain case 计时，得到 QA 秒/项和估算人工成本。

Gate：没有可审计 GT，就停止所有跨-shot自动关联调参。

### E2 — 跨比赛验证与整场 Pilot（198 恢复后）

1. 固定 ≥3 场比赛、12–20 clips，覆盖球队、场馆、远近景、篮下遮挡、快攻、回放。
2. 独立标 cut GT 与 player tracking GT，train/tune/test 分离。
3. 复验 shot detector、OccluBoost per-shot baseline、team/court 输出。
4. 运行 1 场整场 pilot，记录 FPS、显存、失败恢复、IDsw/player-minute 和人工修正时间。
5. 若跨比赛指标/人工成本不达标，不迁入 production consumers。

### E3 — 商用核心收敛（部分可本机并行）

1. 生成代码、权重、训练数据三层 BOM。
2. 解决 BoxMOT AGPL：商业授权、替换成许可证友好实现，或隔离为非交付实验组件。
3. 明确 RF-DETR 权重、Kali 权重/代码、球队分类代码与数据的使用权。
4. 把通过验证的 orchestrator、contracts、resume、logging 迁到 consumers，补测试。
5. 输出 Go / Conditional Go / No-Go。

## 6. 暂停/放弃方向

- 暂停继续比较通用 tracker；除非评测集扩大或出现明确体育专用候选。
- 暂停把 court/appearance 标量直接叠加进 global cost。
- 暂停通用 OSNet、pose 角度、低清号码 OCR 作为身份主特征。
- 不承诺跨切镜实名追踪。
- MixSort/Deep-EIoU 只有在许可证、权重和接入成本明确后再考虑。

## 7. 可选的后续研究

只有 E1 的跨-shot GT 建好后，才评估篮球专用 ReID：

- 训练目标以 tracklet pair / contrastive learning 为主，而不是单帧号码 OCR。
- 输入优先清晰 torso/全身多帧聚合，球队作为 hard partition。
- 使用自有 CBA 数据，避免 SportsMOT 非商业数据进入商用权重。
- 若专用 ReID 在 held-out 上不能显著改善 pair AUC/IDF1，停止该方向。

## 8. 里程碑

| 里程碑 | 预计 | 198 依赖 | 交付 |
|---|---:|---|---|
| E0 产物持久化 + SSH 恢复 | 0.5–1 天 | 控制台需要 | health report + checksums |
| E1 跨-shot GT + QA cost | 1–2 天 | 否 | link GT + ablation + QA 秒/项 |
| E2 12–20 clips 验证 | 3–5 天 | 是 | multi-game metrics |
| E2 整场 pilot | 1–2 天 | 是 | full-game report |
| E3 license/core hardening | 2–4 天 | 部分 | BOM + stable runner + Go/No-Go |

