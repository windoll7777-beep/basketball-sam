# 号码识别 — 多帧超分救分辨率（时序投票的前置）

## Goal

用**多帧叠加（tracklet 内多帧号码区对齐融合）**把单帧糊号码"凑"成一张更清晰的号码图，再喂 uncertainty-jnr OCR，突破"号码区 20-40px 物理分辨率下限"。多帧是核心；若仍不够，叠加锐化（方案1）与超分模型 Real-ESRGAN（方案2）作为单帧补救兜底。

**演进**：原 prd 是"时序投票"。Phase 0 诊断证伪了投票的前提——OCR 不是"偶对"，而是"全错"（免训练模型在 20-40px 号码区上 pred 坍缩到 "1"，score<0.05）。根因是输入信息量不足，不是模型弱。投票救不了"全错"，**多帧补信息**才能。

## Background

- **id 互换现状**：tracker 串号 593 次/913帧（参数天花板），RF-DETR 只给泛化 `player` 类，纯 IoU+osnet ReID 无法区分交错相似球员。
- **已验证的负结果**（journal 2026-06-29）：
  - EWMA 框平滑 ✅ 但非 id 问题
  - team 颜色聚类 ❌ 20% 误判，救不了 id 互换
  - 免训练号码 ReID ❌ SoccerNet ckpt 域差距失效（61 个 crop 全 score<0.05）
  - 号码微调 ❌ 数据获取卡死（Roboflow 无权限 / 自标注 760 张）
  - 场地标定（YOLO-pose / CourtDetector）❌ 精度不足
- **本任务的差异点**：6-29 那次只做了**单帧裸跑 OCR**（61 个孤立 crop），没做**时序聚合**。本任务补上"tracklet 内多帧投票"这层，验证时序能否把单帧噪声收敛成正确号码。
- **环境就绪**：198 上 `/home/d0ng/uncertainty-jnr`（ViT-B ckpt）+ `bb_venv`（torchvision 0.21 / timm 1.0.27 / transformers 5.12 / albumentations 1.3.1，已避 SIGILL 降版）可直接跑。
- **数据**：tracks = `runs/cba2_occ_rec2/tracks.jsonl`（125 ids，12223 行），视频 = `input_video/cba_test1.mov`（913 帧，25fps）。
- **工作流约束**：本机写代码；198 跑任务；重活必须 `taskset -c 0-3 nice -n 10`；数据走 `/tmp` 不入仓；用 `bb_venv`。

## Requirements

### Phase 0 — OCR 诊断（已完成，结论：NO_SIGNAL）

- ✅ `ocr_diagnose.py`（crop 整框 / 号码区两版）+ `ocr_aggregate.py`（gate 判定）
- ✅ 结论：免训练 ViT-B 在 20-40px 号码区上 pred 坍缩到 "1"，score 全 <0.1。整框看到的"信号"是外观伪信号，裁号码区后更差。
- **根因确认**：物理分辨率下限，不是输入方式问题，不是模型选择问题。

### Phase 1 — 多帧叠加（核心，方案3）

- **R1.1** 写 `courtstate/experiments/jersey_number/multiframe_enhance.py`：对每个 player tracklet，取连续 N 帧的号码区 crop，**对齐（平移/相位相关或 ECC）+ 融合（均值或中值降噪）**，合成一张更清晰、噪声更低的号码图。
- **R1.2** 合成图喂 uncertainty-jnr OCR，对比单帧 score 看是否上升、pred 是否从 "1" 散开。
- **R1.3** gate：若合成图 score 明显高于单帧（如 mean 0.01 → 0.1+）且 pred 不再坍缩 → 多帧有效 → 进 Phase 3（产出）。否则 → 进 Phase 2（单帧兜底）。

### Phase 2 — 单帧兜底（仅当 Phase 1 不够，方案1+2）

- **R2.1** 锐化（方案1）：INTER_LANCZOS4 放大 + Unsharp Mask，改 crop 后处理。
- **R2.2** 超分（方案2）：Real-ESRGAN 在 198 GPU 上对号码区 crop 超分（×2 或 ×4），再喂 OCR。注意数字"脑补"风险——以 score 上升 + pred 合理性（CBA 号码 0-55）双标准判。
- **R2.3** 两者可叠加：超分后再锐化。选 Phase 1 合成图 + 超分组合效果最好的。

### Phase 3 — 号码产出（仅当 1/2 任一通过）

- **R3.1** 对全量 tracklet 跑通有效 pipeline，每个 player id 产出一个号码（`jersey_no` + `jersey_conf`）。
- **R3.2** 短 tracklet（<N 帧，多帧叠加信息不足）标 unknown。
- **R3.3** overlay 抽检 3-5 个 tracklet 号码稳定性。

## Acceptance Criteria

- [x] Phase 0 完成：诊断脚本跑通，gate 判定 NO_SIGNAL，根因落 journal。
- [ ] **Phase 1 多帧叠加脚本**：对 3-5 个长 tracklet 合成号码图，喂 OCR，对比单帧 score。
- [ ] **Phase 1 gate 判定**：多帧是否让 score 上升 + pred 散开（写结论）。
- [ ] 若 Phase 1 通过 → 直接进 Phase 3 产出号码。
- [ ] 若 Phase 1 不够 → Phase 2 锐化/超分兜底，选最优组合。
- [ ] 最终：能稳定给出号码的 tracklet 数 + overlay 抽检。
- [ ] 若全部无效：负结果存档，明确"分辨率下限不可逾越"，下一步指向换高清源 / 自标注微调。
- [ ] 新脚本符合 experiments spec（env 驱动、`main()->int`、类型注解、状态行 `flush=True`）。

## Constraints / Non-Goals

- **不微调 OCR 模型**（数据门槛已证卡死）——本任务只用免训练 ckpt + 时序聚合。
- **不做场地约束**（场地标定已证不可用）。
- **不改 tracker**（OC-SORT 等轮换是另一条线，不在本任务）。
- **不依赖 GT 真值**（无标注，定性评估为主；定量评测另立 task）。
- **不解决 id 互换**（本任务只验证"号码能否成为稳定身份标签"；用号码修 id 是后续 task）。

## Open Questions

- OCR 在 tracklet 内偶对率到底多少？（Phase 0 回答）
- 加权投票 vs 简单众数，哪个更鲁棒？（Phase 1 实验决定）
- 长度 <10 帧的短 tracklet 怎么处理？（标 unknown 还是强行投票？）

## Notes

- 6-29 免训练号码 ReID 失效的根因是"域差距 + 分辨率"（号区 34-58px）。时序投票只能救"偶对"情况，救不了"全错"。**Phase 0 就是来回答这个的，别跳过。**
- 环境踩坑已记录：albumentations 须 1.3.1（2.0.8 SIGILL）；predict 用 `PYTHONPATH=src`。
