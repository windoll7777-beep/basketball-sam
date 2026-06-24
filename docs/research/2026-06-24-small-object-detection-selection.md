# 篮球小目标检测选型报告
*Date: 2026-06-24 · Sources: 12 · Confidence: 高 · 任务来源: 旧会话 361e5673（168MB 卡死，迁此重做）*

## 推荐

**RF-DETR → ByteTrack → SigLIP+K-means → VLM(OCR) → 关键点单应性 → 战术分析**

2026 篮球技战术分析事实标准管线。3 个 2026 开源项目（Roboflow 官方 demo、`aegean-ai/basket-tube`、HoopsVision）都用此套。SAM2/3 路线被业界验证为太重（1–2 FPS，追踪阶段是瓶颈）。

## 为什么不是 YOLOv12

YOLOv12（2025.02, attention-centric）整体 mAP 强，但 **AP-S（小目标）是短板**。本场景核心痛点恰是远端小球员 + 几像素的球。HF 实测（RF-DETR-nano 微调篮球）：球 mAP 0.18、球员 0.62、裁判 0.60。选型看 AP-S + 遮挡鲁棒性，非 COCO 总分。

## 候选对比

| 模型 | AP-S 小目标 | 遮挡/密集 | 速度(T4) | 训练成本 | 适配篮球 |
|---|---|---|---|---|---|
| RF-DETR-L | 强 | **最强**(NMS-free, domain shift 鲁棒) | <5ms | 低 | ★★★★★ |
| RT-DETRv2-R50 | 强 | 强(NMS-free) | 108 FPS | 中 | ★★★★ |
| YOLOv12-S | 中(20.2 APS@nano) | 中(靠 NMS) | 2.6ms | 低 | ★★★ |
| YOLO26 | 中(ProgLoss+STAL 优化小目标) | 中 | 快 | 低 | ★★★ |
| Grounding DINO 2 | — | — | 慢 | 零训练(开放词汇) | 仅辅助 |
| TinyFormer-X | **39.3 APS**(最高) | 中 | 实时 | 中 | ★★★(新, 生态薄) |

## 决策点

1. **检测器 RF-DETR**：NMS-free 天然处理球员重叠/密集，远端小球员不掉框。Roboflow 一键训练，篮球数据集现成。
2. **追踪 ByteTrack 非 SAM2/3**：SAM2 随目标数增多性能暴跌；ByteTrack 纯算法快够用。
3. **远端小目标 → SAHI 切片推理**：RF-DETR 有 query 上限（nano 100 目标），密集场景漏框，SAHI 补。注意 SAHI 慢，配 TensorRT 或降分辨率。

## 落地路径（basketball-sam）

1. 检测：RF-DETR-base（nano 起步，不够升 L），fine-tune 篮球（球员/球/裁判）
2. 追踪：ByteTrack（替换 SAM3 sliding-window，1–2FPS → 实时）
3. 远端小目标：SAHI 切片（仅低分辨率/远端区域）
4. 队伍聚类：SigLIP + K-means（比 HSV 鲁棒）
5. 号码：SmolVLM2 + 多帧投票
6. 战术：关键点单应性 → 2D 球场 → 热力图/阵型/控球

## tracks.jsonl 接口（消费端 sam3_tracker.py 依赖，生产端必须对齐）

```
{frame_idx:int, obj_id:int, cls:str, cx:float, cy:float,
 x1:int, y1:int, x2:int, y2:int, area:int, score:float}
```
RF-DETR 出 bbox → 算 cx/cy/area 即可，sam3_tracker/tactics_board/overlay 零改动。

## 趋势

- 范式换代：CNN+YOLO → DETR(NMS-free)。RT-DETRv4(2025.11)、RF-DETR 均用 VFM(DINOv2) 提升泛化。
- 开放词汇（Grounding DINO / YOLO-World）：写文字就检测，不训练——精度暂跟不上监督式，仅零样本冷启动。
- 小目标三件套：SAHI 切片 + ProgLoss/STAL(YOLO26) + 超分预处理。
- 学术方向（Zheng 2025 足球CV综述）：远端低分辨率、遮挡、缺标注数据是四大难点，未来靠超分+切片+上下文融合。

## Sources

1. YOLOv12 paper — arxiv.org/abs/2502.12524 (40.6% mAP nano, AP-S 20.2)
2. RF-DETR / Best Obj Det 2026 — blog.roboflow.com/best-object-detection-models (54.7% <5ms)
3. RF-DETR-Seg guide — learnopencv.com (Apache 2.0, beats YOLOv8/v11/26 seg)
4. Roboflow 篮球识别管线 — blog.roboflow.com/identify-basketball-players (RF-DETR+SAM2+SigLIP+SmolVLM2, 1-2FPS)
5. aegean-ai/basket-tube — github (RF-DETR+ByteTrack+SigLIP+SmolVLM2 async DAG)
6. HoopsVision-AI — github (YOLO + 关键点 + Gemini)
7. RT-DETRv2 — arxiv.org/abs/2407.17140 (Selective Multi-Scale Sampling, +2.2 AP)
8. RT-DETRv4 — github RT-DETR (2025.11, VFM)
9. SAHI — github obss/sahi (sliced inference, RF-DETR/YOLO26 support)
10. rfdetr-basketball HF model — koppolusameer (球 mAP 0.18 实测)
11. RF-DETR seg cap issue #780 — SAHI 密集场景调参 + TensorRT 加速
12. Zheng 2025 足球CV综述 — consensus (四大难点 + 超分方向)
