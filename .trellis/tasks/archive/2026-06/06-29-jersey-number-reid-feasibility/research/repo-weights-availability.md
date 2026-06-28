# Research: 号码识别 repo 现成权重可用性

- **Query**: sn-jersey / uncertainty-jnr / jersey-number-pipeline 是否提供可直接下载的预训练权重(免训练推理)
- **Scope**: external
- **Date**: 2026-06-29

## 结论(先给)

| Repo | 权重 | 免训练推理 | 备注 |
|---|---|---|---|
| `lukaszgrad/uncertainty-jnr` (CVPRW2025) | ✅ **有,Google Drive 直链** | ✅ 是 | 唯一提供"开箱推理"脚本 + 权重的 repo |
| `mkoshkina/jersey-number-pipeline` (CVPRW2024) | ✅ 有(多套权重,需手动归位) | ⚠️ 半自动 | `setup.py` 拉依赖 + 手动下 5 套权重,组装重 |
| `SoccerNet/sn-jersey` | ❌ **无** | ❌ 否 | 只是数据集 + baseline 代码,challenge 脚手架 |

**首选 = uncertainty-jnr**(权重公开 + 有 `predict_images.py` + 输出 0-99 号码 + 置信度 + 不确定性)。

## Findings

### 1. uncertainty-jnr(CVPRW2025)— 权重公开,可免训练推理

README "Results" 表直接给 Google Drive checkpoint 直链:

| 模型 | Test Acc | Challenge Acc | checkpoint |
|---|---|---|---|
| ViT-S (SoccerNet) | 82.74% | - | [gdrive 1oc8...Gl2o](https://drive.google.com/file/d/1oc8VdEHHxXQfhNZTvbHbm6gfLRkwGl2o/view?usp=sharing) |
| **ViT-B (SoccerNet)** | **86.37%** | **83.52%** | [gdrive 16np...a0S](https://drive.google.com/file/d/16npJY-gyboRE_HNTQI1dC_fIxh3oxa0S/view?usp=drive_link) |
| ViT-B (200M 私有数据) | 85.46% | 85.62% | ❌ 未公开 |

- 开箱推理脚本 `predict_images.py`(README + `docs/INFERENCE.md`):
  ```bash
  poetry run python predict_images.py \
    --checkpoint models/vit_b_soccernet.pth \
    --config configs/base8_reid.yaml \
    --image-dir soccer_images/ \
    --output results/match_predictions
  ```
- 输出 `predictions.npz` + `.csv`:`pred_number`(0-99)、`pred_score`、`uncertainty`(Dirichlet epistemic)。
- **输入最友好**:任意尺寸 PNG/JPG,自动 resize 到 ViT 224×224(`configs/base8_reid.yaml` → `target_size: [224, 224]`)。不要求 crop 号码区域,给整张球员 crop 即可。
- 依赖:Python 3.11 + Poetry;模型 backbone = timm `vit_base_patch8_224.augreg2_in21k_ft_in1k`(见 `configs/base8_reid.yaml` → `model.model_name`)。torch 2.6+ 兼容(`use_amp/compile_model` 可关)。
- License:CC-BY-SA-4.0(可商用衍生,需 ShareAlike)。
- 配置 `base8_reid.yaml` 关键项:`classifier_type: tied_digit_aware`、`uncertainty_head: dirichlet`、`embedding_type: multiplicative` — 这是个**数字组合式分类器**(百位+十位),不是 OCR 字符串。

### 2. jersey-number-pipeline(Koshkina CVPRW2024)— 权重全,但组装重

README 提供多套 Google Drive 权重,但**分散在 5 个子模型**,需手动下到指定路径:

- PARSeq(STR 号码识别,核心):[原版](https://drive.google.com/file/d/1AK_GnM6pIYyfIf3tBYSKIyR3Fa3Z46Cx) / [Hockey 微调](https://drive.google.com/file/d/1FyM31xvSXFRusN0sZH0EWXoHwDfB9WIE) / [SoccerNet 微调](https://drive.google.com/file/d/1uRln22tlhneVt3P6MePmVxBWSLMsL3bm)
- Legibility 分类器:[Hockey](https://drive.google.com/file/d/1RfxINtZ_wCNVF8iZsiMYuFOP7KMgqgDp) / [SoccerNet](https://drive.google.com/file/d/18HAuZbge3z8TSfRiX_FzsnKgiBs-RRNw)
- Centroid-Reid:[model weights](https://drive.google.com/file/d/1bSUNpvMfJkvCFOu-TK-o7iGY1p-9BxmO)
- ViTPose:[weights](https://1drv.ms/u/s!AimBgYV7JjTlgShLMI-kkmvNfF_h) — pose-guided RoI crop 依赖
- `python3 setup.py` 自动拉依赖(SAM/Centroid-Reid/ViTPose 各建独立 conda env),但**权重仍需手动下**。
- Tracklet 级管道含:occlusion 去除(ReID 特征)+ legibility + **pose-guided RoI crop** + PARSeq STR + tracklet 投票聚合。
- **License:CC-BY-NC 3.0(禁商用)** — 比 uncertainty-jnr 严格。
- 依赖 torch 1.9.0(老,和 198 机的 torch 2.6.0+cu124 有冲突风险)。

### 3. SoccerNet/sn-jersey — 数据集,无权重

- `gh repo view SoccerNet/sn-jersey`:描述 = "codes get started on SoccerNet Jersey Number Recognition **challenge**"。
- README 只讲下数据集(`pip install SoccerNet` → `downloadDataTask(task="jersey-2023")`)和提交格式。**无模型、无权重、无训练好的 checkpoint**。
- 2023 challenge leaderboard:SOTA 92.85%(tracklet 级,足球广播画质,远高于我们能拿到的画质)。

## 相关

- 篮球专用:GitHub `DavidHospinal/basketball-jersey-numbers` = YOLOv8 via **Roboflow** `basketball-jersey-numbers-ocr/7`,权重托管在 Roboflow(需 API key 下载,非公开 .pt)。Roboflow Universe 也有 [basketball-jersey-numbers-ocr](https://universe.roboflow.com/roboflow-jvuq/basketball-jersey-numbers-ocr) 数据集 — 可作微调数据源,但无开箱权重。

## Caveats

- Google Drive 权重无法用 `wget` 脚本化直拉(需 gdown 或浏览器)。198 机装 gdown 可自动化:`pip install gdown && gdown <file_id>`。
- uncertainty-jnr 的 ViT-B checkpoint 文件名未公开(README 只给 gdrive file_id),需下后确认是 `.pth`。
