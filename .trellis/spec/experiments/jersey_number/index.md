# jersey_number/ — 号码识别方向（已关闭，负结果）

## 状态：❌ 已关闭

2026-07-03 穷尽验证后判定：**当前视频分辨率下号码识别无解**。代码保留备复用（换高清源/自标注微调时可直接跑）。

> 2026-08-06 边界说明：本目录的传统 OCR/增强路线仍保持关闭；
> `hota_eval/read_jersey_numbers.py` 的 flash VLM 号码锚是另一个保守实验能力，
> 不是恢复本目录路线。它只能在 subject-safe crop、队级 roster、bout 去相关、
> 无冲突读数和人工队列合同下使用；不可把逐帧多数票当独立证据。

## 根因（双重，不可逆）

1. **分辨率不足**：号码区 20-40px，笔画信息物理缺失。
2. **运动模糊叠加**：球员跑动导致笔画被横向拖影拉成条纹。

## 6 路验证全负

| # | 方法 | 脚本 | 结果 |
|---|---|---|---|
| 1 | 免训练 OCR（uncertainty-jnr ViT-B） | `ocr_diagnose.py` + `ocr_aggregate.py` | pred 坍缩 "1"，score<0.1 |
| 2 | 多帧叠加（ECC 对齐+均值） | `multiframe_enhance.py` | uncertainty 不降反升，无效 |
| 3 | 锐化（LANCZOS+Unsharp） | `enhance_ocr.py` | score 0.010，无效 |
| 4 | Real-ESRGAN ×4 超分 | `enhance_ocr.py` | "像织物纹理"，无效 |
| 5 | MiniMax-M3（单图/多图） | 直接 API | 诚实承认看不清 |
| 6 | 维纳反卷积去模糊 | 本机 cv2 脚本 | **有害**（振铃伪影骗过 VLM） |

## 关键踩坑

- **OCR 喂整框 vs 号码区**：整框偶有信号（id36→9）是模型对外观的伪相关；裁号码区后信号消失，证明不是真识别。
- **反卷积/超分的"脑补陷阱"**：增强后 M3 反而更自信地报错号码（L31 涨到"中把握猜33"），比"看不清"更坏——任何增强都要**人工核对**，不能盲信 VLM 在增强图上的判断。
- **NAFNet 未试**：权重仅在 OpenXLab 需登录，HF 镜像无；且按维纳已显示的"假信号骗 VLM"模式，ROI 极低，主动放弃。

## 代码保留（courtstate/experiments/jersey_number/）

- `ocr_diagnose.py` — crop（整框/号码区）落盘供 OCR
- `ocr_aggregate.py` — gate 判定（NO_SIGNAL/VOTABLE）
- `multiframe_enhance.py` — ECC 对齐+均值融合
- `enhance_ocr.py` — 锐化 + Real-ESRGAN 超分（含 functional_tensor monkeypatch）

## 复活条件（满足任一）

- 换高清视频源（号码区 ≥ 80px）
- 自标注篮球号码数据微调专用 OCR（≥ 760 张，曾因数据门槛卡死）
