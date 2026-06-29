# Design: YOLO-pose 场地标定

## 整体流程

```
reloc2 (1468张, YOLOv8 pose, 18关键点)
     ↓ 训练 YOLO-pose (yolov8n-pose 起步, 小快)
YOLO-pose 场地模型 → 输入 cba_test1 帧 → 18 关键点坐标
     ↓ [阶段2] 选 4+ 个稳定关键点 → 对应场地模板点 → cv2.findHomography
H 矩阵 (帧→场地模板)
     ↓ [阶段3] 球员脚部 (cx,cy) → H → 场地坐标
     ↓ 场地坐标做关联约束 (位置连续性 > 像素IoU)
减 id 互换
```

## 阶段划分(分阶段验证,前置不过就停)

### 阶段1: 训练 + 关键点质量 (必过 gate)
- 训练 yolov8n-pose on reloc2,验证集 mAP 评估
- 在 cba_test1 抽帧跑推理,看 18 关键点检测是否合理(可视化)
- **gate**: 关键点在 cba_test1 上检测稳定(非羽毛球/网球域偏)

### 阶段2: homography 稳定性 (核心 gate)
- 从 18 点选场地模板对应点(训练后从可视化反推语义)
- findHomography 算 H
- **gate(对比 CourtDetector)**:
  - 相邻帧 H 变化中位 <5 (CourtDetector 10.3)
  - 两球员场地距离 CV <20% (CourtDetector 256%)
- 不达标 → 停,标定仍不稳

### 阶段3: 场地坐标关联约束 (目标)
- 球员脚部投影到场地坐标
- 后处理: id 互换检测(像素 IoU 高但场地坐标跳的=换人)
- 用场地坐标连续性修正 id 互换
- **gate**: id 互换次数下降(对比 exp2 基线)

## 模块

新增 `courtstate/consumers/court_keypoint_calib.py`:
- 训练脚本(可独立跑)或直接用 ultralytics CLI
- `predict_keypoints(frame) -> 18 points`
- `compute_homography_from_kpts(kpts) -> H`
- 与现有 tactics_board 的 project_point 复用

## 风险

- **域偏移**: reloc2 训练域 vs cba_test1(阶段1 gate 排除)
- **18关键点语义未知**: 训练后可视化反推,若点分布不合理需调整
- **训练时间**: yolov8n-pose 1468张,198 GPU 应 <1 小时
- **CPU**: 训练加 taskset -c 0-3 nice -n 10

## 不做的事

- 不改 tracker 主路(boxmot)
- 阶段3 是后处理关联,非融入 tracker
- 不追求"根治",目标是"显著下降"
