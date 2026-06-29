# YOLO-pose 场地关键点标定 解 id 互换

## 背景

break-loop 调研结论: id 互换所有路(EWMA/team聚类/号码ReID/号码微调/场地约束)最终卡在
"需额外训练数据"。本 task 是**唯一数据门槛被打破的路**:
- reloc2 篮球场地关键点数据集(1468张,18关键点,YOLOv8 pose 格式)已下到 198
- 用它训练 YOLO-pose 场地标定,替代不稳定的 CourtDetector(Hough+RANSAC,60%帧H算飞)
- 稳定的 homography → 场地坐标 → 用位置约束做球员关联 → 减 id 互换

## 目标

1. 训练 YOLO-pose 篮球场地关键点模型(基于 reloc2)
2. 验证新标定在 cba_test1 上 homography 稳定性(对比 CourtDetector: 60%帧飞→应<20%)
3. 用场地坐标做后处理关联约束:球员在场地坐标的连续性 > 像素 IoU

## 关键约束

1. **分阶段验证**:先验证标定稳定性(review gate),不稳就停,不做后续关联
2. **CPU 保护**:198 训练加 taskset -c 0-3 nice -n 10 前缀
3. **数据域**:reloc2 来源视频域需接近 cba_test1(都篮球转播),若差异大需评估
4. **18关键点→homography**:需确定 reloc2 的 18 点对应场地模板哪些位置(关键点语义)

## 验收标准

- [ ] YOLO-pose 模型训练完成,在 reloc2 验证集 mAP 合理
- [ ] 在 cba_test1 上 homography 成功率 >80%(CourtDetector 100%但H乱跳,看稳定性)
- [ ] 相邻帧 H 变化中位 <5(CourtDetector 10.3),两球员场地距离 CV <20%(CourtDetector 256%)
- [ ] 【review gate】若标定稳定 → 继续做场地坐标关联约束,验证 id 互换下降
- [ ] 若关联有效 → overlay 视觉对比,确认 id 互换减少

## 执行环境

- 198 ~/bb_venv(ultralytics/torch),~/basketball-sam 镜像
- 数据: /tmp/reloc2_dataset
- 测试: cba_test1.mov + /tmp/ab_reid_exp2/tracks.jsonl

## 数据来源

- reloc2 (fyp-3bwmg/reloc2-den7l, Roboflow, key A1m1coQocbfISP5afCfW)
- 参考: RoyFerguson0/basketball-analytics (YOLO-pose 场地标定思路)

---

## 决策: 阶段2 gate 未通过 (2026-06-29)

**阶段1 通过**: YOLO-pose 训练成功 (Pose mAP50 0.977), cba_test1 检测到关键点。
**阶段2 失败**: 关键点算 homography 不稳。
- 单点 x 抖动 35-198px (你说"区域对不精准", 印证)
- 四点形状稳 (3-6%) 但 H 中位抖动 0.95-15 (需<0.05)
- 主因: 球员跑出4点覆盖区 (x 324-1234 vs 框 365-828), H 外推误差爆炸
- 场地距离 CV 341% (比 CourtDetector 256% 还差)

**根因**: reloc2 标注区域级不精准 + 球员超出关键点覆盖范围 + H外推放大。
这条路与 CourtDetector 同病: 关键点精度不足以稳定约束 H。

**保留**: court_keypoint_calib.py + 训练权重 (best.pt), 当关键点精度提升或扩大覆盖时可复用。
