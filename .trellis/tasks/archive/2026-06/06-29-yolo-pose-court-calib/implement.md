# Implement: YOLO-pose 场地标定执行清单

## 阶段1: 训练 + 关键点质量

1. [ ] 198: ultralytics 训练 yolov8n-pose on reloc2 (taskset 保护)
   - `yolo pose train data=/tmp/reloc2_dataset/data.yaml model=yolov8n-pose.pt epochs=50 imgsz=640`
2. [ ] cba_test1 抽帧跑推理,可视化 18 关键点
3. [ ] **gate**: 关键点检测合理(非域偏)

## 阶段2: homography 稳定性 (核心)

4. [ ] 从可视化反推 18 关键点语义,选场地模板对应点
5. [ ] 新增 `court_keypoint_calib.py`: predict_keypoints + compute_homography
6. [ ] 验证: 相邻帧H变化中位<5, 两球员场地距离CV<20%
7. [ ] **gate**: 稳定性达标(CourtDetector: H中位10.3, CV 256%)

## 阶段3: 场地坐标关联约束

8. [ ] 球员脚部投影场地坐标
9. [ ] 后处理 id 互换修正(像素IoU高+场地跳=换人)
10. [ ] overlay 对比,量化 id 互换下降
11. [ ] **gate**: id 互换次数显著下降

## 验证命令

```bash
# 训练 (198, CPU保护)
ssh bb198 'cd ~/basketball-sam && taskset -c 0-3 nice -n 10 \
  ~/bb_venv/bin/yolo pose train data=/tmp/reloc2_dataset/data.yaml \
  model=yolov8n-pose.pt epochs=50 imgsz=640 project=/tmp/court_kpt name=train1'
# 稳定性验证 (阶段2)
ssh bb198 'cd ~/basketball-sam && taskset -c 0-3 nice -n 10 ~/bb_venv/bin/python \
  courtstate/consumers/court_keypoint_calib.py --verify-stability'
```

## 回滚点

每阶段是独立 gate,前一阶段不过就停,不浪费后续投入。
阶段1不过(关键点检测差) → 停,数据域不匹配。
阶段2不过(H仍不稳) → 停,标定法不够。
阶段3不过(互换没降) → 停,位置约束无效。

## review gate

阶段1(关键点可视化)和阶段2(H稳定性数据)是硬 gate,必须数据达标才进下一阶段。
