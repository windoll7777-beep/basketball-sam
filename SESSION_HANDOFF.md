# Basketball-SAM 会话交接（2026-07-06）

> 旧会话 `8030b9f6` 因上下文堆积至 1655 条消息触发 9router C1→codex/gpt-5.5 跨协议 400 崩溃，无法 resume。
> 本文档浓缩旧会话上下文，供新会话接续工作。

## 项目目标

篮球视觉追踪系统：检测球员/裁判/球 → 跟踪 → 分队（A/B 队判色）→ 识别号码 → 关键点/动作分析。
最终产出：HOTA/IDsw 等定量评测指标 + 标注工具 + GT 数据集。

## 技术架构

```
RF-DETR (框: player/referee/ball)  ← 纯目标检测，无关键点
  → occluboost (跟踪 → obj_id，VISION_REID=1 加 reid embedding)
  → team_cluster_v2.py (球衣颜色 crop → KMeans 判 A/B 队)
  → 号码识别 (OCR / VLM，720p 下困难)
将来旁路: YOLOv8-pose (关键点) → 动作分析（投篮姿态/起跳角度，需 17 COCO 关键点）
```

**关键约束**：现实视频源是 720p 硬约束，号码像素只有 20-40px，专用 OCR（uncertainty-jnr）为高清号码训，效果差。

## 已完成的关键脚本（basketball-sam/ 下）

- `annot_helper.py` — 标注辅助，产出 tracks_window.json + 自动选窗；近期加 ANNOT_MULTI（多短段）+ 人群密度评分惩罚
- `team_cluster_v2.py` — crop 上移到肩/胸前，全片段校准 + per-id 强制单队，治判色错误
- `post_smooth.py` — team 时序投票强制单队、短命 track 过滤、位移突变切断
- `clean_clip.py` — 读 window_report.json 对齐 start_frame，重生 clip_clean.mp4
- `pose_judge.py` — YOLOv8n-pose 裸跑判 A/B（当前每帧独立，框会跳，待改造）
- `web_annotate.html` — 网页标注，支持 `?v=?t=?r` URL 参数自动加载

实验产物在 `courtstate/experiments/hota_eval/`。

## 当前卡点（最后的工作状态）

**战术板关键点标注** —— 卡在这里：

`courtstate/experiments/hota_eval/keypoint_mapper_v3.html`

- 用途：标 f1900 帧的绿点编号 → 在战术板图上点对应位置 → 导出坐标 → 转 FIBA 米坐标 → 算单应矩阵 H 投影
- 战术板图：`tactical-board.com.png`（2047×1159，全场宽幅），在 ~/Downloads/
- v3 已修复：marker 层 `pointer-events:none` 不挡点击，`transform: translate(-50%,-50%)` 精确居中，按图片原始像素记录坐标
- **用户反馈**：能标上，但下一步要识别中场附近的点（`iShot_2026-07-06_13.54.38.png`），要求"再识别一下是中场附近的点"，**这步没做完会话就崩了**

## 待办（旧会话 tasks，已提取）

| ID | 状态 | 任务 |
|---|---|---|
| 14 | in_progress | 线B 短段GT+人群密度选窗：annot_helper 加人群密度评分惩罚+多短段(ANNOT_MULTI)，重生 3 个干净短段供标注 |
| 20 | pending | B: pose 号码 OCR 实锤：pose 找胸口位置 crop 号码区，跑 OCR，验证 720p 下 pose 能否救号码识别（预期无解，再实锤一次） |
| 21 | in_progress | 跑 pose_team on test1 clip1 对比 v2 判色：实现 pose_team_tuned.py 公平对比版（tracker 框固定，YOLO-pose 只做 torso crop，按 obj_id 多数投票固定 team），生成 clip1 review 与旧 v2 对比 |

## 关键技术决策（已达成）

1. **pose 改造方向**：框继续用 tracker（tracks_window.json），pose 只负责裁 torso 找肩/髋，输出对齐 obj_id —— 这样旧 v2 和 pose 用同一批框，只比 crop 方法，公平。
2. **去闪烁**：每个 obj_id 收集多帧 torso 特征 → KMeans → 多数投票定队，低置信标 `?`。
3. **pose 模型升级路径**：n→s→m，720p 下关键点更稳，不改代码。
4. **号码识别低清路线排序**（A/B/C/D 四条，治本是 B 重训低清数据，但当前优先 D「team+号码候选集排除」成本最低）：
   - A. 文本检测先行定位号码区（DB/CRAFT 模型，成本中）
   - B. SoccerNet 数据降到 20-40px 重训（治本，成本高）
   - C. VLM（Qwen-VL/GPT-4V）直接看 crop（成本低，要花钱）
   - D. team 已分队的 5 个候选号码里排除（开放题变选择题，成本最低，**优先**）

## 9router 崩溃根因（避免重蹈）

会话用 C1 路由，后端 codex/gpt-5.5。9router 在 Anthropic↔OpenAI 协议转换大上下文（>500 条消息）时偶发 400 client_error。

**新会话规则**：
- 控制上下文 < 500 条，超了就开新会话
- 大上下文别用 C1/codex 路由
- transcript 旧档：`~/.claude/projects/-Users-zhangwendong-basketball-sam/8030b9f6-5f87-4b53-982c-61010c6c5aa7.jsonl`（22MB，可 grep 查历史细节）

## 新会话第一句话建议

> 读 basketball-sam/SESSION_HANDOFF.md，我上次卡在 keypoint_mapper_v3.html 战术板标注，要识别中场附近的点（iShot_2026-07-06_13.54.38.png）。继续。
