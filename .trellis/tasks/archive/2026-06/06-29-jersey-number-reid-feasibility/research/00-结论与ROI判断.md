# Research: 总结论 — 可行性定级 + 最小路径

- **Query**: 号码 ReID 治 id 互换在本项目可行吗?可行(免训练)/需微调/需大量训练/不可行
- **Scope**: mixed
- **Date**: 2026-06-29

## 定级

**需轻量微调(中等投入),非"免训练直接用",也非"不可行"。**

具体:免训练用 uncertainty-jnr ViT-B 足球 checkpoint **可作为冷启动基线 + tracklet 投票验证画质**,但因 (a) 域差距(足球→篮球)(b) 分辨率门槛(60-100px crop)直接准确率会显著低于 86%,**根治 id 互换需要篮球域微调**。

## 三档定级依据

| 档 | 做法 | 能否根治 id 互换 | 投入 |
|---|---|---|---|
| 免训练直用 | uncertainty-jnr ViT-B 足球 ckpt + tracklet 后处理投票 | ❌ 后处理不改关联,只标注;但能**量化串号** | 低(1 脚本) |
| **轻量微调(推荐)** | 上面 + Roboflow 篮球号数据微调 ViT-B,再注入 boxmot 关联 | ⚠️ 部分根治(号清晰帧能区分,模糊帧仍靠 osnet) | 中(微调+集成) |
| 大量训练 | 从头训篮球号 ReID 一体模型 + fork boxmot association | ✅ 理论根治 | 高(数据收集+依赖魔改) |

## 推荐最小路径(分阶段,先验证再投入)

### 阶段 0(先做,0 训练)— 画质验证 + 串号量化

1. 198 机 `gdown` 下 uncertainty-jnr ViT-B checkpoint(`16npJY-gyboRE_HNTQI1dC_fIxh3oxa0S`)。
2. 从 `cba_test1.mov` 的 tracks.jsonl 抽 id 串号 tracklet(journal exp2 的 339 次),每 tracklet 抽 10-20 帧 crop。
3. 喂 `predict_images.py`,看 `pred_score`/`uncertainty` 分布 + 肉眼对比。
4. **决策点**:若 tracklet 内多数帧(>40%)能稳定认出号 → 进阶段 1;若 <20% → 号码路线在此画质下不可行,转 team-clustering(方向1)。

### 阶段 1(后处理投票,不入 tracker)

- 新建 `courtstate/experiments/jersey_number/predict_tracks.py`(按 `experiments/` 规约,独立工具)。
- tracklet 内投票定号,输出 `tracks_with_jersey.jsonl`。
- 价值:可视化 + 串号对账(哪两个 id 实际是同一人)。
- **此阶段就能回答 prd 验收标准**,是否值得进阶段 2 看结果。

### 阶段 2(可选,若阶段1有效)— 注入 boxmot 关联

- 把号识别包成 `get_features(boxes, image)` 接口,与 osnet 向量 concat 喂 `reid_model`。
- 改动点:`rfdetr_botsort_run.py:186` 之后(详见 `integration-path-boxmot.md`)。
- 风险:boxmot cosine 关联对 one-hot 段不敏感,需分段归一化调试。

## 与已有方向的关系(不重复造轮子)

journal 行 186-188 已列 5 个减串号方向,号码识别是方向2。**方向1(team-clustering HSV 色聚类)最务实且项目已有雏形**(`make_red_sheet.py` 的 player_red/blue)。建议:

- **短期**:team-clustering(方向1)先上,跨队不串直接砍掉一大半串号。
- **中期**:号码识别(方向2)作 team-clustering 的补充 —— 同队内同色球员(如两队都穿白)才需号码区分。
- 号码识别不必"根治所有串号",只补 team-clustering 搞不定的那部分(同队相似球员)。

## 投入产出

| 项 | 估计 |
|---|---|
| 阶段0 实测 | 半天(下权重+抽帧+跑推理) |
| 阶段1 后处理脚本 | 1-2 天 |
| 阶段2 集成 tracker | 2-3 天(含 boxmot API 踩坑) |
| 微调(若需) | 1-2 天数据准备 + 半天训练 |

## 关键不确定项(需实测才能下最终结论)

1. **60-100px crop 号识别准确率**(无论文直接数据,阶段0 必测)。
2. **Roboflow 篮球号数据集规模**(需登录确认)。
3. **boxmot 版本 API**(198 机 `boxmot.__version__` 未确认,集成前核)。

## Caveats

- 本调研为纯文档+源码分析,**未跑任何推理**;所有准确率判断为相对推断,非实测。
- "根治 id 互换"是强目标;号码识别在低画质+遮挡下只能"减少"不能"根治",需管理预期。
- 推荐先做阶段0(成本最低),用数据决定是否继续,避免盲目投入微调。
