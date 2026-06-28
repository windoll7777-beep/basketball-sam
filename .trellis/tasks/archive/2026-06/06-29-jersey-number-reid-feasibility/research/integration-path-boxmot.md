# Research: 号码识别接入 boxmot 的集成路径

- **Query**: 号码识别如何融入 boxmot 关联?boxmot ReID 接口接受什么?号码是离散标签不是向量,如何适配
- **Scope**: mixed(外部 boxmot 源码 + 本项目 `rfdetr_botsort_run.py`)
- **Date**: 2026-06-29

## 结论(先给)

boxmot 的 ReID 关联 **只吃特征向量**,不吃离散标签。三条集成路径,按改动量排序:

1. **后处理号码投票(最小改动,推荐先试)** — tracker 跑完 tracks.jsonl,离线给每条 track 的 crop 跑号码识别,按 track 内多数投票定号;**不入 tracker 关联环**。能修"track 内号窜",修不了"交错瞬间号跟错人"。
2. **伪 ReID 向量注入 tracker** — 把号码 one-hot / 号码分类器的 penultimate embedding 包成 `get_features` 接口,塞给 boxmot `reid_model`。改动中,但 boxmot 的 `embedding_distance` 用 **cosine**,离散 one-hot cosine 退化(同号=1/异号=0),会压掉 osnet 的连续外观信息 → 需拼接(concat)两向量。
3. **改 association 层(最重)** — fork boxmot,在 `associate()` 里加"同号才允许关联"的硬约束。违反"不魔改依赖"原则,不推荐。

## Findings

### boxmot ReID 接口只接受特征向量

源码 `boxmot/reid/core/reid.py`(master 分支):

```python
class ReID:
    def process(self, payload, **kwargs):
        """Run ReID model forward pass."""
        ...
        return {"_features": self.model.get_features(payload["boxes"], payload["image"])}
    def postprocess(self, features, **kwargs) -> np.ndarray: ...
    def __call__(self, inputs, boxes=None, **kwargs) -> np.ndarray: ...  # 返回 (N, D) 特征矩阵
```

- 关键:`self.model` 必须有 `get_features(boxes, image) -> ndarray`。本项目已踩坑(journal 行 183-184,`rfdetr_botsort_run.py:175-186`):不能传 `ReID` 高层 wrapper(没 `get_features`),必须传 `ReID(...).model`(后端)。
- 关联层 `boxmot/trackers/association/matching.py:85`:
  ```python
  def embedding_distance(tracks, detections, metric="cosine"):
      det_features = np.asarray([...])  # (N, D)
      ...
      cost_matrix[i,:] = cdist(track_features, det_features, metric)  # cosine
  ```
  **确认:关联 = 特征向量的 cosine 距离**。track 端用 `track.smooth_feat`(滑动平均的 ReID 向量)。

### 号码是离散标签,不是向量 — 适配方式

号码(0-99)和 ReID 向量(256-512 维连续)语义不同。三种适配:

| 适配法 | 做法 | 优劣 |
|---|---|---|
| **号码 one-hot + concat osnet** | `[osnet_vec(512) ; onehot(num)(100)]` → 612 维 | 简单;但 cosine 对 one-hot 段不敏感,需分段归一化 |
| 号码分类器 embedding | 用 uncertainty-jnr 的 `forward_features`(ViT backbone 输出,见下)当 ReID 向量 | 向量连续、cosine 友好;但**丢失号码语义**(backbone 是为号分类训的,不是为 ReID 拉同ID) |
| 硬约束同号 | 关联前过滤"号不同"的配对 | 最准但侵入 boxmot 内部 |

**关键发现**:uncertainty-jnr 的 `TimmOCRModel`(`src/uncertainty_jnr/model.py:178`)有 `forward_features(x, t, size) -> torch.Tensor` 方法,返回 ViT backbone 的 embedding(分类前的特征向量)。理论上可当 ReID 向量喂 boxmot —— **但它返回的是"号识别任务"的特征,不是"同一性判别"特征,用于 ReID 关联语义错位**。osnet/msmt17 才是正经 ReID 特征。

### 本项目现有接入点

`courtstate/consumers/rfdetr_botsort_run.py`:
- 行 178-186:`use_reid` 开关 + `reid_model = ReID(reid_name, ...).model`,默认 `osnet_x1_0_msmt17.pt`(boxmot 自动下)。
- 行 194:`kwargs["reid_model"] = reid_model` + 行 196 `kwargs["with_reid"] = True`。
- 行 218-222:已有 `lambda_emb_multiplier` / `asso_func` 参数为减串号调过(journal exp5 lambda=3.0 负优化)。

**最小集成切入点 = 行 186 之后**,新增:跑号识别模型 → 拼向量 → 包成带 `get_features` 的对象传 `reid_model`。但要重写 boxmot 期望的 `get_features(boxes, image)` 接口签名。

## 最小集成路径(若选路径 1 后处理投票,改动最小)

**不改 tracker**,只加离线后处理脚本(符合 `experiments/` 独立工具规约):

1. 新建 `courtstate/experiments/jersey_number/predict_tracks.py`:
   - 读 `tracks.jsonl`(复用 `consumers.tracks_writer.TrackRecord`)
   - 按 track_id 分组 crop,每条 track 抽 N 帧(如每 10 帧 1 张,避开遮挡帧用 legibility 或 score 过滤)
   - 调 uncertainty-jnr 的 `predict_images.py` 逻辑(ViT-B checkpoint)批推理
   - track 内多数投票(+ 用 `uncertainty` 过滤高不确定帧)→ 定该 track 的最终号码
   - 输出 `tracks_with_jersey.jsonl`(原 schema + `jersey_number`/`jersey_conf` 字段)
2. 用于:(a) 可视化叠加号 (b) 作为"号码真值"评估 tracker 串号(对账 id 互换)
3. **不解决实时关联**,但先验证"我们的画质能不能认出号" — 这是 prd 验收标准之一。

→ 路径 1 不根治 id 互换,但是路径 2/3 的前置验证(号都认不出,谈不上融入关联)。

## Caveats

- boxmot master 分支文件路径可能和 198 机装的版本不一致(本地无 boxmot 可 import 验证);集成前需在 198 机 `python3 -c "import boxmot; print(boxmot.__version__)"` 确认 API。
- uncertainty-jnr 推理输入 ViT 224×224,我们球员 crop ~60-100px 宽 → **上采样 ~2-4x**,号清晰度是核心瓶颈(见 `画质-分辨率门槛.md`)。
- `forward_features` 是私有方法语义,后续版本可能改名;包一层 try/except。
