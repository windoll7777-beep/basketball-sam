# tracks.jsonl I/O 规范

仓库所有 CV 流程共享同一种 track 记录。本规范约束 jsonl 的读写。

---

## DTO：`TrackRecord`

**唯一已沉淀的 dataclass**：`tracks_writer.py:9-44`

```python
@dataclass(frozen=True)
class TrackRecord:
    frame_idx: int
    obj_id: int
    cls: str
    x1: int
    y1: int
    x2: int
    y2: int
    score: float
```

字段含义：
- `frame_idx`：视频帧号（从 0 开始）
- `obj_id`：跟踪 ID（同一物体跨帧共享）
- `cls`：类别字符串（"player" / "referee" / "ball" 等）
- `x1, y1, x2, y2`：bbox 左上/右下像素坐标
- `score`：检测置信度

派生属性（`tracks_writer.py:21-29`）：
- `cx`, `cy`：bbox 中心
- `area`：bbox 面积

`to_json()`（`tracks_writer.py:31-44`）输出额外字段：`cx`, `cy`, `area`——便于下游直接读，不用重算。

---

## 写规范

**必须**用 `write_track_record`（`tracks_writer.py:47-48`）：

```python
from courtstate.consumers.tracks_writer import TrackRecord, write_track_record

with out_path.open("w", encoding="utf-8") as f:
    for det in detections:
        rec = TrackRecord(
            frame_idx=int(det["frame_idx"]),
            obj_id=int(det["obj_id"]),
            cls=det["cls"],
            x1=int(det["x1"]),
            y1=int(det["y1"]),
            x2=int(det["x2"]),
            y2=int(det["y2"]),
            score=float(det["score"]),
        )
        write_track_record(f, rec)
```

### 反模式（明确禁止）

1. **直接用裸 dict 写 jsonl**——`overlay_tracks.py:33-41` 的 `load_by_frame` 现在就用 dict，且 `rfdetr_botsort_run.py:??` 写时直接 `json.dumps(d)`。  
   → 应该先 wrap `TrackRecord` 再 `write_track_record`，**保证所有字段对齐**。
2. **每条记录字段不齐**——有的有 `score` 有的没，下游解析要写 try/except。
3. **`ensure_ascii=False` 漏掉**——`write_track_record:48` 已设；自定义写时必须也设（防止中文 cls 名被转义）。

---

## 读规范

### 模式 A：按 frame 索引（用于渲染）

证据：`sam3_overlay.py:37-41`、`overlay_tracks.py:33-41`

```python
from collections import defaultdict

def by_frame_idx(dets: list[dict]) -> dict[int, list[dict]]:
    b: dict[int, list[dict]] = defaultdict(list)
    for d in dets:
        b[int(d["frame_idx"])].append(d)
    return b
```

用途：渲染时按 `cap.read()` 的当前 `fi` 直接 `by_frame.get(fi, [])`。

### 模式 B：按 obj_id 分组（用于时序处理）

证据：`sam3_overlay.py:54-56`

```python
by_oid: dict[int, list[dict]] = defaultdict(list)
for d in tracks:
    by_oid[int(d["obj_id"])].append(d)
```

用途：temporal smoothing / IoU-based 匹配 / 轨迹分析。

### 模式 C：直接 stream（用于大文件）

ponytail：当前都是全量 `json.loads` 进内存。如果文件 >1GB，应改 yield：

```python
def iter_tracks(path: Path) -> Iterable[dict]:
    with path.open() as f:
        for line in f:
            line = line.strip()
            if line:
                yield json.loads(line)
```

升级触发：内存吃紧（`tracks.jsonl > 2GB`）或检测帧数 > 50k。

---

## 字段约定

| 字段 | 类型 | 必填 | 说明 |
|------|------|------|------|
| `frame_idx` | int | ✅ | ≥0，按视频帧号顺序（不一定连续） |
| `obj_id` | int | ✅ | 同一物体跨帧共享；新生物体分配新 id |
| `cls` | str | ✅ | 当前用法：`player` / `referee` / `ball` / `basketball`；新增类别需在 index.md Quality Check 加项 |
| `x1, y1, x2, y2` | int | ✅ | 像素坐标；`x2 > x1`、`y2 > y1` 必须成立 |
| `score` | float | ⚠️ 强烈建议 | SAM3 multiplex 阶段必填；早期 RF-DETR 可能缺——读时用 `d.get("score", 0.0)` |
| `cx`, `cy`, `area` | float / int | ❌ 派生 | `to_json()` 自动写入；读时直接用 |

### 身份渲染扩展（可选）

号码锚定的渲染/人工验收文件可以在基础 `TrackRecord` 字段之外追加：

| 字段 | 类型 | 说明 |
|---|---|---|
| `identity_id` | str | 最终内部身份键；pending 使用 `pending:t<source>` |
| `jersey_number` | `Optional[int]` | 球衣号码元数据，**不得复用为 obj_id** |
| `team` | str | A/B/U；pending 是否灰显由 decision_tier 决定 |
| `decision_tier` | str | `auto_number` / `manual_lock` / `manual_waiver` / `pending` |
| `source_tracklet_id` | int | 原始 tracklet id，便于回滚和逐轨复查 |

硬约束：`obj_id` 始终是内部唯一整数；同一帧不同 entity 不能共享 obj_id。跨队同号
必须是不同 obj_id。`overlay_tracks.py` 对旧文件保持兼容：缺这些字段时仍显示旧 obj_id；
有 `jersey_number` 时标签显示号码，有 `decision_tier=pending` 时灰显。

### 字段扩展流程
1. 修改 `TrackRecord`（`tracks_writer.py:9-44`）
2. 更新 `to_json`（`tracks_writer.py:31-44`）和 `area` 派生
3. 更新本文件"字段约定"表
4. **全仓 grep 旧字段**——所有读这个字段的代码都要同步
5. 跑现有测试 `pytest courtstate/consumers/test_tracks_writer.py` 验证向后兼容

### `team_id` 扩展（待实现）

球队聚类接入主路时，禁止直接把 `cls` 改成 `player_red` / `player_blue` 来表达队伍。

正确契约：

| 字段 | 类型 | 说明 |
|---|---|---|
| `team_id` | `str | None` | 可选；建议值 `red` / `blue` / `unknown`；不影响 `cls=player` |
| `team_score` | `float | None` | 可选；球队聚类置信度 |

Wrong：

```json
{"cls":"player_red","obj_id":7}
```

Correct：

```json
{"cls":"player","obj_id":7,"team_id":"red","team_score":0.91}
```

原因：`cls` 表示物体类别，`team_id` 表示队伍属性；混在一起会破坏 tracker / overlay / tactics 的跨层读取。

---

## 测试

**唯一测试**：`test_tracks_writer.py:39`（39 行）。覆盖 `TrackRecord` 派生属性和 json round-trip。

新增检测脚本时应补对应测试（不在本次 spec 范围，但写入 PR checklist）。
