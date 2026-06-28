# Consumers 包规范（CV/视频分析脚本工具集）

> 定位：`courtstate/consumers/` 是 **CV/视频分析脚本工具集合**——11 个独立脚本，互不依赖，靠 env vars 或 argparse 触发，输出 mp4 / jsonl / overlay 帧。不是后端、不是前端、不是 library。

---

## 文件清单

| 文件 | 行数 | 职责 |
|------|------|------|
| `overlay_tracks.py` | 95 | env-driven 把 tracks.jsonl 画到原视频 |
| `sam3_overlay.py` | 203 | argparse 版同功能，支持 smoothing / temporal / area-outlier |
| `sam3_run_v9.py` | 147 | SAM3 inference 主流程（v9） |
| `sam3_run_v10.py` | 275 | SAM3 inference 主流程（v10） |
| `sam3_pull.py` | 90 | 从 AutoDL 拉取 SAM3 结果 |
| `sam3_tracker.py` | 83 | SAM3 track 工具 |
| `rfdetr_botsort_run.py` | 400 | RF-DETR + BoT-SORT，写 SAM3 兼容 tracks.jsonl |
| `tracks_writer.py` | 48 | `TrackRecord` dataclass + 写 jsonl（**唯一已沉淀的 DTO**） |
| `test_tracks_writer.py` | 39 | 唯一存在的测试 |
| `court_detector.py` | 482 | court detection 主逻辑 |
| `kali_court.py` | 244 | kali court calibration |
| `tactics_board.py` | 153 | 2D 战术板（court homography + tracks） |

---

## Pre-Development Checklist

修改 `consumers/` 下任何文件之前，**必读**：

1. `script-conventions.md` — 单脚本工作约定（env/argparse 选择、main 模式、print 规范）
2. `tracks-io.md` — tracks.jsonl 读写规范（**所有碰 jsonl 的脚本必须先读这个**）
3. `../../spec/guides/code-reuse-thinking-guide.md` — 写新工具前先搜是否已有
4. `../../spec/guides/cross-layer-thinking-guide.md` — 跨脚本数据流变更时必读

---

## 运行主路决策

### Tracker 选择

`rfdetr_botsort_run.py` 是当前检测 + 追踪主 runner：

| Env | 允许值 | 默认 | 说明 |
|---|---|---|---|
| `VISION_TRACKER` | `occluboost` / `botsort` / `boosttrack` / `hybridsort` | `occluboost` | tracker 选择；A/B 时显式设置 |
| `VISION_REID` | `0` / `1` | `0` | 默认关闭；启用时必须传 ReID 实例，不传字符串名 |
| `VISION_NOTRACK` | `0` / `1` | `0` | 只检测不追踪，用于隔离 detector 问题 |
| `VISION_MAX_FRAMES` | int | `0` | `0` 表示全量；smoke 用小值 |
| `VISION_RESUME` | `0` / `1` | `0` | 断点续跑 |

**Gotcha**：CUDA device 传整数 `0`，不要传字符串 `"cuda"`。`CUDA_VISIBLE_DEVICES=cuda` 会破坏 torch 设备解析。

### supervision 定位

`supervision` 只能作为胶水层 / A/B 工具箱引入，不作为主架构重写触发器：

- `sv.Detections`：可作为 RF-DETR / YOLO / SAM / tracker 中间格式
- `sv.ByteTrack`：只做 baseline，对照 `occluboost` / `botsort`
- `sv.InferenceSlicer`：优先用于篮球小目标 recall 实验
- `sv.PolygonZone` / `sv.LineZone`：等 homography 稳定后再接战术统计

Wrong：一次性把 `overlay_tracks.py`、主 runner、tracks schema 全改成 supervision。

Correct：新增独立 `sv_bytetrack_run.py` 做 smoke；结果稳定后再局部迁移 annotator / slicer。

## Quality Check

提交前自检：

- [ ] 写 jsonl 是否复用 `tracks_writer.TrackRecord`？（不直接用裸 dict 序列化）
- [ ] 读 jsonl 是否走 `frame_idx` 索引 / `obj_id` 分组？（参见 `sam3_overlay.py:37`、`sam3_overlay.py:55`）
- [ ] 输入触发方式选择合理？（env vars 用于快速复现，argparse 用于正式运行）
- [ ] tracker / ReID / no-track / resume 是否通过 env 明确配置？（不要硬编码实验开关）
- [ ] 若引入 supervision，是否先做独立 A/B 脚本，而不是改主路？
- [ ] `main()` 返回 `int`，脚本尾部 `sys.exit(main())`（参见 `overlay_tracks.py:94`）
- [ ] `print()` 是状态行（带 `flush=True`，参见 `sam3_overlay.py:145`），不是调试输出
- [ ] 所有函数签名带类型注解（参见 `sam3_overlay.py:44`、`tracks_writer.py:9`）
- [ ] 长路径未硬编码——通过 env / argparse / 默认常量（参见 `overlay_tracks.py:19-22`）
- [ ] 不引入新的外部依赖除非必要（仓库目前只用 stdlib + cv2 + numpy；supervision 例外也必须先 A/B）

---

## 何时更新本规范

- 新增/删除脚本文件 → 更新上面文件清单
- 新增 `TrackRecord` 字段 → 更新 `tracks-io.md` 第 R? 节
- 发现新的反模式 → 写进对应 spec 文件的反模式章节
- 包职责变更（如新增 web 层）→ 拆出新包，不要把 consumers 撑成"什么都放"