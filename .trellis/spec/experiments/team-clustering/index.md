# team_clustering 子目录规范

> 3 个独立工具，处理同一 tracks.jsonl 但输出不同视图。

---

## 文件清单

| 文件 | 输入 | 输出 | 用途 |
|------|------|------|------|
| `make_full_sheet.py` | tracks.jsonl | full team cluster sheet | 全队聚类预览 |
| `make_red_sheet.py` | tracks.jsonl | red team sheet | 红队单独 |
| `render_team_video.py` | tracks.jsonl | mp4 | 队伍聚类可视化 |

---

## 共同约定

### 输入 tracks.jsonl
复用 `consumers/tracks-io/index.md` 中的 `TrackRecord` 规范。读取时按 `obj_id` 分组。

### 输出路径
当前多数硬编码 `/tmp/`（参考 `make_full_sheet.py:4` 的 `OUT = "/tmp/kali_full/CONTACT_FULL.jpg"`）。

**反模式（待规范化）**：
- 硬编码 `/tmp/` 或 `/Users/d0ng/...`
- 输出路径无后缀区分（full / red 混用同名）

### PIL vs OpenCV
仓库两个工具用 PIL（`make_full_sheet.py:2` `from PIL import Image`），一个用 OpenCV（`render_team_video.py`）。**保持各自工具的原有栈**——不强求统一。

---

## 三工具差异

### make_full_sheet.py vs make_red_sheet.py

两份 sheet 的关键差异：
- `make_full_sheet.py`：所有队伍，每行 5 cols
- `make_red_sheet.py`：仅红队（筛选 `cls == "player_red"`）

共享的 grid 生成逻辑应**考虑提取**，但目前**不强制**（避免一次性改动）。

### render_team_video.py

- 与 `consumers/sam3_overlay.py` 功能重叠（都是 tracks → 视频）
- 区别：本工具叠加"队伍聚类色块"，不是单 bbox
- 待规范化：迁出到 consumers 或保持独立

---

## Pre-Development Checklist

修改前必读：

1. `consumers/tracks-io/index.md` — TrackRecord 复用
2. `consumers/scripts/index.md` — env / argparse / main 模式
3. `experiments/index.md` — R&D 阶段总则

---

## Quality Check

- [ ] 输入文件用 argparse 或 env（不硬编码路径）
- [ ] 输出目录 `mkdir(parents=True, exist_ok=True)`
- [ ] 大文件 grid 生成时不一次性加载全图（用 thumbnail）
- [ ] print 状态行带 `flush=True`
- [ ] 不修改 TrackRecord 字段（读时转 dict，写时如需新格式另起 spec）