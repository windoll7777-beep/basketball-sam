# consumers 包 spec 编写（覆盖 overlay_tracks 等视频/跟踪脚本）

## Goal

把 Trellis 模板 `backend/` / `frontend/` 替换为能真实指导 `courtstate/consumers/` 包下脚本工作的 `.trellis/spec/consumers/` 规范——以仓库中实际存在的代码为唯一证据，不留 placeholder。

## Background / Confirmed Facts

仓库 `courtstate/consumers/` 是 **独立脚本工具集合**（11 个 `.py`，共 2259 行）：

- `overlay_tracks.py`（95 行）：env-driven，把 tracks.jsonl 画到源视频 → mp4
- `sam3_overlay.py`（203 行）：argparse 版同类工具，支持 smoothing / temporal / area outlier
- `sam3_run_v9.py` / `sam3_run_v10.py`：SAM3 inference 主流程（275 / 147 行）
- `sam3_pull.py`（90 行）：SAM3 结果拉取
- `sam3_tracker.py`（83 行）：SAM3 track 工具
- `rfdetr_botsort_run.py`（400 行）：RF-DETR + BoT-SORT，写 SAM3 兼容 tracks.jsonl
- `tracks_writer.py`（48 行）：`TrackRecord` dataclass + 写 jsonl
- `test_tracks_writer.py`（39 行）：唯一存在的测试
- `court_detector.py`（482 行）：court detection 主逻辑
- `kali_court.py`（244 行）：kali court calibration
- `tactics_board.py`（153 行）：2D 战术板（court homography + tracks）

特征：
- 互不依赖（无内部 import 链）；每个文件可独立运行
- 输入以 env vars 或 argparse 触发
- 输出：mp4 视频 / jsonl / overlay 帧
- 有 `print()` 而无 `logging`（规则 `python/hooks.md` 触发警告）
- 类型注解：sam3_overlay / tracks_writer 完整；overlay_tracks 部分
- `tracks_writer.TrackRecord` 是已沉淀的 dataclass（frozen=True），但 overlay_tracks / sam3_overlay / rfdetr_botsort_run 都直接用裸 dict，未复用 dataclass

仓库现状 spec 树（来自 `tree .trellis/spec`）：
```
.trellis/spec/backend/      ← ORM/DB/error-handling 模板，无对应代码
.trellis/spec/frontend/     ← component/hook/state 模板，无对应代码
.trellis/spec/guides/       ← code-reuse / cross-layer（部分可复用）
```

`backend/index.md` 写死 "**All documentation should be written in English**"——和你的中文环境不符。

## Requirements

### R1 — spec 树改造成 `consumers/` 单包
- 删除 `.trellis/spec/backend/` 和 `.trellis/spec/frontend/` 两个空模板
- 新建 `.trellis/spec/consumers/` 包级规范
- `guides/` 保留，作为跨包共用层（与本次任务无关）

### R2 — consumers 包下三个 spec 文件（最小集）

**R2.1** `.trellis/spec/consumers/index.md`
- 入口：列文件清单 + 用途分类 + Pre-Development Checklist + Quality Check
- 包定位：CV/视频分析脚本工具集（不是后端，不是前端）
- 文件清单 + 每文件 1 行职责说明（基于现有源码）

**R2.2** `.trellis/spec/consumers/script-conventions.md`
- 单一脚本文件的工作约定：env vars vs argparse 何时用、print vs logging、`if __name__ == "__main__"`、`sys.exit(main())` 模式
- 证据：overlay_tracks.py 用 env、sam3_overlay.py 用 argparse（2 个范本）

**R2.3** `.trellis/spec/consumers/tracks-io.md`
- tracks.jsonl 的写入规范：复用 `TrackRecord`（`tracks_writer.py:9`），不要新造 dict
- 读取规范：frame_idx 索引（`sam3_overlay.py:37`）、obj_id 分组（`sam3_overlay.py:55`）
- 反模式：直接用 dict 序列化（`overlay_tracks.py:73-76` 当前就是）

### R3 — 真实代码为唯一证据
- 每个 spec 规则引用 ≥1 个实际文件:行号
- 不抄通用框架建议，不留 placeholder

### R4 — 中英混排接受
- spec 用中文（贴合你的工作语言），但代码标识符、文件路径、env 名保持英文

## Acceptance Criteria

- [ ] `.trellis/spec/backend/` 和 `.trellis/spec/frontend/` 已删除（git ls-files 检查无残留）
- [ ] `.trellis/spec/consumers/{index,script-conventions,tracks-io}.md` 三个文件存在
- [ ] 每个 spec 文件中至少 1 条规则带文件:行号引用
- [ ] `grep -R "To be filled\|TODO: fill\|placeholder" .trellis/spec` 无匹配
- [ ] `python3 .trellis/scripts/get_context.py --mode packages` 输出包含 `consumers` 包，不再有 `backend` / `frontend`
- [ ] `git status --short` 显示 spec 树改动（删 backend + frontend，新增 consumers）

## Out of Scope

- `courtstate/experiments/` 子目录（`sam3_inference/` 等）—— 本次只覆盖 `consumers/`，experiments 留作下个 task
- 不重写任何 `.py` 源码——本次纯 spec 编写
- 不动 `guides/` 目录
- 不写测试覆盖
- 不解决 `print()` → `logging` 的迁移（那是 code task）

## Open Questions

（已通过仓库证据全部回答，无遗留问题）

## Technical Notes

- Trellis workflow 状态：本次任务在 Phase 1 planning 阶段直接收敛（用户已批准 spec 范围）
- 不写 `design.md`（无架构选择）；写 `implement.md`（执行清单）
- Phase 2 用 inline 模式（不派 sub-agent）：直接主会话编辑
- 不创建 git branch（在 `feat/rfdetr-bytetrack` 上直接提交——见 `git status --short --branch`）