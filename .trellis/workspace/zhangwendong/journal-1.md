# Journal - zhangwendong (Part 1)

> AI development session journal
> Started: 2026-06-28

---



## Session 1: Trellis 工程框架接入：从 superpowers-zh 切换到 Trellis 双包规范

**Date**: 2026-06-28
**Task**: Trellis 工程框架接入：从 superpowers-zh 切换到 Trellis 双包规范
**Package**: consumers
**Branch**: `feat/rfdetr-bytetrack`

### Summary

把 basketball-sam 从 superpowers-zh 切到 Trellis monorepo 双包规范（consumers + experiments），写 8 个 spec 文件 + 1 guide，重写 CLAUDE.md，关闭 auto_commit

### Main Changes

# Journal — 2026-06-28

## Branch

`feat/rfdetr-bytetrack`

## Title

Trellis 工程框架接入：从 superpowers-zh 切换到 Trellis 双包规范

## Commits (8)

```
e0dbb66 chore(task): archive 06-28-superpowers-zh-deprecation
57f068c chore(task): archive 06-28-experiments-spec-write
f209a00 chore(spec): 新增 experiments 包规范
0f48d9c chore(task): archive 06-28-consumers-spec-write
65962ba chore(spec): 重构 .trellis/spec 匹配 consumers CV 脚本工具集
354103c feat(consumers): tracks.jsonl → overlay mp4  [pre-existing]
86d1b09 feat(runner): tracker selector ...            [pre-existing]
a44e56b chore(gitignore): ignore .omc ...              [pre-existing]
```

## Summary

把 basketball-sam 项目从 superpowers-zh（20 个 skill 的中文汉化版）切换到 Trellis（项目工程框架），建立项目级规范体系。

## What changed

### 新增
- `.trellis/spec/consumers/{index,scripts/index,tracks-io/index}.md` — CV 脚本工具集规范
- `.trellis/spec/experiments/{index,sliding-window/index,sam3-inference/index,team-clustering/index,court-calib/index}.md` — R&D 脚本规范
- `.trellis/spec/guides/spec-layout-thinking-guide.md` — monorepo spec 布局约束
- `.trellis/tasks/06-28-*` — 4 个 task（3 spec + 1 deprecation）

### 删除
- 16 个 superpowers-zh skill（brainstorming/executing-plans/verification-before-completion/test-driven-development 等）
- 4 个 Trellis 模板 spec（backend/database-guidelines 等 + frontend/ 全套）

### 修改
- `CLAUDE.md` 43 行 → 137 行：从 superpowers-zh 切换到 Trellis
- `.trellis/config.yaml`：注册 2 个包 + session_auto_commit: false

## Key Decisions

### D1: 双包 monorepo
项目代码在 `courtstate/consumers/` 和 `courtstate/experiments/`，分别注册为 Trellis package。spec 树与代码路径 1:1 映射。

### D2: spec layer 必须是子目录
最初把 3 个 spec 文件直接放 `consumers/` 根目录，导致 `_scan_spec_layers` 扫不到（`packages_context.py:30-36`）。纠正为 `consumers/scripts/index.md`、`consumers/tracks-io/index.md`。把这个坑写进 `guides/spec-layout-thinking-guide.md`。

### D3: experiments vs consumers 边界
两个包功能重叠（sam3_inference vs sam3_run_v9/v10、team_clustering vs sam3_overlay）。明确边界："experiments = R&D 探索，consumers = 稳定路径"，并写明"迁出条件"。

### D4: 4 个中文 skill 迁到 zh-cn/
chinese-code-review / chinese-commit-conventions / chinese-documentation / chinese-git-workflow 不依赖 superpowers-zh 框架，迁到 `.claude/skills/zh-cn/`，显式调用。

### D5: session_auto_commit 关
Trellis 默认会自动 commit journal/archive 改动。在 `config.yaml` 设 `session_auto_commit: false`，避免 commit 噪音；journal 写盘但不自动 git。

### D6: install 验证
`@mindfoldhq/trellis@0.6.5` 通过 `npm install -g` 安装，与 GitHub 官方 README 一致。`trellis upgrade` 显示已是 latest stable。

## Tasks (4 archived)

| Slug | Archive path |
|------|--------------|
| `smoke-test-init` | `archive/2026-06/06-28-smoke-test-init` |
| `consumers-spec-write` | `archive/2026-06/06-28-consumers-spec-write` |
| `experiments-spec-write` | `archive/2026-06/06-28-experiments-spec-write` |
| `superpowers-zh-deprecation` | `archive/2026-06/06-28-superpowers-zh-deprecation` |

## Open questions

- `experiments/sliding_window/patch_sw_v8.py` 是当前最佳版本（基于"取版本号最大 + wc -l 非空"规则）；下次新增 v9 时必须更新 spec
- `experiments/sam3_inference/` 与 `consumers/sam3_run_v9/v10.py` 边界仍模糊——下次有具体 SAM3 策略对比需求时再细化
- Trellis workflow.md 没覆盖到"已有项目接入 Trellis"的工作流（模板假设 init 时无 .trellis/）；后续如有需要可写个 bootstrap guide

## Lessons

1. **spec 不能空挂在 package 根目录**——monorepo 模式下 layer 必须是子目录。这是 Trellis init 模板没说清的硬性约束。
2. **superpowers-zh 与 Trellis 功能大面积重叠**——brainstorming/writing-plans/executing-plans/verification-before-completion 都被 Trellis 对应能力替代。两者并存会产生"AI 应该用哪个"的决策噪音，必须二选一。
3. **写 spec 时最难的是"evolve-friendly"**——sliding_window 7 个版本的演进规则需要明确"新增版本必须更新 spec"这种强制动作，否则实验孤儿化。
4. **CLAUDE.md 不该承载 framework 引导**——它应该是项目级 README + 框架入口指针，详细 workflow 放 `.trellis/workflow.md`（Trellis 自动管）或 `.omc/wiki/`（OMC 自动管）。

## Next steps

- 跑 1-2 个真实代码任务，验证 Trellis flow（task create → implement → check → finish-work）
- 如发现 spec 有空缺，回填 `.trellis/spec/<package>/`
- 评估是否需要 `trellis-parallel-implement` 扩展（`coldwateryi/trellis-claude-workflow`，stars=1）

## Tooling notes

- Trellis 0.6.5 安装路径：`~/.nvm/versions/node/v22.22.0/lib/node_modules/@mindfoldhq/trellis`
- `get_context.py --mode packages` 是验证 spec 注册是否生效的标准命令
- `task.py archive` 默认 commit 已关，改 `session_auto_commit: false`


### Git Commits

| Hash | Message |
|------|---------|
| `65962ba` | (see git log) |
| `f209a00` | (see git log) |
| `e0dbb66` | (see git log) |

### Testing

- [OK] (Add test results)

### Status

[OK] **Completed**

### Next Steps

- None - task complete
