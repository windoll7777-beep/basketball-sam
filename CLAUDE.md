<!--
Trellis 接管说明
================
本文件由 Trellis 接管（替换原 superpowers-zh 引导）。
所有"开工前/收尾前查 skill"的约束改由 Trellis breadcrumb 强制（每轮注入）。

工程框架：Trellis（项目内）+ 4 个中文 skills（zh-cn/）
全局：OMC（~/.claude/）— agent / codegraph / wiki / notepad
-->

# basketball-sam — 工程框架

## 双层架构

```
全局层  OMC (~/.claude/)
        agent 编排 / codegraph / wiki / notepad / claude-mem
项目层  Trellis (.trellis/)
        spec / task / journal / breadcrumb / workflow
本地层  zh-cn/ + 独立 skills
        中文环境工具集（4 个）
```

Trellis 是项目工程纪律的单一真相。所有"开工前/收尾前查 skill"的约束由 **Trellis breadcrumb** 强制注入（每轮 prompt），不再靠 `using-superpowers` 这种 meta skill。

---

## 核心规则（来自原 superpowers-zh，保留精神）

1. **设计先于编码** — 复杂任务先用 `trellis-brainstorm` 写 `prd.md`
2. **规范先于实现** — 修改前读 `.trellis/spec/<package>/<layer>/index.md`
3. **验证先于完成** — Phase 2.2 用 `trellis-check`，不靠口头声称
4. **中文为主** — 沟通/文档/规范用中文；代码标识符、文件路径、env 名保持英文

---

## Trellis 流程（Phase 1 → Phase 3）

```
1. task create              # python3 .trellis/scripts/task.py create "<title>" --slug <slug>
2. prd.md                   # 必填（轻量任务） / + design.md + implement.md（复杂任务）
3. (高风险) grill-me-codex  # 外部 skill，独立可选
4. task start               # 状态 planning → in_progress
5. trellis-implement        # 子 agent / inline 编辑
6. trellis-check            # 质量验证
7. trellis-update-spec      # 沉淀新学到的规范
8. commit                   # 批量提交，不 amend，不 push
9. /trellis:finish-work     # 归档 task + journal
```

详细规约：`.trellis/workflow.md`

---

## 可用 Skills

### Trellis（项目框架，9 个）

| Skill | 触发场景 |
|-------|----------|
| `trellis-brainstorm` | 复杂任务开工前，先把需求落到 `prd.md` |
| `trellis-before-dev` | 写代码前，必读对应 package 的 spec |
| `trellis-spec-bootstrap` | 初始化 / 刷新 `.trellis/spec/` 规范 |
| `trellis-update-spec` | 完工时把新学到的知识写进 spec |
| `trellis-check` | Phase 2.2 质量验证（spec 合规 / 类型 / lint） |
| `trellis-break-loop` | 反复 debug 仍不收敛时，深挖根因 |
| `trellis-channel` | 多 agent 协作 / 后台 worker 派发 |
| `trellis-meta` | Trellis 本身的元信息查询 |
| `trellis-session-insight` | 跨会话检索历史决策 |

### 中文环境（zh-cn/，4 个，需显式调用）

| Skill | 触发场景 |
|-------|----------|
| `zh-cn/chinese-code-review` | 中文 review 沟通（话术 + 分级） |
| `zh-cn/chinese-commit-conventions` | Conventional Commits 中文适配 |
| `zh-cn/chinese-documentation` | 中文排版（空格 / 标点 / 术语） |
| `zh-cn/chinese-git-workflow` | Gitee / Coding / 极狐 GitLab / CNB 接入 |

> 中文 skills **不自动触发**——按需 `/zh-cn/chinese-code-review` 显式调用。

### 不再可用（已删除，被 Trellis 替代）

以下原 superpowers-zh skills 已删除，由 Trellis 对应能力接管：

- `brainstorming` → `trellis-brainstorm`
- `writing-plans` → `prd.md` + `design.md` + `implement.md`
- `executing-plans` → `trellis-implement` (agent)
- `verification-before-completion` → `trellis-check`
- `subagent-driven-development` → `trellis-implement` / `trellis-check` / `trellis-research`
- `dispatching-parallel-agents` → `trellis-parallel-implement` (workflow 扩展)
- `finishing-a-development-branch` → `/trellis:finish-work`
- `systematic-debugging` → `trellis-break-loop`
- `test-driven-development` → 由各 package spec 强制（`consumers/tracks-io` 等）
- `writing-skills` → `trellis-meta`
- `using-git-worktrees` → Trellis 内部按需使用 worktree
- `workflow-runner` → 不需要（独立项目未用）
- `using-superpowers` → Trellis breadcrumb 强制
- `mcp-builder` → 视需要保留（如有 MCP 开发任务再装回）
- `receiving-code-review` / `requesting-code-review` → 由 `trellis-check` 覆盖

---

## 全局规则（来自 OMC）

- **不假完成**：TODO / `.skip` / `.only` / 占位实现都是阻塞，不是证据
- **不自我审批**：同一活跃上下文里写完即通过 = 反模式，必须经独立 verifier
- **保留 commit 决策上下文**：commit message 用 trailer（`Constraint:` / `Rejected:` / `Directive:` / `Confidence:` / `Scope-risk:` / `Not-tested:`）
- **任务前确认分支**：resume / compaction / linked worktree 后必查 `git status --short --branch`

---

## 工具入口

```bash
# Trellis CLI
trellis init / update / upgrade / uninstall / mem / workflow / channel

# Trellis Python scripts
python3 .trellis/scripts/task.py create|start|finish|archive|list ...
python3 .trellis/scripts/get_context.py --mode packages|phase|default

# OMC（~/.claude/）
mcp__plugin_oh-my-claudecode_t__wiki_*
mcp__plugin_oh-my-claudecode_t__project_memory_*
mcp__plugin_oh-my-claudecode_t__notepad_*
```

---

## 仓库特定约定

- **Python**：black + isort + ruff（详见 `~/.claude/rules/python/coding-style.md`）
- **类型注解**：必填；`from __future__ import annotations` 头
- **路径**：不硬编码 `/Users/...` / `/root/...`，走 env / argparse
- **tracks.jsonl**：复用 `consumers.tracks_writer.TrackRecord`（frozen=True）
- **测试**：pytest，mark 分类（unit / integration），覆盖率 ≥ 80%
- **CV 模型权重**：忽略（`*pt` / `*.safetensors` / `*.onnx`）