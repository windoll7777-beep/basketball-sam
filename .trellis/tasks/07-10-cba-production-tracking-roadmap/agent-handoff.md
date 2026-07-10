# 低成本代理交接手册

## 代理开始前必读顺序

1. `AGENTS.md`
2. `.trellis/workflow.md`
3. `.trellis/tasks/07-10-cba-production-tracking-roadmap/{prd,design,implement}.md`
4. 自己子任务目录中的 `prd.md`、`design.md`（若有）、`implement.md`
5. 子任务 `implement.jsonl` / `check.jsonl` 指向的 spec 与历史结论

## 每次开工模板

```text
Active task: .trellis/tasks/<assigned-task>
只执行该任务，不扩展范围。先读取任务文件和上下文，确认 git 分支/状态。
所有结果必须给出可复现命令、日志/指标、变更文件和未验证项。
达到 stop condition 时提交负结果，不继续发散调研或调参。
```

## 运行规则

- 本机路径：`/Users/zhangwendong/basketball-sam`。
- 远端：`bb198:~/basketball-sam`；198 只跑任务，不改代码、不 commit。
- 198 重活必须带 `taskset -c 0-3 nice -n 10`。
- `~/bb_venv` 用于 RF-DETR/tracker；`~/sam3_venv` 仅用于既有 SAM3/Kali/pose 资产。
- 新依赖先在隔离环境验证，禁止直接升级 `bb_venv` 核心包。
- 视频、GT、权重、jsonl、mp4 放 `/tmp` 或个人数据目录，不进仓。
- 不得提交 `.codegraph/` daemon/index 产物。

## 禁止事项

- 不重启 jersey OCR、pose ReID、简单 team 颜色修 ID、SAM mask 大规模探索。
- 不在同一个 A/B 中同时换检测器和 tracker。
- 不为了指标修改 GT 或筛掉失败帧。
- 不硬编码机器路径进入稳定代码。
- 不把 demo 视频主观观感当作验收。
- 不因候选更新就擅自拉取最新依赖；先锁版本。
- 不代表用户联系供应商、发送邮件、创建账号或接受许可证。

## 完成报告格式

```markdown
## Task
- Trellis task:
- Commit/branch:

## Inputs
- Video/frames:
- Detection checksum:
- GT version:
- Model/weights/license:

## Changes
- Files:
- Data contract changes:

## Validation
- Commands:
- Metrics:
- Runtime/VRAM:
- Failure examples:

## Decision
- Gate passed: yes/no
- Promote/keep baseline/stop:
- Reason:

## Risks and Not Tested
- ...
```

## 提交与收尾

1. 运行任务规定的 self-check/tests。
2. 运行 `git diff --check` 和 `git status --short`。
3. 更新任务结论和 journal；新认知需要时更新 spec。
4. 按项目 Conventional Commit 规范提交，不 amend，不 push。
5. 归档子任务前确认所有验收项有证据。

## 升级给高能力代理/用户的条件

- GT 中同一球员身份无法可靠判断。
- 许可证或数据权利不明确。
- 需要改变 V1 产品定义或 promotion gate。
- 需要采购、联系供应商或使用付费 API。
- 三次实验结果互相矛盾，无法用代码/数据差异解释。

