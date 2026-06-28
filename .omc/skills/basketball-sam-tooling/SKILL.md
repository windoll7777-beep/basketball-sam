---
id: basketball-sam-tooling
description: basketball-sam 项目工具链速查（本机调试 / 198 远程运行 / Trellis 纪律）
---

# basketball-sam 工具链

## 三层架构
- 全局层 OMC (`~/.claude/`) — agent 编排 / codegraph / wiki / notepad / claude-mem
- 项目层 Trellis (`.trellis/`) — spec / task / journal / breadcrumb / workflow
- 本地层 zh-cn (`~/.claude/skills/zh-cn/`) — 中文环境工具集

## 运行机 bb198
- `192.168.22.198` (x86_64 + RTX 3060 Ti, d0ng)
- 免密: `ssh bb198`（已绑 d198_id_ed25519, publickey only）
- venv 安装日志: `/tmp/bb_venv_install.log`

## Trellis 纪律
- 开工前: 读对应 package spec
- 收尾前: 更新 spec / 写 journal / 跑 trellis-check
