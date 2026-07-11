# E2：跨比赛验证集与整场 Pilot

## Goal

在恢复后的 198 上验证 per-shot tracking 管线能否跨球队/场馆/镜头条件稳定工作，并用一场完整比赛测量真实运行与人工成本。

## Requirements

- ≥3 场比赛、12–20 clips；train/tune/test 固定且 test 不调参。
- cut GT 与 player GT 分开标注，不能重定义 GT 迎合算法。
- 复验 shot detection、live/nonlive、OccluBoost、team、Kali court 输出。
- 输出 per-clip 和 per-game 指标，不把跨 clip id 重置造成的 artifact 当真实性能。
- 至少一场完整比赛支持断点恢复，记录 wall time/FPS/VRAM/disk/retry。
- 记录 IDsw/player-minute、uncertain/player-minute、QA minutes/game-hour。

## Acceptance Criteria

- [ ] 验证集 manifest 和 checksum 固定。
- [ ] 12–20 clips 全部完成同口径评测。
- [ ] shot boundary 在 ≥3 视频独立 GT 上评测。
- [ ] 一场整场 pilot 完成并可 resume。
- [ ] 质量、运行成本、人工成本均有报告。
- [ ] 给出是否进入 consumers 的明确 gate 结论。

