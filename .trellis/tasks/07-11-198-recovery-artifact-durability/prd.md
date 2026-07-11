# E0：198 恢复与实验产物持久化

## Goal

在不丢失当前 320 MB 本机实验资产的前提下恢复 198 的可审计运行能力，并把远端执行从易丢失 `/tmp` 改为持久 run directory + scratch 分层。

## Requirements

- 先持久化本机 `/tmp/cba_tracking_cycle` 与 `/tmp/cba_c`，再处理远端恢复。
- 生成包含相对路径、size、SHA-256、来源 commit 的 manifest。
- 不将视频、GT、权重、jsonl/mp4 纳入 Git。
- 198 必须通过本机/带外控制台检查；SSH 当前 connection closed，禁止无限远程重试。
- 控制台先采集 `systemctl status ssh`、`journalctl -u ssh -b`、`sshd -t`、磁盘/inode、内存、load、用户 shell 与登录启动脚本。
- 修复前不得重装系统或升级 torch/driver/boxmot。
- 恢复后必须验证 GPU、driver、venv、CUDA 和 100 帧 smoke。
- 新产物根目录使用 `~/basketball-artifacts/<run-id>/`；`/tmp` 只存可重建 scratch。

## Acceptance Criteria

- [ ] 两个本机 `/tmp` 目录已有持久备份和 checksum，随机抽 10 个文件验证一致。
- [ ] 198 SSH 可稳定执行 3 次连续只读 health check。
- [ ] GPU、driver、`bb_venv`、`sam3_venv` 状态记录完成。
- [ ] 100 帧 detection/tracker smoke 通过且输出进入持久 run directory。
- [ ] 写出故障根因和恢复步骤，不只记录“重启好了”。

## Human Gate

需要用户或有控制台权限的人执行系统级诊断。代理不得猜 root 密码、绕过 SSH 安全或擅自重装。

