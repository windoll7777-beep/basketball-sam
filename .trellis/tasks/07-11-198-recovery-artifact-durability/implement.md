# E0 Implementation

1. 用户确认持久备份目标目录和可用空间。
2. 复制本机 `/tmp/cba_tracking_cycle`、`/tmp/cba_c`，生成 SHA-256 manifest。
3. 在 198 控制台采集故障证据；优先检查 sshd 配置/日志、磁盘/inode、OOM、用户 shell 和 `.bashrc/.profile`。
4. 用 `sshd -t` 验证配置后再 restart ssh；保存前后日志。
5. 从本机连续执行 3 次 health check。
6. 检查 torch CUDA：禁止 `CUDA_VISIBLE_DEVICES=cuda`，boxmot device 使用 `0`。
7. 只同步代码，跑 100 帧 smoke。
8. 建持久 run directory 约定和清理策略，更新 `docs/devops/198-remote.md`。

## Stop Conditions

- 磁盘只读、持续 OOM、GPU 驱动错误或 sshd 配置无法通过 `sshd -t`：停止并升级给系统管理员。
- 没有持久备份：不启动新的批量实验。

