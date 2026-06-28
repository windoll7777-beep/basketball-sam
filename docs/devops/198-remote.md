# 198 远端执行手册

> 198 是 `basketball-sam` 唯一远端执行机。脚本由本机写，198 跑 GPU 任务。

## 角色

| 端 | 职责 | 路径 |
|---|---|---|
| 本机 | 写代码、整理 spec、决策、commit | `/Users/zhangwendong/basketball-sam` |
| 198 | 跑 RF-DETR / tracker / SAM3 / 标定 | `~/basketball-sam`（rsync 拉过的工作副本） |

`bb3`（`MacBook-Pro-5.local` / `10.126.126.3`）已退出现役，不在新工作流里。

## SSH 别名

`~/.ssh/config` 里已有：

```text
Host bb198
  HostName 192.168.22.198
  User d0ng
  PreferredAuthentications password
  PubkeyAuthentication no
  ServerAliveInterval 30
```

非交互访问用 `sshpass`：

```bash
SSHPASS='qpw[' sshpass -e ssh -o StrictHostKeyChecking=no bb198 '...'
```

## 数据流向

```text
本机 commit
   ↓ git pull (rsync 同步脚本到 198)
198 工作副本
   ↓ 跑任务 (激活 venv)
GPU 输出 / jsonl / mp4
   ↓ rsync 拉回 /tmp (不入仓)
本机检查 / 提交脚本改进
```

约定：

- **代码**走 git（commit 拉）
- **数据**走 rsync（不进仓；`/tmp/` 是默认落地）
- **模型权重**不传（HF cache / 198 自下）

## 198 上工作副本

198 上 `~/basketball-sam` 是 rsync 过来的历史版本，**不**配置 `origin` 拉取本机。同步方式二选一：

1. **rsync 整目录**（推荐，大文件友好）：

    ```bash
    rsync -aH --partial --exclude '.venv' --exclude 'outputs' \
        /Users/zhangwendong/basketball-sam/ bb198:~/basketball-sam/
    ```

2. **git pull**（适合 198 已配 `origin` 指向本机局域网裸仓；当前未配，可选未来启用）

## 跑任务惯例

```bash
SSHPASS='qpw[' sshpass -e ssh bb198 'cd ~/basketball-sam && \
    source ~/sam3_venv/bin/activate && \
    python courtstate/consumers/rfdetr_botsort_run.py'
```

输出走 `/tmp/`（`198` 上 `/tmp/` 在另一台机里，**不会**回到本机 `~/`）。需要回来就 `rsync 198:/tmp/xxx.jsonl /tmp/`。

## 常用命令速查

| 用途 | 命令 |
|---|---|
| 看 198 状态 | `ssh bb198 'hostname; nvidia-smi \| head -20; df -h /tmp'` |
| 同步脚本 | `rsync -aH --exclude '.venv' --exclude 'outputs' ./ bb198:~/basketball-sam/` |
| 拉输出 | `rsync bb198:/tmp/rfdetr_198_tracks.jsonl /tmp/` |
| 跑 RF-DETR | `ssh bb198 'cd ~/basketball-sam && source ~/sam3_venv/bin/activate && python courtstate/consumers/rfdetr_botsort_run.py'` |
| 看 venv | `ssh bb198 'ls ~/sam3_venv/bin/python*'` |
| 跑 smoke | `VISION_MAX_FRAMES=60 VISION_NOTRACK=0 ssh bb198 '...'`（同上加 env） |

## 风险与边界

- **不要**在 198 上 `git commit` 改动。跑完只产出数据，代码改动回本机。
- **不要**在 198 上写硬编码 `/Users/d0ng/...` 的脚本。`courtstate/experiments/court_calib/court_with_mask.py:12` 是已知反模式，新脚本不要重蹈。
- **不要**在 198 上升级 `boxmot` / `torch` 之外大包。需要新依赖先在本机 `.venv` 验证，再同步到 198 venv。
- 198 上 `~/basketball-sam` 的 `.venv` 不存在（rsync 已 exclude），跑活用 `~/sam3_venv`。
