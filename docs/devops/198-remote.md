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

## venv 分工

| venv | 用途 | 关键包 |
|---|---|---|
| `~/bb_venv` | **RF-DETR / tracker / supervision 主执行环境** | torch 2.6.0+cu124、ultralytics、supervision、boxmot |
| `~/sam3_venv` | SAM3 person mask 流程（保留） | torch 2.5.1+cu121、opencv-headless |
| `~/venv` | 旧 ultralytics 环境（弃用，勿用） | torch 2.9.1（CPU bundle）、ultralytics |

RF-DETR / boxmot / supervision 的活**只走 `~/bb_venv`**。

## 跑任务惯例

```bash
SSHPASS='qpw[' sshpass -e ssh bb198 'cd ~/basketball-sam && \
    ~/bb_venv/bin/python courtstate/consumers/rfdetr_botsort_run.py'
```

输出走 `/tmp/`（不入仓）。需要回来就 `rsync bb198:/tmp/xxx.jsonl /tmp/`。

**避免并发 SSH**：长任务（装包、跑视频）用 `nohup ... &` 丢到 198 本地后台、SSH 立即返回；否则并发短命令会触发 198 的认证失败（`Permission denied`）。

## A/B smoke（boxmot vs supervision）

同一视频 + 同权重，跑两路 tracker，分别 overlay 对比 ID 漂移 / 球 recall：

```bash
VIDEO=/tmp/refs/Basketball_Project/input_video/testing.mp4
MODEL=weights/rfdetr_basketball

# 路 A：boxmot occluboost（主路）
ssh bb198 "cd ~/basketball-sam && VISION_VIDEO=$VIDEO VISION_MODEL=$MODEL \
    VISION_OUT_DIR=/tmp/ab_boxmot VISION_MAX_FRAMES=120 VISION_TRACKER=occluboost \
    ~/bb_venv/bin/python courtstate/consumers/rfdetr_botsort_run.py"

# 路 B：supervision ByteTrack baseline
ssh bb198 "cd ~/basketball-sam && VISION_VIDEO=$VIDEO VISION_MODEL=$MODEL \
    VISION_OUT_DIR=/tmp/ab_sv VISION_MAX_FRAMES=120 \
    ~/bb_venv/bin/python courtstate/consumers/sv_bytetrack_run.py"

# 两路分别 overlay（本机或 198 均可）
OVERLAY_VIDEO=$VIDEO OVERLAY_TRACKS=/tmp/ab_boxmot/tracks.jsonl \
    OVERLAY_OUT=/tmp/overlay_boxmot.mp4 python courtstate/consumers/overlay_tracks.py
OVERLAY_VIDEO=$VIDEO OVERLAY_TRACKS=/tmp/ab_sv/tracks.jsonl \
    OVERLAY_OUT=/tmp/overlay_sv.mp4 python courtstate/consumers/overlay_tracks.py
```

对比口径：同 `VISION_VIDEO` / `VISION_MODEL` / `VISION_CONF` / `VISION_MAX_FRAMES`，只换 tracker。

## 常用命令速查

| 用途 | 命令 |
|---|---|
| 看 198 状态 | `ssh bb198 'hostname; nvidia-smi \| head -20; df -h /tmp'` |
| 同步脚本 | `rsync -aH --exclude '.venv' --exclude 'outputs' ./ bb198:~/basketball-sam/` |
| 拉输出 | `rsync bb198:/tmp/ab_boxmot/tracks.jsonl /tmp/` |
| 跑 RF-DETR | `ssh bb198 'cd ~/basketball-sam && ~/bb_venv/bin/python courtstate/consumers/rfdetr_botsort_run.py'` |
| 看 bb_venv 包 | `ssh bb198 '~/bb_venv/bin/pip list \| grep -iE "torch\|supervision\|boxmot\|ultralytics"'` |

## 风险与边界

- **不要**在 198 上 `git commit` 改动。跑完只产出数据，代码改动回本机。
- **不要**在 198 上写硬编码 `/Users/d0ng/...` 的脚本。`courtstate/experiments/court_calib/court_with_mask.py:12` 是已知反模式，新脚本不要重蹈。
- **不要**在 198 上随意升级 `bb_venv` 的大包。需要新依赖先在本机 `.venv` 验证，再同步到 `bb_venv`。
- 198 上 `~/basketball-sam` 不带 `.venv`（rsync 已 exclude），跑活用 `~/bb_venv`（RF-DETR/tracker）或 `~/sam3_venv`（SAM3）。
