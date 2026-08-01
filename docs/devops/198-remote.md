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
  IdentityFile ~/.ssh/d198_id_ed25519
  IdentitiesOnly yes
  PreferredAuthentications publickey
  PubkeyAuthentication yes
  ServerAliveInterval 30
```

已配 publickey 免密，直接 `ssh bb198 '...'` 即可，无需 `sshpass`。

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

198 上 `~/basketball-sam` 是 rsync 过来的工作副本，**不**配置 `origin` 拉取本机。同步走 `scripts/sync-to-198.sh`：

```bash
./scripts/sync-to-198.sh        # 同步代码/文档到 198
./scripts/sync-to-198.sh -n     # dry-run，先看会改什么
```

脚本做的事：从 git 根 `rsync -az` 到 `bb198:~/basketball-sam/`，排除规则覆盖——

- **不同步**（保护 198 执行数据 / 避免回灌）：`.git/ .venv/ __pycache__/ *.pt *.safetensors *.onnx weights/ hf_cache/ outputs/ out/ runs/ frames/ input_video/ *.jsonl *.mp4 *.mov *.avi .claude/ .omc/ .trellis/ *.bak *.bak-*`
- **同步**：`courtstate/` `docs/` `scripts/` `CLAUDE.md` `AGENTS.md` `.gitignore` 等代码与文档。

> 需要拉 198 产出的数据回本机，反向 `rsync bb198:/tmp/xxx /tmp/`（数据不进仓）。

## venv 分工

| venv | 用途 | 关键包 |
|---|---|---|
| `~/bb_venv` | **RF-DETR / tracker / supervision 主执行环境** | torch 2.6.0+cu124、ultralytics、supervision、boxmot |
| `~/sam3_venv` | SAM3 person mask 流程（保留） | torch 2.5.1+cu121、opencv-headless |
| `~/venv` | 旧 ultralytics 环境（弃用，勿用） | torch 2.9.1（CPU bundle）、ultralytics |

RF-DETR / boxmot / supervision 的活**只走 `~/bb_venv`**。

## 跑任务惯例

```bash
ssh bb198 'cd ~/basketball-sam && \
    taskset -c 0-3 nice -n 10 ~/bb_venv/bin/python courtstate/consumers/rfdetr_botsort_run.py'
```

**CPU 限制（强制）**：198 的 CPU（Ryzen 5 7500F）功耗/散热脆弱，跑重活易挂。
所有跑任务一律加 `taskset -c 0-3 nice -n 10` 前缀：
- `taskset -c 0-3`：绑核 0-3（4 逻辑核），留 4 核余量给系统
- `nice -n 10`：降优先级，系统忙时自动让路（不影响 GPU 推理速度）

> GPU 活（RF-DETR/torch 推理）吃 GPU 不吃 CPU，限制 CPU 不影响推理速度；
> 真正压 CPU 的是视频解码/编码（team_cluster/overlay 逐帧 cv2），这些更要加前缀。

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

## 球场空间坐标 pipeline(court-space smoke)

端到端编排器 `courtstate/experiments/hota_eval/run_court_space_pipeline.py`
(tracklets → shots → court 投影(可选 H 时序平滑)→ motion-only 关联 → 场上坐标时序)。
2026-07-30 在 500 帧 CBA 片段真跑通过(A/B 两跑 EXIT=0),要点:

- **Kali 资产**在 `~/kali_assets/`(`model_test.pth`、`kalicalib/`、`config/`)。
  **`--kali-root` 必须指向 kalicalib 包的父目录**(即 `~/kali_assets`,
  不是 `~/kali_assets/kalicalib`)——`KaliCourtEstimator` 内部按
  `from kalicalib.model_resnet import ...` 导入,传错层级会在 stage 2 fail-closed。
- 用 `~/.venv/bin/python`(cv2/torch 齐,smoke 已验证);该 venv **无 scenedetect**,
  有现成 shots.jsonl 时用 `--shots` 提供,绕过 detect_shots 段。
- 整条命令用 `taskset -c 0-3 nice -n 10` 包一层即可,编排器 subprocess 直传 env。
- 产物落 `/home/d0ng/basketball-artifacts/` 新目录(编排器拒绝覆盖已存在目录)。

```bash
ssh bb198 'cd ~/basketball-sam && taskset -c 0-3 nice -n 10 ~/.venv/bin/python \
    courtstate/experiments/hota_eval/run_court_space_pipeline.py \
    --video /home/d0ng/basketball-artifacts/<chain>/input-500.mp4 \
    --tracklets /home/d0ng/basketball-artifacts/<chain>/tracklets.jsonl \
    --shots /home/d0ng/basketball-artifacts/<chain>/shots.jsonl \
    --h-smooth \
    --model ~/kali_assets/model_test.pth --kali-root ~/kali_assets \
    --output-dir /home/d0ng/basketball-artifacts/<new-output-dir>'
```

合同详见 `.trellis/spec/experiments/court-calib/court-space-pipeline.md` 与
`h-temporal-smoothing.md`。

## 常用命令速查

| 用途 | 命令 |
|---|---|
| 看 198 状态 | `ssh bb198 'hostname; nvidia-smi \| head -20; df -h /tmp'` |
| 同步脚本 | `./scripts/sync-to-198.sh`（代码/文档 only，保护 198 执行数据） |
| 拉输出 | `rsync bb198:/tmp/ab_boxmot/tracks.jsonl /tmp/` |
| 跑 RF-DETR | `ssh bb198 'cd ~/basketball-sam && ~/bb_venv/bin/python courtstate/consumers/rfdetr_botsort_run.py'` |
| 看 bb_venv 包 | `ssh bb198 '~/bb_venv/bin/pip list \| grep -iE "torch\|supervision\|boxmot\|ultralytics"'` |

## 风险与边界

- **不要**在 198 上 `git commit` 改动。跑完只产出数据，代码改动回本机。
- **不要**在 198 上写硬编码 `/Users/d0ng/...` 的脚本。`courtstate/experiments/court_calib/court_with_mask.py:12` 是已知反模式，新脚本不要重蹈。
- **不要**在 198 上随意升级 `bb_venv` 的大包。需要新依赖先在本机 `.venv` 验证，再同步到 `bb_venv`。
- 198 上 `~/basketball-sam` 不带 `.venv`（rsync 已 exclude），跑活用 `~/bb_venv`（RF-DETR/tracker）或 `~/sam3_venv`（SAM3）。
