# bb198 Phase 0 安全运行规则

Date: 2026-07-26

## 当前结论

- SSH/EasyTier 链路正常；不需要也不允许把重启 EasyTier 当普通排障步骤；
- CPU load `0.32/0.27/0.26`，可用内存约 `9.9 GiB`；
- swap 已使用 `2.9/4.0 GiB`，说明不宜提高 CPU/数据加载并发；
- GPU 当前不可用：运行中的内核模块 `535.309.01`，用户态
  `libnvidia-ml.so.580.173.02`，`nvidia-smi` 报 driver/library mismatch；
- 这不是追踪任务过重导致的超时，也不是 VPN/EasyTier 根因。

## 调度规则

1. CPU 视频解码/数据处理默认 `taskset -c 0-3 nice -n 10`；worker 从 2 开始，最多 4；
2. 设置数值库线程为 1，避免一个 Python 进程自行占满 CPU；
3. 长任务每 5–10 分钟写 status/checkpoint，产物直接落
   `/home/d0ng/basketball-artifacts/`，不得只留 `/tmp`；
4. GPU 健康检查未通过前，不发 detector、SAM、embedding 或训练任务，也不用 CPU
   强行替代重模型；
5. 每次运行前检查 `uptime`、`free -h`、目标路径和当前已有进程；
6. 网络抖动时停止发新任务，先验证远端进程和产物，不重启 EasyTier；
7. 任何环境升级都不得覆盖既有 venv；使用新 venv/新产物目录做隔离验证。

## GPU 恢复边界

修复需要让内核模块和用户态 NVIDIA 库使用同一版本。可能路径是维护窗口内受控重启
以加载已安装的 580 模块，或由管理员把用户态库恢复到 535；两者都涉及系统级变更。
当前不擅自执行，且不能在有人正常使用机器时重启。恢复后必须依次通过：

1. `nvidia-smi` 正常显示 GPU、driver、显存；
2. 项目 GPU venv 能 import torch 并完成一个小张量 CUDA 运算；
3. 100 帧既有缓存 smoke，不升级依赖；
4. 显存回收、温度和产物 checksum 正常；
5. 再解除 `baseline_manifest.json` 中的 GPU block。

## 当前可以继续的工作

- 基于既有视频帧、detections、tracklets 的 Gold-0 package 构建；
- 人工框/身份/可见性/ghost/duplicate 修正；
- correction replay、MOT GT 导出、约束和 checksum；
- 规则版 track drift/atom boundary 的本地开发和合成测试。
