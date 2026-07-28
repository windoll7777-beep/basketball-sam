# bb198 GPU 驱动错配与 endpoint 审计输入

## 当前完成态

本地已经冻结 GPU endpoint feature audit 的全部输入；远端计算尚未开始。SSH 到 bb198
正常，阻塞点不是 VPN 或 EasyTier，而是 NVIDIA 内核模块和用户态库版本错配。

## bb198 实测证据

- 主机：`d0ng`；SSH 正常；
- `nvidia-smi`：`Failed to initialize NVML: Driver/library version mismatch`；
- 当前已加载内核模块：`535.309.01`；
- 当前 NVML：`580.173.02`；
- `modinfo nvidia` 指向磁盘上的 `580.173.02` DKMS 模块；
- `nvidia-srv/580.173.02` 已为当前 `7.0.0-28-generic` 内核安装；
- `/dev/nvidia0`、`/dev/nvidiactl`、`/dev/nvidia-uvm` 存在，但 WebKit 进程仍占用
  GPU 设备，因此不能安全热卸载模块；
- Ubuntu 的 `libnvidia-compute-535-server` 当前只是依赖 580 的 13 KB transitional
  package，无法在 `/tmp` 提取出与已加载模块匹配的旧 535 用户库。

本轮没有重启机器、没有重启 EasyTier、没有修改系统软链接、没有热卸载 NVIDIA 模块，
也没有将 GPU 工作静默降级到 CPU。

## 冻结 endpoint 输入

artifact：
`gold0-cba-test1-w2-f150-270/atom-safe/disagreement-review-v1/results/`
`owner-adjudication-v1/endpoint-audit-v1/`

- manifest SHA256：
  `6dcf4bd2b406c9f1d35b916820994906be42a22d061e410453eba174f4cfcdcb`；
- 22 cases：3 FN、7 FP、2 TP、9 TN、1 excluded uncertain；
- 122 个唯一 track/frame endpoint sample，85 张唯一帧，约 32 MB；
- `samples.jsonl` 不含 label、Gold eligibility、detector outcome 或 detector score；
- `private_cases.jsonl` 单独保存最终答案；
- 两次独立构建整目录字节一致；
- window 2 仅作开发诊断，不允许把调参后成绩写成 held-out 结果；
- 默认只跑 global/visible-part/quality-weighted temporal 特征；只有框串人证据充分时才
  对单个事件运行 SAM，不跑整窗 SAM。

## 恢复后的执行门槛

1. 在用户可控维护窗口重启或安全重载 NVIDIA 模块；不由本任务擅自执行；
2. 重新核对 `/proc/driver/nvidia/version` 与 `libnvidia-ml.so` 均为 580.173.02；
3. `nvidia-smi` 成功后再跑最小 CUDA tensor；两项未通过就不发任务；
4. 远端只接收无标签 `samples.jsonl`、85 张帧和 extractor，CPU worker 限制为 2–3；
5. embedding 回传本地后才与私有 cases ledger 对账；uncertain 继续排除在指标之外；
6. 若身体分区与质量加权不能同时压低 7 个 FP、保住 5 个 confirmed different cases，
   停止该特征路线，不继续在 window 2 调阈值。
