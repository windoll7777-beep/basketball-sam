# bb198 GPU 驱动错配与 endpoint 审计输入

> 2026-07-29 更新：本文保留的是重启前的阻塞证据。用户批准受控维护窗口后，bb198 已
> 重启并恢复 GPU；endpoint KPR 审计也已完成。最终证据和负结果见
> `2026-07-29-bb198-gpu-recovery-and-endpoint-kpr-result.md`。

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
  `c71d61ad62aee611471d272a53b46ac9939c8416b3552ef1a4dfe208919a3987`；
- 22 cases：3 FN、7 FP、2 TP、9 TN、1 excluded uncertain；
- 122 个唯一 track/frame endpoint sample，85 张唯一帧，约 32 MB；
- `samples.jsonl` 不含 label、Gold eligibility、detector outcome 或 detector score；
- `pose_tracks.jsonl` 提供相同 122 个无标签框给现有 YOLOv8m-pose，SHA256
  `0e682a54b25b0266bc2b0a4f3e539d889274f287aadabecca1959a4734653fdf`；
- `private_cases.jsonl` 单独保存最终答案；
- 两次独立构建整目录字节一致；
- window 2 仅作开发诊断，不允许把调参后成绩写成 held-out 结果；
- 默认只跑 global/visible-part/quality-weighted temporal 特征；只有框串人证据充分时才
  对单个事件运行 SAM，不跑整窗 SAM。

远端已核实存在 `/home/d0ng/kpr`、KPR checkpoint、`yolov8m-pose.pt`、
`/home/d0ng/reid-r7-runtime/.venv` 和既往成功的 410-sample KPR smoke。适配器复用这些
冻结资源，不重新下载模型；CUDA 不可用时直接失败，CPU 解码线程只允许 1–3。

无标签 staging 已部署到：
`/home/d0ng/basketball-artifacts/continuous-tracking/endpoint-audit-v1/staging/`。
远端 samples、pose tracks、manifest、pose script、KPR adapter 的 SHA256 均与本地一致；
最终 KPR adapter SHA256 为
`dc2df7ca87f0b395b83afdfa60a7e628308465825ea33693acbebf2edb63bfaa`；
目录中不含 `private_cases.jsonl`。远端原始 121 帧目录 checksum 与本地同为
`29cf2b2f4ccf91c200561054cea7208a2c60bd3d9dbc2492b18bbf2aceef1099`，因此不重复传图。

## 恢复后的执行门槛

1. 在用户可控维护窗口重启或安全重载 NVIDIA 模块；不由本任务擅自执行；
2. 重新核对 `/proc/driver/nvidia/version` 与 `libnvidia-ml.so` 均为 580.173.02；
3. `nvidia-smi` 成功后再跑最小 CUDA tensor；两项未通过就不发任务；
4. 远端只接收无标签 `samples.jsonl`、85 张帧和 extractor，CPU worker 限制为 2–3；
5. embedding 回传本地后才与私有 cases ledger 对账；uncertain 继续排除在指标之外；
6. 若身体分区与质量加权不能同时压低 7 个 FP、保住 5 个 confirmed different cases，
   停止该特征路线，不继续在 window 2 调阈值。

GPU Gate 通过后的冻结命令顺序：

1. 使用 `PFE_DEVICE=0`、`PFE_SMALL=120` 和 KPR 自带 `yolov8m-pose.pt`，对 staging
   `pose_tracks.jsonl` 跑现有 `pose_feature_extract.py`；
2. 使用 `/home/d0ng/reid-r7-runtime/.venv/bin/python` 跑
   `extract_boundary_endpoint_kpr.py`，dataset 指向 window 2 `prepared/`，
   `batch-size=8`、`cpu-threads=2`；
3. 只把无标签 embeddings 与运行 manifest 回传本地，再由
   `evaluate_boundary_endpoint_kpr.py` 读取私有 ledger；
4. 只有 confirmed same/different 完全分离、22 个 case 无 feature unavailable 且 target
   prompt 全覆盖，才冻结一个 window 4 threshold；否则报告负结果并停止，不运行 SAM
   或自训练。
