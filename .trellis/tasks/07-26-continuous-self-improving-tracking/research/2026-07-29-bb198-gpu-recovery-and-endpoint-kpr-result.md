# bb198 GPU 恢复与 endpoint KPR 审计结果

## 结论

bb198 的 GPU 故障已经闭环：原因是已加载的 535.309.01 内核模块与 580.173.02
用户态 NVML 不匹配，不是 GPU 硬件损坏。用户批准维护窗口后执行一次受控整机重启，
模块和用户态统一到 580.173.02，CUDA 与原有服务全部恢复。EasyTier 未被重启或修改。

冻结的 endpoint KPR 审计随后完成。KPR 有开发信号，但 confirmed same/different 距离
重叠，未通过预先冻结的完全分离 Gate。因此不产生 Window 4 阈值，不运行该分支的 SAM
或自训练，不改变生产身份关联。

## 恢复证据

- 重启前 boot ID：`46425436-ba98-4a7f-aea4-b6f95c19d8c7`；
- 重启后 boot ID：`361fd9db-f236-42e7-ba23-c4b12cf15150`；
- IP 保持 `192.168.22.198`；
- NVIDIA kernel module：`580.173.02`；
- NVML/driver：`580.173.02`；
- `nvidia-smi`：RTX 3060 Ti 8 GB，命令成功；
- 最小 CUDA tensor：成功；
- 18/18 容器恢复，无 unhealthy；SSH、RustDesk active；
- 空闲后 GPU 回到约 15 MiB、0% utilization，任务未遗留占用；
- bb198 上未发现 EasyTier service/process，机器使用物理接口 `enp6s18`；本次没有对
  EasyTier 做任何操作。

## 冻结输入和隐私边界

本地 artifact：

```text
gold0-cba-test1-w2-f150-270/atom-safe/disagreement-review-v1/results/
owner-adjudication-v1/endpoint-audit-v1/
```

- 22 cases，122 个 endpoint sample，85 张唯一帧；
- `samples.jsonl` SHA256：
  `8b449d2a9d71e9f641d60693edce96a02b24deed65e2509a038fb3fcc9538233`；
- `pose_tracks.jsonl` SHA256：
  `0e682a54b25b0266bc2b0a4f3e539d889274f287aadabecca1959a4734653fdf`；
- 远端只收到无标签 samples、pose tracks、帧和 extractor；
- `private_cases.jsonl` 始终只在本地，GPU 输出回传后才对账；
- 1 个 `uncertain` case 继续排除，不因模型分数改写人工结论。

远端 staging：

```text
/home/d0ng/basketball-artifacts/continuous-tracking/endpoint-audit-v1/staging/
```

远端 run：

```text
/home/d0ng/basketball-artifacts/continuous-tracking/endpoint-audit-v1/run-v1/
```

本地回传：

```text
gold0-cba-test1-w2-f150-270/atom-safe/disagreement-review-v1/results/
owner-adjudication-v1/endpoint-audit-v1/gpu-run-v1/
```

## 运行约束与可复算证据

- Python：`/home/d0ng/bb_venv/bin/python`；
- Torch：`2.12.1+cu130`；CUDA：13.0；
- GPU：0；KPR batch：8；CPU threads：2；
- 外层限制：`taskset -c 0-2`、nice 10；
- KPR checkpoint：`/home/d0ng/kpr/pretrained_models/kpr.pth.tar`；
- checkpoint SHA256：
  `9bea1e6dd887fb7af8c2f154912cce846c8c809c4c2357df4b89282889b31a20`；
- config SHA256：
  `3fbb3cd97452095d8dc400d536596bd184af3156fd78e92724668b702d8a4524`；
- PyTorch 2.6+ 默认 `weights_only=True` 无法加载该可信旧 checkpoint；在校验固定权重
  SHA 后，只对本次进程设置 `TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1`，没有写持久环境、
  没有安装或升级依赖；
- CUDA 不可用即失败，没有 CPU fallback。

Pose 结果：

- 85/85 唯一帧、122/122 框；
- `pose_hit=122`，`small_hit=0`，pose quality mean 1.0；
- pose 输出 SHA256：
  `a5d0ccda282b0f4243b4ee5a6e609fff49d2c52a8b2cacd01923c72a2000954c`。

KPR 结果：

- 16 batches，122/122 embeddings；
- target prompt：122/122，missing 0；
- mean quality：0.695924；
- embeddings SHA256：
  `3c7bb8f4f0a7028e27c221f272b40994d6b3516e56d2d9576d9673960b4fc241`；
- KPR manifest SHA256：
  `667f53e13460f39a8ae455606eb0d27de83cfc716e24c2ab294294aa7f801bc3`。

## 私有 ledger 对账结果

本地 evaluator 连续运行两次，报告逐字节一致：

```text
gpu-run-v1/kpr-evaluation.json
```

报告 SHA256：
`9fbd146cba24436c856a50fbe495be4328756ee726cc859e82c56985910a7540`。

- cases：22；eligible：21；excluded uncertain：1；
- feature unavailable：0；target prompt coverage：1.0；
- confirmed different：n=5，min 0.134876，median 0.314330，mean 0.305862，
  max 0.512907；
- confirmed same：n=16，min 0.082473，median 0.171326，mean 0.170308，
  max 0.292828；
- rank AUC：0.725；
- complete same/different separation：false；
- proposed Window 4 threshold：null；
- status：`development_signal_insufficient`；
- production/training eligible：false。

关键重叠不是边缘数值误差：两个 confirmed different FN 的距离分别只有 0.134876 和
0.141956，落在 same 分布内部；而最大的 same 为 0.292828。其他 three different 的
距离为 0.314330、0.425242、0.512907，说明特征能识别一部分明显换人，却不能安全覆盖
低清、短间隔或同制服困难例。对 window 2 继续调阈值只会把开发集过拟合成好看数字。

## 决策与下一步

1. endpoint KPR 分支以负结果关闭；不在 window 2 调阈值，不在 Window 4 盲测 KPR；
2. 不为该分支运行 SAM，也不启动伪标签或 teacher-student；
3. gap/continuous detector 继续保持 `advisory_only`；
4. 下一条主线建立 raw-track 完整性 Gold，纳入 non-candidate 边界，测真实 FN、recall、
   within-track drift 和错误首次发生层；
5. 只有 Gold 数量和 hard negatives 足够后，才训练篮球场景的多帧时序身份模型，并继续
   以错误合并优先的 calibrated precision Gate 晋升。
