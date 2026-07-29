# CBA3 component 时序 KPR 与跨比赛决策

## 结论

CBA3 的保守 component 局部关系对通用 KPR 是可分的，但仍不能产生跨比赛生产阈值。
CBA3 单帧和质量加权多帧 AUC 都是 1.0，多帧没有新增排序收益。后续 final identity-atom
对账发现，最初用于 Window 2 的 raw-track 多帧池在三条 case 上跨过已裁决的 different
边界，因此旧 pooled 跨比赛结论已被精确 endpoint-anchor v2 取代。

v2 中 Window 2 AUC 为 0.9875，跨比赛合并 AUC 为 0.988971；分布仍重叠。用 CBA3
单 anchor 分离区间中点回测 Window 2，5 个 confirmed different 全部检出，但会误切
2 个 same。漏检变成误切并不意味着可用于生产。

因此：不产生生产阈值，不自动连接身份，不开放训练；standalone generic KPR 阈值路线
正式冻结。KPR 只保留为后续篮球专用时序身份 encoder 的一项 weak evidence。

## 本地 component 审计包

路径：

```text
crossgame-cba-test3-v1/impure-localization-v1/
  component-temporal-kpr-audit-v1/
```

- 完整 reviewed relations：32（29 lineage + 3 terminal adjacent）；
- 可评：18 same + 3 different；
- 排除：6 uncertain + 5 endpoint touching unknown；
- 无标签 samples：187；唯一帧：103；每个 eligible side 平均 6.5 帧；
- package manifest SHA256：
  `b5d093c1f9f721734b9fe64e787732d897e9817b373ff2dbe4d07ac91563dbab`；
- samples SHA256：
  `c62ff19b37a6e36cabc774d7f3a62488f2cf3e9d881e60265994b78c327cb742`；
- private cases SHA256：
  `83c0f643438a21fd1faa1b5d32ae57ef2c201b4576b39a1764f7b289a02e95ea`；
- pose tracks SHA256：
  `82b0d80dc0e5a9f1fe4aae4ed8708826c5dc3210c8f16461f67c58d2f73e77e0`；
- 两次独立构建整目录逐字节一致；GPU staging 不含 `private_cases.jsonl`。

## 远端输入处理与资源边界

初次 rsync 在慢链路上只传入 3/103 张帧和一个 rsync 临时文件；它们没有进入运行输入。
bb198 已有原视频：

```text
/home/d0ng/basketball-sam/input_video/cba_test3.mp4
```

视频 SHA256：
`820e4935c77a8031f4bc4e2ea5c2efefe843d0a634cc73234c14f75b0fd90671`。

Linux 与 Mac 的 q95 JPEG 探针 SHA 不同，因此没有把远端 JPEG 冒充本地冻结 JPEG。
`materialize_endpoint_video_frames.py` 单独绑定视频、原公开 samples、OpenCV absolute seek、
q95、CPU threads=2、103 张派生帧 SHA 和 rebound samples：

- materialization manifest SHA256：
  `1c38e278586f1ee60d1c9c0fedf251e16a6684af985b348fd8fdc9c929402afa`；
- rebound samples SHA256：
  `5cd56efb156125a2d9ca6165bfa54f4f473f8948a7beeff54964156e7584c918`。

两次物化启动错误都发生在解码前：第一次缺少一个 JSONL helper 依赖，第二次是 CLI 参数
名未转发到内部函数。修复后增加 CLI 回归；第三次完成 187 samples / 103 frames。

## GPU 运行证据

远端路径：

```text
/home/d0ng/basketball-artifacts/continuous-tracking/
  component-temporal-kpr-cba3-v1/{staging,run-v1}/
```

- live Gate：RTX 3060 Ti 8 GB、driver 580.173.02、CUDA tensor 成功；
- 任务前：GPU 0%、15 MiB，load average 0.24/0.33/0.54；
- GPU 0，`taskset -c 0-2`，CPU threads=2，nice 10；
- pose model SHA256：
  `dbe539ea268db2534390942cfdf206e521f376f19e5415967a57f6a2ddfa3c90`；
- pose：187/187 full hits，missing 0；pose manifest SHA256：
  `b64a9f54af480c84a0a085d8390025b26b830676797b090a116cd72367406480`；
- KPR checkpoint SHA256：
  `9bea1e6dd887fb7af8c2f154912cce846c8c809c4c2357df4b89282889b31a20`；
- config SHA256：
  `3fbb3cd97452095d8dc400d536596bd184af3156fd78e92724668b702d8a4524`；
- 只在核对 checkpoint 后对本进程使用 `TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1`；
- embeddings：187/187，target prompt 187/187，mean quality 0.648852；
- embeddings SHA256：
  `75fcf7304b00c11ec20786cc095da724e94627095f94a43d3d394e7245a2f2a8`；
- KPR manifest SHA256：
  `15ed0c9ab1f696e379474a6bb2bb96c1c6dd1c2c230da462d3420478958bea60`；
- 任务后：GPU 0%、15 MiB，load average 0.59/0.37/0.38。

没有安装依赖、没有 CPU fallback、没有重启 EasyTier、没有运行 SAM。

## 私有对账

CBA3 报告 SHA256：
`a87816f8f8e6787c25c0c59905047ba095e0e2d999cc89e4fcc06c78c38182fd`。

单帧 anchor：

- same n=18，0.011645–0.266055；
- different n=3，0.346475–0.421974；
- AUC 1.0，完全分离。

质量加权多帧：

- same n=18，0.031028–0.250506；
- different n=3，0.353630–0.368825；
- AUC 1.0，完全分离；相对单帧 AUC delta 0.0。

多帧没有产生排序增益，且仍只有 3 个 provisional different；报告固定 threshold null。

## 跨比赛泛化（精确 anchor v2，当前有效）

Window 2 exact-anchor 报告 SHA256：
`b338968af5a6af4c8c76b4beb0ad0361070a228743ea0be74db1b79f733730fb`。

跨比赛 v2 报告 SHA256：
`cb9ace7f0f8cb4ec7674d04364e1ff2abcccb71ccb10a041f6f7de06de8be555`。

- Window 2：16 same + 5 different，exact-anchor AUC 0.9875，不完全分离；
- CBA3：18 same + 3 different，single-anchor AUC 1.0，局部完全分离；
- combined：34 same + 8 different，统一使用 `exact_single_anchor_endpoint`，AUC 0.988971；
- combined same max 0.393923，different min 0.346475，仍重叠；
- CBA3 single-anchor midpoint 0.306265 回测 Window 2：5 TP / 2 FP / 0 FN，precision
  0.714286，different recall 1.0；
- proposed production threshold：null；
- final role：`weak_evidence_only`。

历史 `crossgame-generalization.json` 的 SHA256
`96e8a422838ed0163bdccfcb623749e3aa09d7506711401b3d7cf8551ad9d03d` 保留作 provenance，
其中 pooled AUC 0.863971、Window 2 2 FN 和 0.134876/0.141956 两个 hard-negative 判断均
已 supersede，不能再引用为当前模型证据。

## 污染根因

Window 2 raw track `0:13` 的最终 atom 为：a00 f150–170、a01 f174、a02 f178–179、
a03 f202 起。170→174、174→178、179→202 三条 transition 都已双审为
`different_identity`。旧 endpoint pool 却让 `boundary-009/010/011` 的至少一侧同时包含
两个 atom；质量加权后看似很小的距离实际上混合了不同人。

新 evaluator 对 gap 只取冻结的 `left_frame/right_frame`，对 continuous 只取 split 两侧
最近的有效 observation，并在报告中固定 `anchor_only=true`、
`pooling_contamination_excluded=true`。它复用已有 GPU embeddings，没有新跑 GPU、SAM
或 CPU fallback；正式结果与独立复跑逐字节一致。

## 下一工程方向

1. 不再为 generic KPR 换 threshold，且不再把未经 final atom scope 验证的 raw-track pool
   当身份序列；
2. 把当前 component sequence、可见性/质量、pose、球队/角色和运动上下文设计为篮球专用
   8–16 帧 encoder 的输入合同；
3. 在双审/冻结 split 完成前只建立 dataset adapter 和 benchmark，不训练、不伪标签；
4. hard negatives 必须来自 identity-pure 的 4–8 帧序列；Window 2 的 a01 只有 f174
   单观察，不能靠复制帧或跨 atom 补齐，优先从新冻结比赛收集同队交叉、背面、低清和
   遮挡恢复；
5. 后续晋升仍看跨比赛错误合并率、IDF1/AssA 和 unknown 安全性，不看单场演示。
