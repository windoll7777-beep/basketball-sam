# CBA 同队同时组件时序难负样本审计

## 结论

这轮没有再让 owner 标注，也没有引入非 CBA 素材。我们利用 CBA3 已保守重放的 provisional
component 和“同一帧两个空间分离的人必定不同”这一硬约束，补出了此前缺失的同队时序
hard negative。结果证明通用 KPR 的质量加权多帧池化仍不足以解决同队球员跳号：AUC
0.844444，same/different 分布大幅重叠，因此不能产生阈值、不能训练、不能改变生产身份。

## 数据构造

- 输入：CBA3 f323–443 lineage component replay；15 个 provisional component、445 个
  assigned observation、35 个 unknown observation。
- same：一个 component 的有序观察切成互不重叠的左右时间半段，每侧 4–8 帧；得到 9 对。
- different：两个 component 必须同帧出现、稳定 observed team 相同、box IoU <= 0.10，
  再取 anchor 前后最多 24 帧内每侧 4–8 个同 component 观察；得到 15 对。
- 合计：24 pair、48 sequence、237 个去重 sample、108 个唯一帧。
- 35 个 unknown 没有被强制归入任何 component；所有 pair 都是 provisional single review，
  `gold_eligible=false`、`training_allowed=false`。

正式 package：

`/Users/zhangwendong/.codex/visualizations/2026/07/17/019f6da6-2357-7780-86ae-fb0ea1133e37/crossgame-cba-test3-v1/impure-localization-v1/simultaneous-component-benchmark-v2`

package manifest SHA256：

`db8a124c048c60cba5948718d9acecd21c3cb2b59f5e186f999814f646d6c1f8`

## 隐私与身份安全

- GPU 公开 ledger 只有 samples、pose tracks、sequences；component ID、pair ID、label、
  hard-negative 原因只留本地 private ledger。
- pose 使用每 sample 唯一的匿名数值 handle，而不是 component/tracklet 分组 ID。
- 首次 KPR 运行暴露旧 runner 仍强制读取 `tracklet_key`。它在写 embedding 前失败，没有
  产出半套可用结果；修复后 runner 可在不泄漏 component key 的前提下输出匿名 handle。
- evaluator 在打开 private ledger 前验证 benchmark、远端 materialization、pose、KPR 的
  全部 checksum、coverage 和安全 flags。

## bb198 运行证据

- GPU Gate：NVIDIA GeForce RTX 3060 Ti，driver 580.173.02；最小 CUDA tensor 成功。
- 视频：`cba_test3.mp4`，SHA256
  `820e4935c77a8031f4bc4e2ea5c2efefe843d0a634cc73234c14f75b0fd90671`。
- 远端物化：CPU core 0、1 thread、nice 15；108 帧、237 sample。
- pose：237/237，缺失 0；pose SHA256
  `2b96029b6a5f1c11271b1a0aee4ceefe94cf005986ca47ef93a52b40ba76fd94`。
- KPR：GPU 0、batch 8、CPU core 0、1 thread；237/237 embedding、237/237 target prompt，
  embedding SHA256
  `e25f03510b901967ab318109936ae538aaf592a95ade26d2289caffed0c8ddcf`。
- 任务后 GPU 0% / 15 MiB，load average 0.25 / 0.23 / 0.19；无 CPU fallback、无 SAM、
  无 EasyTier 重启。

## 效果

| 指标 | 结果 |
|---|---:|
| same pair | 9 |
| 同队同时 hard negative | 15 |
| feature unavailable | 0 |
| target prompt 完整 | 100% |
| hard-negative rank AUC | 0.844444 |
| same distance | 0.078434–0.453676 |
| hard-negative distance | 0.216172–0.514330 |
| hard negative 落入 same 范围 | 11/15 |
| same 落入 hard-negative 范围 | 3/9 |
| proposed threshold | null |

正式 evaluation SHA256：

`b9c72d6c21ef6e13d6b1fd133a840b1ed0a27fab30137f7784bd46d09feceaaa`

同一输入独立复跑与正式 evaluation 逐字节一致。

## 对主线的含义

1. 这批样本终于补到了真正针对痛点的“同队、同场、同帧”难负例，而不是再扩大容易样本。
2. 结果直接否定“把通用 KPR 多帧平均一下就能稳定区分同队球员”的路线；它可以作为一路
   weak evidence，但不能单独决定连接/断开。
3. 这 24 对目前是冻结开发基准，不是训练集。要进入篮球专用 temporal encoder 训练，仍需
   独立双审 CBA Gold、更多比赛、game-level train/tune/test 隔离和固定 promotion Gate。
4. 后续模型应学习身体分区、可见性/姿态、球队内细粒度外观、号码与时间上下文，并显式
   输出 uncertainty；完全不可观测或证据冲突时继续保留 unknown。
