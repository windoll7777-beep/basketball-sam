# 跨比赛 CBA3 盲选、冻结检测与整轨复核包

## 评估边界

下一窗使用 `cba_test3.mp4` 的 f323–443，共 121 帧。它是不同于
`cba_test1.mov` 的 CBA 比赛/转播素材，约 24.98 fps，可直接复用 Window 4/5 按帧冻结的
detector 参数。该视频历史上参与过 tracker/ReID 开发，因此这里的 blind 只表示：当前
track-atom detector 参数已冻结，且本窗口选择没有读取 boundary/integrity review 或本窗
detector 输出；不得宣称它是全项目从未见过的素材。

50 fps 的 `testing.mp4` 暂不直接套用同一按帧参数。否则 context、guard 与 separation 的
实际时间都会缩短一半；它留到 fps-aware 时间合同明确后再做跨转播域验证。

## 冻结输入

- 视频：`cba_test3.mp4`，SHA256
  `820e4935c77a8031f4bc4e2ea5c2efefe843d0a634cc73234c14f75b0fd90671`；
- team tracklets：12,266 行，SHA256
  `6562a0406de502a6747f5e8a23131ee475efb008b0f5d15da9e25116c25be126`；
- live shots：f25–488、f905–1410、f1608–2101；non-live 区间在窗口选择时显式排除；
- 视频和既有 tracklets 只读传回本机，远端未解码、未运行 CPU 重任务；
- bb198 查询时 RTX 3060 Ti 为 15/8192 MiB、0% utilization，EasyTier 未改动。

## 盲选结果

选择只读取 observation geometry、observed team、gap 与 track churn；
`labels_used=false`、`review_opened=false`、`detector_outputs_opened=false`。使用与 Window 5
相同的 121 帧窗口、stride 1、contact/high-IOA 参数，从三段 live shot 中选出 f323–443：

- 1,090 observations、23 raw tracks；
- 342 same-team contact pair events；
- 370 high-overlap pair events；
- 31 gap events、21 churn events；
- 选择报告 SHA256：
  `bfae46522ec730099899f06d50e8b3ced7a1cb13674bbefdcdcb61c4f467a69b`；
- 独立重复选择逐字节一致。

## 冻结 prediction

本机 OpenCV quality 95 解码 f323–443；使用 Window 4/5 冻结参数：

- gap detector：31 events、2 boundary candidates、0 appearance unavailable；报告 SHA256
  `54ddbafec5420eb67717af3357a9a02c18b932f54de3211d05d2009835bb7348`；
- continuous detector：758 contiguous splits、0 raw/suppressed candidate、0 missing frame；
  报告 SHA256
  `3883c2e63b36a9376baaa84f81ce1a000979b180003dded9e93b5056f4432a9b`；
- 两类 detector 的主跑与独立重复跑均逐字节一致。

以上仍是无答案 prediction，不能报告 TP/FP、precision 或 recall，也不能据此调阈值。

## Whole-track 匿名普查包

全量普查覆盖 23 条 raw track 中全部 21 条至少 2 个 observation 的轨迹；2 条单帧轨迹
排除并保持 unknown。包内有 1,088 张按时序证据图，公开页 leak scan 不含
track/frame/team/score/candidate/detector 字段。

- binding SHA256：
  `82bc788a9649344ee484f59d775929168c214977cc5ccfc9a342f02e7d328a9f`；
- manifest SHA256：
  `9da5b3b95aa70e315105f7169aa66d2d08156ca9edc7d44c53e38fa8161153c6`；
- evidence tree SHA256：
  `80660b77bb76dbd2e34b90198a541585edd5b98cd9823b699b10358523d95838`；
- 主包与顺序生成的重复包整目录逐字节一致。

第一次并发构建时本机数据盘只剩约 121 MiB，两个不完整包写满磁盘并使 OpenCV
`imwrite` 失败。仅删除这两个无 manifest 的可重建半成品后，空间恢复到约 19 GiB；视频、
tracklets、冻结选择和 detector 报告均未受损。随后改为顺序构建并通过完整性核验。

## Owner 回收与跨比赛失败证据

owner 导出 SHA256 为
`e9ce182e8466eac4e18e522c1069c682354ebccf10e7af5492846a8d67b0f421`，21/21 题、顺序
1–21 与 binding 全部通过：

- 11 `pure_track`；
- 6 `impure_track`；
- 4 `uncertain`；
- 17 条可判轨迹 provisional purity 为 64.71%；
- 正式 integrity audit SHA256：
  `dd889d80b70e0a0683a9da2119ecafdd54ba0e92f8f631fea7b4eab66dfd4e83`；
- 主导入与独立重复导入逐字节一致。

整轨/detector coverage 证明两个冻结 gap candidate 中，1 个落在 pure track，记为
provisional false positive；1 个落在 uncertain，排除。6 条 impure track 全部没有 gap 或
continuous candidate，track-level coverage 为 0%。coverage report SHA256：
`3d339f79b1e1005e221db31d9e2a5000c98e0713ae982e72c64e69f95bdd44f4`，独立双跑一致。
boundary precision/recall 仍为 null，不事后调阈值。

## 无候选 impure 的首轮无损二分

label-informed localization selection 明确输出 6 impure、0 selected candidate、6 unresolved，
SHA256 `63c8fddb3726913b9137b7efc6e7323e36b37aa01a25d27b08100be017f5f8be`，双跑一致。

新增首轮 raw-track 入口只物化这 6 条 unresolved impure：活动 `team/gid` 移为 source
provenance，产生 6 个匿名、identity-ineligible root。480 个观察无损拆为 12 个 child：

- child observations：480；
- dropped observations：0；
- unresolved short impure：0；
- detector boundary recall：null；
- 初始二分 manifest SHA256：
  `b7ad1eca0789d034b077ae4910d54f7d7a5cf0b1f8327b78cd120891d33b0bf7`；
- child tracklets SHA256：
  `c8fad5499a2b30ceeea42af8c63043910fced5f2706ee7b3a7e54f10c3a97cb9`；
- 独立重复构建逐字节一致。

12 条 child 的 whole-segment purity 包覆盖全部 480 个观察，无短轨排除；binding 为
`feaa84b9d1f249746dad8321c5bdf4acc83b6f7010853e0274a934907ae04abe`，manifest SHA256
`398caa391a6e432900dd7c2431df28066d4c19d3063937736124d2109d7b625f`。主包/重复包整目录
逐字节一致，公开字段 leak scan 通过。机械中点不算 boundary；等待 owner 判断 12 个 child
是否各自 pure，impure child 再递归二分，uncertain 继续保持 unknown。

## 首轮 child 回收与第二轮无损二分

owner 导出 SHA256 为
`b3c9c9d0593e3f3d2a4008036558780e49cd799d68fa818815148b3d2c117575`，12/12 题、顺序
1–12、review ID 全集和 binding 均通过校验；总复核时长 344 秒：

- 5 `pure_track`；
- 7 `impure_track`；
- 0 `uncertain`；
- 12 条可判 child provisional purity 为 41.67%；
- 正式 integrity audit SHA256：
  `825adad853ffe50278235bac5c193c3ce22c0bd6ab5baf1d776ffb2684a35b7d`；
- audit manifest SHA256：
  `b89d33efd06b20af36da7ba1da82ab3148d6daf8d23cff73457405e2a4af9f2a`；
- 主导入与独立重复导入逐字节一致。

因此首轮中点没有直接成为 identity boundary，purity Gate 仍未通过。第二轮只读取该正式
audit 中 7 条 `impure_track`，不重复拆分或复核 5 条 pure child，也没有 uncertain child
被误送入定位队列。7 条 parent 共 269 个观察无损拆为 14 条 child：

- child observations：269；
- dropped observations：0；
- unresolved short impure：0；
- 二分 manifest SHA256：
  `e7cb0351b68977eb4810d59c63c72b02d1866bb6fb4a1bc3475f2e0e7fccd19e`；
- child tracklets SHA256：
  `35210e0b85d8414533db6c61f256d39a998971678c8aa8ff908d4c4db28ac327`；
- 主跑与独立重复跑逐字节一致。

14 条 child 的 whole-segment purity 包覆盖全部 269 个观察，无短轨排除；binding 为
`16676019bf229b19424b9be3d9b205d62e39cdec6ecb7adb70fcd1ebe8656d7b`，manifest SHA256
`2008edb70be166c30600e80adb052efc58b4a3a9779ee0f43263b51f464d1395`，evidence tree
SHA256 `9357d31cf55848249aede3a96d624aa38adf509594e79b03713f9df8da80e1fb`。主包与顺序生成的
重复包整目录逐字节一致。下一步只复核这 14 条；pure 停止递归，impure 继续二分，uncertain
保持 unknown。即使 sibling child 都 pure，仍需另行复核 join，不能把机械中点自动当换人。

## 第二轮 child 回收与第三轮无损二分

owner 导出 SHA256 为
`d1aee44971f36a77f198787eef9a3dc9a01581e132c33af7d262011fddd8fbfa`，14/14 题、顺序
1–14、review ID 全集和 binding 均通过校验；总复核时长 113 秒：

- 7 `pure_track`；
- 6 `impure_track`；
- 1 `uncertain`；
- 13 条可判 child provisional purity 为 53.85%；
- 正式 integrity audit SHA256：
  `4e1099f0c234690940432992d7862c0f66bf597ae210e9d28a1f6d5890ee2028`；
- audit manifest SHA256：
  `2ee08d14d5a03b2b8a4b7541532c6901047c3215cde7b965a90c88093559f577`；
- 主导入与独立重复导入逐字节一致。

第三轮只读取 6 条 `impure_track`；7 条 pure 停止递归，1 条 uncertain 不强判、不切分，
保持 unknown。6 条 impure parent 共 121 个观察无损拆为 12 条 child：

- child observations：121；
- dropped observations：0；
- held uncertain atoms：1；
- unresolved short impure：0；
- 二分 manifest SHA256：
  `86e5afb086d1b8a30de3ee757be5d90cb0d80f88112f6adf3e2daaf7f3f58b3f`；
- child tracklets SHA256：
  `8af56a24a2b63c47abb4b0cd00843d20f685d08a074a1c453a3ea59c57884f99`；
- 主跑与独立重复跑逐字节一致。

12 条 child 的 whole-segment purity 包覆盖全部 121 个观察，无短轨排除；binding 为
`a3f1246935ba498481ec5ac4edb8d4e0f37171d5f4351811b70f319241bca784`，manifest SHA256
`75849a6255278c292481bb08b911aa0eae27efc2263a4e94c42db3535c43adb2`，evidence tree
SHA256 `d0ef29b5634b990114e4e4dec343c3d872a69ec05144f8778b46285b22f3d46c`。主包与顺序生成的
重复包整目录逐字节一致；下一步只复核这 12 条，继续遵守 pure 停止、impure 递归、
uncertain 保持 unknown 的合同。

## 第三轮 child 回收与第四轮无损二分

owner 导出 SHA256 为
`fd7a831afd4d5538642d7eafa565548cfbcc2544118d299445985726a3cf66c7`，12/12 题、顺序
1–12、review ID 全集和 binding 均通过校验；总复核时长 76 秒：

- 5 `pure_track`；
- 6 `impure_track`；
- 1 `uncertain`；
- 11 条可判 child provisional purity 为 45.45%；
- 正式 integrity audit SHA256：
  `8233ac0befe8215eca1cd37eece50bc11b93088c7bcfd0d63040a2182145d2f1`；
- audit manifest SHA256：
  `1ef1519b404db7f05084260ab7169a3dcf7287a4b9c2ed9e8fdd39355e64194a`；
- 主导入与独立重复导入逐字节一致。

第四轮只读取 6 条 `impure_track`；5 条 pure 停止递归，1 条 uncertain 保持 unknown。
6 条 impure parent 共 58 个观察无损拆为 12 条 child：

- child observations：58；
- dropped observations：0；
- held uncertain atoms：1；
- unresolved short impure：0；
- 二分 manifest SHA256：
  `7f5e9d7d6d09295e695a9592f5aaf1a5fb8219f803e5e35f882dce788b8f4502`；
- child tracklets SHA256：
  `9979bcbcc99c8d94fd79c83a9e19a8e35f2a22671fc8e17b931a1dc9ae93450b`；
- 主跑与独立重复跑逐字节一致。

12 条 child 的 whole-segment purity 包覆盖全部 58 个观察，无短轨排除；binding 为
`bc4a65ddc531e6df472e0ba8bedf23e04a462d3127e35e25c0040f3a5ee35b9d`，manifest SHA256
`4e3cbbc1bf7ed617eb41c87e34cedb199625e37fc9388114207f414154299c75`，evidence tree
SHA256 `1c1b42732fbf1c74706dd94af25fcf2738f3f9ced62bcf585afcc5a96298e8df`。主包与顺序生成的
重复包整目录逐字节一致。下一轮若出现少于 4 个观察的 impure child，将停止机械切半并
进入终端相邻观察对定位，不会牺牲观察或伪造中点边界。

## 第四轮 child 回收与第五轮分流

虽然导出时浏览器 ambient state 停在上一轮标签页，新文件的实际 binding 为正确的
`bc4a65ddc531e6df472e0ba8bedf23e04a462d3127e35e25c0040f3a5ee35b9d`，因此不是旧结果重导。
owner 导出 SHA256 为
`427b77dd9f22e161d5b593f8ada81cd1fdd4fa45e3b931671872b5ecbe55a7c8`，12/12 题、顺序
1–12、review ID 全集均通过；总复核时长 72 秒：

- 7 `pure_track`；
- 5 `impure_track`；
- 0 `uncertain`；
- provisional purity 为 58.33%；
- 正式 integrity audit SHA256：
  `39f13cf3a425bdd86cf72c59b6147890e47e50afac48bb259b3bed39020a8acf`；
- audit manifest SHA256：
  `3ca1baec1c3aea5b7b87ff5a1e405458084e0cdaa36b645dbfa66b2eb1ab71dc`；
- 主导入与独立重复导入逐字节一致。

第五轮对 5 条 impure 做 lossless gate：4 条仍满足每侧至少 2 个观察，拆成 8 条 child、
23 个观察；另 1 条只有 3 个观察（f369–375），无法无损二分为 2+2，停止机械切半并登记
`too_short_for_lossless_bisection`：

- dropped observations：0；
- bisected impure atoms：4；
- unresolved short impure atoms：1；
- 二分 manifest SHA256：
  `4538c784f4454c71f09e2ed44f938517a4a0a8071b441a02e96d2ecef09ce817`；
- child tracklets SHA256：
  `1f332dad4509c0b04b7c579371136d8266304f8b6fbd338c0eb25040e326bdc1`；
- unresolved ledger SHA256：
  `7078cee79b2c65b530c31d3d16a029e798c4af75ff4cc6d16ad345d7ae4ef2f3`；
- 主跑与独立重复跑逐字节一致。

8 条 child 的 whole-segment purity 包覆盖全部 23 个已二分观察，无短轨排除；binding 为
`17b61a91cced6f90a9390b94f9370c28974d33393852405aeb84422981ae44a1`，manifest SHA256
`a800c4b66e69856c3688734c51792005dfa51d382bc5acc4c7b7517ac7d4b627`，evidence tree
SHA256 `48cfdb0deeb37f09cec6408b68817779821ab936ee844fc9256803e6ae389879`。主包与顺序生成的
重复包整目录逐字节一致。先复核这 8 条 whole-segment child；3 观察 unresolved 将另用
相邻观察对终端定位，避免在一个页面混合“整段是否纯净”和“相邻是否同人”两种语义。

## 第五轮 child 回收与终端 unresolved 精确入队

owner 导出 SHA256 为
`f2c22cfcbab1a02ad48c724ec627dd0e0ce12052df4bb0053fa01af0a59dfaad`，8/8 题、顺序
1–8、review ID 全集和 binding 均通过校验；总复核时长 61 秒：

- 4 `pure_track`；
- 1 `impure_track`；
- 3 `uncertain`；
- 5 条可判 child provisional purity 为 80%；
- 正式 integrity audit SHA256：
  `e3e57a669fbef229e7dcc9d5e3d7972184153b1a49f532d2a34e3ec52501d3d3`；
- audit manifest SHA256：
  `d649e08845c65ba77f82ebfcaa7f61835c597dce07724b8dc5366686f49013f9`；
- 主导入与独立重复导入逐字节一致。

唯一 impure child 只有 2 个观察（f431、f443），round 6 没有继续切半：0 child、1 terminal
unresolved、3 uncertain 保持 unknown、4 pure 保留 provenance、`dropped_observations=0`。
round 6 manifest SHA256 为
`420e474ac3be0f87d0c62be6aee3d235a9b8a54079aa43268bf10378ba1d9e2c`，unresolved ledger
SHA256 为 `2bb10d4c419170583b44f4b5965e844dec1d13d58f48a54042715960ee8d6eaf`，双跑一致。

既有终端选择器默认读取一代 audit 中全部 impure；在 round 5 同时包含 4 条已成功二分
parent 和 1 条 unresolved 时，会把前四条重复入队。新增可选
`--unresolved-bisection-manifest`，只有在以下 checksum/coverage 全部成立时才精确筛选：

- bisection manifest 的 tracklets、source manifest、purity audit 与 CLI 输入一致；
- 同目录 unresolved ledger 匹配 outputs checksum、summary count 与真实观察 metadata；
- bisected parents 与 unresolved parents 互斥，且并集完整覆盖 audit 的全部 impure；
- identity/training 关闭、advisory-only、dropped observations 为 0。

真实双跑分别得到：

- round 5 的 3 观察 unresolved：2 个相邻对，selection SHA256
  `c606fdd73c66dc98d46de33e94293e1689c255175c77fbcb42971ee00780466c`；
- round 6 的 2 观察 unresolved：1 个相邻对，selection SHA256
  `6ab7ce64c39f3ac121f544780574a214bb9dd124e8384dc14988e6e4145908ca`。

两者都固定 `terminal_unresolved_scope=true`、`boundary_pair=true`、
`source_detector=exhaustive_adjacent`，detector recall 仍为 null。为避免浏览器多标签混淆，
分成先 2 题、后 1 题两个极短包：

- 2 题包 binding
  `8ffa66c705d233ef25f8e1851a1f177e799ae39f45109defb0e4b266c0d63589`，manifest SHA256
  `21b7b7c0f9bafd9726270ab0b6b28293ca8a6e811dfe29c10713337863ded21d`；
- 1 题包 binding
  `3b8102e40679780f2d0a7e41403ee317f30ce83aa3482319f9799a1671128e37`，manifest SHA256
  `2dabb906dd921df15fd267571b42341394d948252015be6e291243ac8e82028f`。

selection 与 review package 均独立双跑逐字节一致，两个公开包的 atom/frame/detector leak
scan 均通过。完整 direct suite 为 22 个脚本、81 项检查；变更 Python 文件 Ruff、
`py_compile`、Trellis task validate 与 `git diff --check` 通过。全目录 Ruff 仍报告一个
本次未改的既有 F841（`test_build_localized_track_atoms.py` 的 `second_manifest`），未借本轮
顺手修改无关测试。

## 终端相邻对回收与全谱系 join 队列

两个 terminal unresolved 包均已回收并做正式、独立重复导入：

- round 5 的 2 题提交 SHA256
  `a4195bd41dbc3b9252a050bb826fe480ed6c9a489d8582aad525ea36e4025c15`，结果为
  1 `different_identity`、1 `same_identity`、0 `uncertain`；正式 localization audit
  SHA256 `fec5cdaf8c92148440587eb34a0ab1979c8848030df5b2e9a18a36c3457039f0`；
- round 6 的 1 题提交 SHA256
  `3457673e54fdef82d17f8ee0c43424d37370756a4b9fb42d66f1a5b2c00bc694`，结果为
  1 `different_identity`、0 `same_identity`、0 `uncertain`；正式 localization audit
  SHA256 `4cc1bd1af6165da3f6fb73606976643ed13244215d35b055b3a736b265b2dfb3`；
- 两份 audit 都是 advisory-only、provisional single review、禁止训练，且
  `detector_boundary_recall=null`；终端人工穷举只定位 observed change，不冒充 detector
  召回。

lineage follow-up 原实现只能接一份 `--adjacent-audit`，若直接进入最终 join 复核，会在
输入 provenance 中漏掉另一轮终端结果。CLI 现支持按证据生成顺序重复传入，并在全部 audit
范围内统一校验模式、安全标志、summary 题数、规范 label、exhaustive source、anchor、最终
leaf、review ID 与相邻边界对唯一性。uncertain edge 也会先跨 audit 汇总，允许共享中间观察
的链形成 stable-endpoint bridge；重复 ID/边界或非最终 leaf 均失败关闭。

真实 CBA3 运行有 6 个匿名 root、35 个最终 leaf，得到 29 个尚未复核的 cross-leaf join、
0 个 uncertain bridge、共 29 题；selection SHA256
`55adbc37f5b675885bd9320eec30d687ae4149bd799332857ecfbae8ff40ddb1`，主跑与独立重复跑
逐字节一致。盲审包使用每侧 1 个放大稳定观察，不自动播放，binding 为
`b23a639d274a0875e31f1e3c5996e7c03c263cc21e899515be12b2f663d866d3`，manifest SHA256
`b4ea9108923b0f64a96a34b186fc8d3e73a4b628100a0f9b8e835ebd366f5f35`；58 个 evidence crop
逐项 checksum 复验、公开字段 leak scan 与整目录独立重复构建均通过。当前等待 owner 复核
这 29 个 join；完成前不能把 pure leaf 自动合并，也不能开启训练或身份晋升。

## 全谱系回收与保守组件重放

owner 的 29 题导出 SHA256 为
`466ab6ea187f76f2c5df29d461cf13374776b7ddc98048bebec1112ec4092d4f`，29/29 题、顺序
1–29、review ID 全集和 binding 均通过；总复核时长 57 秒：

- 22 `same_identity`；
- 1 `different_identity`；
- 6 `uncertain`；
- 正式 lineage localization audit SHA256：
  `bf3c8b3a7d9fc8db72833f7829fb77b8bb05ef9a5fe8e82b96b0083fef7fbd61`；
- audit manifest SHA256：
  `2d02e4a6678d746e6e2da4f52f1b0c2002e5b5ada6376070dbcda0e14d711662`；
- 主导入与独立重复导入逐字节一致，detector recall 仍为 null。

导入器的 `coarse_localization_required` 是通用 impure-localization 状态，不能直接回答
“35 个 final leaf 最终怎样连接”。因此新增确定性 lineage component replay，沿 selection
绑定链读取 root、6 轮 bisection、5 份 purity audit、2 份 terminal adjacent audit、lineage
package/private decisions 和正式 audit。所有 checksum、summary、final-leaf 覆盖与 N-1
terminal coverage 均失败关闭；只 union 两端都已进入安全组件的 same，different/uncertain
断开，whole-segment uncertain leaf 全部保持 unknown。

真实 CBA3 重放结果：

- 6 个 root、35 个 final leaf，其中 28 pure、5 uncertain、2 个 terminal impure 已由穷举
  adjacent 精确拆开，0 个 terminal unresolved；
- 22 条 same join 中 17 条应用，另外 5 条因触及 whole-segment uncertain leaf 被安全拦截；
- 最终形成 15 个 provisional identity component；
- 480 个观察中 445 个进入组件、35 个保持 unknown、0 dropped；
- component 大小从 1 到 109 个观察；所有行仍为
  `identity_eligible=false` / `training_allowed=false`，没有 `gid` 或 `global_person_id`；
- 固定 `additional_manual_review_scheduled=false`，本 CBA3 窗口不再开启同类人工细分题。

component manifest、report、tracklets SHA256 分别为
`4460659c05ebaa9a74f5de2061e783e14dacd122f0b7d187c9facf3475bd775c`、
`7f31a9befca5c2eacb5dd26af29199b3ee81f69ec58c4511fdc59c598aa1d31e`、
`a865a7918ebf39e49a3fef6aa78d36522818770d054609f02f5b305dc174a6d2`；独立重复重放整目录
逐字节一致。该结果完成“人工证据闭环到安全节点”的工程步骤，但仍是单审 provisional
Gold-0，不能据此宣称已实现自动精确追踪或启动自训练。
