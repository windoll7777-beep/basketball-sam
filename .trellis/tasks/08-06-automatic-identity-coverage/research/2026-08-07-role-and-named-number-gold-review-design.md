# Role / Named-number Gold review package 设计（2026-08-07）

> 2026-08-07 追加：role review package dry-run 已实现并通过，见末尾"§7 实施结果"。

## 目的与边界

按 SESSION_HANDOFF.md 第 7、8、13 节，当前首要任务不是直接实现全局身份图，而是先补
**role Gold** 与 **named-number Gold** 这两块真实开发 Gold，让后续 team/number 阈值与 role
拒识能在 game-disjoint 上做零错校准。本笔记只做**数据盘点 + 设计**，不生成 review 产物、
不改 production 默认行为、不碰 test10。

固定旗标：`test10_opened=false`、`production_promotion_allowed=false`、
`training_allowed=false`、`unseen_claim=false`。

---

## 1. 现有 checksum-bound 输入盘点（实跑只读）

### 1.1 7 场开发 Gold component 行（`component_tracklets.jsonl`）

字段（test9 实测）：

```
atom_state, cls, court_x, court_y, frame_idx, identity_assignment_status,
identity_component_id, identity_eligible, obj_id, review_tier, score, shot_id,
source_leaf_track_atom_id, source_root_track_atom_id, source_tracklet_key,
team_id, track_atom_id, tracklet_id, tracklet_key, training_allowed,
x1, x2, y1, y2
```

关键事实（与 benchmark-schema-inventory 一致）：

- 每行带 `cls`（实测 test9 样例为 `player`），可直接做 role 抽样的 detector-class 维度。
- `court_x / court_y / team_id` 全为 `None`（court-space 与 team 证据缺失）。
- **没有 jersey_number、没有 player identity 字段**——这是 named-number Gold 必须新增的。
- `review_tier` 现为 `independent_dual_review`（双审 purity Gold），可作为 purity provenance。

### 1.2 team evidence（7 场全齐）

`outputs/feature-fit/temporal-pairs-v1/<game>/team/tracks_team.jsonl`，字段含
`team`（A/B）+ `frame_idx/tracklet_id/cls/score/bbox`。可作 team_if_visible 的输入证据，但
**A/B 语义本身未经真实 team Gold 校准**，只能排序/参考，不能回填 Gold 标签。

### 1.3 deterministic features（7 场全齐）

`det-feats-<game>-gold.jsonl`，含手工 Lab 特征（face/shoe/knee/upperarm/skin/headband）、
身体比例（arm/leg/shoulder/hip→torso）、`sample_id`、`frame_idx`。这些是已冻结的 LR 输入，
review 时只用于盲审排序，不参与标签。

### 1.4 jersey number votes — **覆盖缺口**

| game | jersey votes-flash | 说明 |
|---|---|---|
| test9 | present | `outputs/feature-fit/temporal-pairs-v1/test9/jersey-tracklet-v1/votes-digits-flash.jsonl` |
| test3–8 | **MISSING** | 6 场无现成 jersey votes |

含义：**首版 named-number review package 的号码 OCR 输入在 6/7 场上不可得**。两条出路：
1. 只在 test9（+test11 已知 smoke）做首版 named-number dry-run，明确标
   `named_number_input_coverage = 1/7 development games`，不假装覆盖全 7 场；
2. 若要扩到 7 场，需要先用 `number_anchor_pipeline.py` 在 7 场原视频上重新跑 subject-safe
   crop + OCR，**这属于新增物化，必须新建版本目录并逐帧 SHA256 绑定**，不在本批次 dry-run
   范围。本设计先采用路线 1，覆盖缺口写进 manifest。

### 1.5 test11 已审 review fixture（named-number 的现成结构参考）

`fixtures/test11-number-anchor-review-v1.json` 顶层字段：
`schema_version, game, review_tier=single_human_review, source, test10_opened,
unreviewed_policy=pending, tracklets{<id>:{action,role,purity,rejected_jersey_...}},
allow_overlap_merges[], invalid_legacy_groups[{identity_id,reason,tracklets}]`。

注意：test11 fixture 是**已知 smoke、不是开发 Gold**，其人工事实只用于评分，不能当 7 场
named-number Gold 的来源；只能借鉴其 schema 形态。

### 1.6 复用模式：cross-track review builder

`build_cross_track_identity_review.py` 已提供成熟模板：checksum-bound config → source
frame 物化 → 逐张 SHA256 校验 → 盲审 crop/HTML，公开页隐藏
game/raw/component/team/LR/frame/source path。role/named-number review 应**复用同一 IO 与
校验骨架**，只替换 evidence 维度（role 证据字段 / 号码 crop）。

---

## 2. Role Gold review package 设计

### 2.1 目标

让非球员（裁判/工作人员/场边）无法进入身份自动区。首版三态：
`player_candidate / non_player_candidate / unknown`。不自动给具体职业（不写"黑衣=裁判"）。

### 2.2 review item schema（盲审页隐藏 game/raw/component/team/模型分/number）

```jsonc
{
  "item_id": "role-<hash>",
  "evidence_crops": [
    {"frame_idx": 120, "bbox": [x1,y1,x2,y2], "crop_sha256": "...",
     "source_frame_sha256": "...", "source_frame_path_hidden": true}
  ],
  "blinded_context": {
    "detector_class_hidden": true,
    "team_hidden": true,
    "lr_score_hidden": true,
    "number_hidden": true
  }
}
```

owner 打标签字段（owner 看不到模型预测）：

```jsonc
{
  "role": "player_candidate | non_player_candidate | unknown",
  "role_subtype_if_confident": "referee | staff | bench | spectator | null",
  "reason_code": "jersey_match | off_court | body_size | orientation | overlap | uncertain",
  "uncertain": false
}
```

### 2.3 每条 evidence 应附带的证据维度（来自现有输入，缺失显式标 missing）

- detector `cls` 与 `score`（来自 tracklets/team evidence）；
- bbox 高度 / 宽高比 / 是否触边界 / 截断；
- pose 是否存在、肩/胯关键点质量（来自 multicue pose bindings，覆盖 96/137 component 之外标 missing）；
- fixed torso 与 pose-guided torso/shorts 颜色（team evidence 的 Lab / HSV，缺失标 missing）；
- GMM log-likelihood / outlier 状态（test11 team posterior 模式可复用，7 场需新建特征，标 missing）；
- number full/partial/unreadable + roster conflict（test9 有 votes，其余 6 场 missing）；
- team posterior/stability/transition（team evidence 有 A/B，但语义未校准，仅参考）；
- 同帧球员数量、同时出现约束（可由 Gold 同帧行派生）。

### 2.4 抽样 strata（必须分层覆盖，不能只抽干净样本）

- 7 个开发游戏 × accepted/outlier/transition/number-conflict；
- 大框 / 小框；背面 / 正面；遮挡；场边；
- 已知裁判/工作人员/球员三类（用 `cls` + GMM outlier 做候选池，但**不用模型分做硬过滤**）。

### 2.5 禁止规则

- 不写"黑衣 = 裁判"；outlier 只作拒绝证据，不单独当 role label；
- 不因 OCR 不在 roster 断言裁判；
- review tier 固定 `owner_single_review`（用户已批准单审作开发 Gold，但不得伪称 dual）。

### 2.6 晋升门（game-disjoint）

- non-player 被晋升为 player/named = 0；
- uncertain/missing 一律 abstain；
- 报告每角色、每游戏 coverage，不只报总准确率。

---

## 3. Named-number Gold review package 设计

### 3.1 目标

给号码识别阈值一个 game-disjoint、subject-safe、盲审的校准 Gold。明确首版**只在 test9
（+test11 smoke）做 dry-run**，因 6 场缺 jersey votes。

### 3.2 review item = 一个明确 subject 的时间片 / track atom

owner 标签字段：

```jsonc
{
  "same_subject": true | false | uncertain,
  "role": "player_candidate | non_player_candidate | unknown",
  "team_if_visible": "A | B | unknown",
  "full_number": "22" | null,
  "partial_digits": {"tens": null, "ones": "2"} | null,
  "unreadable": false,
  "contaminated_by_other_person": false,
  "uncertain": false
}
```

防泄漏：原图、bbox、时间戳、裁剪来源全 checksum 绑定；**Gold 不从 OCR 读数或 roster 自动
回填**；roster 只在推理时做合法性约束。

### 3.3 聚合规则（与 SESSION_HANDOFF 第 7 节 A2 一致）

1. 先做 subject safety；不安全 crop 不投票；
2. 再做质量门（低框高 / 背部质量差 / 严重截断 → 只保留诊断，不投 full vote）；
3. 同 burst 不能靠近重复帧淹没其他时间；按固定 temporal bucket 计独立支持；
4. 任意第二个质量合格完整号码 → 默认 `pending`，不得多数票硬压；
5. 错人 crop 恰好同号 → 号码通道自身无法发现，必须靠 purity/team/role/同时出现阻断；
6. 单个完整读号不能自动锁；partial 只作软支持；
7. roster 缺失 → `roster_unavailable`，不自动命名。

### 3.4 LOO 指标（必须分开报）

full-number precision、named identity precision、tracklet coverage、observation coverage、
conflict abstention、roster-unavailable coverage。

---

## 4. 防泄漏与 checksum 纪律

- split 按 game，不按 frame/crop 随机拆；
- 同 identity / 同 raw track / 近邻帧不跨 train/test；
- owner review fixture 在推理完成后才读；
- 不从文件名 / track ID 推断标签；
- 同一 Gold 上搜出的候选必须标 `post_gold_development=true`；
- 所有正式产物新建 `vN+1` 目录，绑定输入/代码/配置/权重/输出 SHA256；
- manifest 写 `test10_opened=false`。

---

## 5. 首批 dry-run（下一批次，本笔记不含）

只在 test9（named-number）+ 7 场 role 抽样（小规模）生成**格式核验**级 dry-run review package：

- 目的：验证 schema、checksum 绑定、防泄漏隐藏、subject-safety 拒绝、第二完整号码→pending 的
  代码路径，不批量标注；
- 不改 production 默认行为；
- 报告每场实际覆盖、缺什么、是否泄漏；
- 缺证据一律停在 pending，不降门槛猜测。

---

## 6. 本批次（盘点 + 设计）的诚实覆盖声明

- role review 输入：7 场 team evidence + det feats + Gold cls 齐全；pose bindings 仅 96/137
  component 有；GMM outlier 仅 test11 有（7 场需新建）。
- named-number review 输入：**jersey votes 仅 test9 存在**，test3–8 缺失，首版 named-number
  dry-run 只能覆盖 1/7 开发场，不可外推。
- 上述覆盖缺口**不是 production 阻塞**（production 默认本就是 fail-closed / all-pending），
  但意味着 role/named-number Gold 的**完整 7 场校准**需要后续补 jersey OCR 物化与 7 场 GMM
  特征，本设计明确不假装已覆盖。
- 全程未读取 test10。

---

## 7. 实施结果（2026-08-07 role dry-run，已实现并验证）

### 7.1 新增代码（纯函数 + builder + validator，含单元测试）

- `role_evidence.py`：纯函数证据层，每 observation 一个 frozen `RoleEvidence`；missing 显式
  标 `missing`，detector class/team 是 advisory 非标签；`build_role_evidence` 拒绝 test10。
- `build_role_review_package.py`：checksum-bound builder，分层抽样，盲审 HTML + private manifest
  + manifest；固定 `advisory_only=true` / `gold_eligible=false` /
  `production_promotion_allowed=false` / `production_change_allowed=false` /
  `training_allowed=false` / `competition=CBA` / `review_tier=owner_single_review` /
  `independent_dual_review=false` / `test10_opened=false`。
- `validate_role_review_submission.py`：校验 binding/全集/合法标签/checksum；unanswered 保留
  `unknown`，非法标签失败关闭；提交 byte-for-byte 归档。
- `role_review_config.json`：绑定 7 场 Gold manifest + team evidence + det feats SHA +
  role template SHA。
- `role_review_template.html`：一题一页三态选择，隐藏 game/raw/component/team/LR/number/path。
- `test_role_evidence.py`（10 用例）+ `test_role_review_package.py`（9 用例）。

### 7.2 dry-run 正式产物

`outputs/role-review-dryrun-v1/`：

- `manifest.json` SHA256=`3bed15aaba9aa549b09cbdcb8ace59e607667d9128680732d2a00f8684ea41d6`
- `review_items.json` / `private_manifest.jsonl` / `index.html`
- review_cases=26（test3/5/6/7/8/9 各 4 = small_box×2 + standard×2；test4 team_missing×2）
- coverage：test4 的 1057 obs 全 team_missing；其余 6 场 team 全 observed。
- evidence_gaps 字段如实记录 4 项缺口（见 §7.4）。

### 7.3 验证证据

- 单元测试：`test_role_evidence.py` + `test_role_review_package.py` 共 **19 passed**。
- 全量 `pytest -q courtstate`：**516 passed / 9 warnings**（497 基线 + 19 新增，0 回归）。
- byte-for-byte：`replay-a` 与 `replay-b` 逐字节一致；binding/outputs SHA 与 dryrun-v1 全等。
- 防泄漏：`review_items.json` 对 game/raw/component/team值/frame/path/number 扫描 = 无泄漏。
- `git diff --check` 干净。

### 7.4 dry-run 暴露的真实覆盖缺口（不掩盖）

1. **deterministic features 无法逐 observation join**：det feature 是 component-sample 粒度
   （`cba-<game>::component-sample-<hash>`），Gold row 无 sample_id，无直接 join 键。首版
   public_evidence 不显示 feature availability 以免误导；component 级聚合需后续绑定
   simultaneous-manifest sample map。
2. **GMM outlier 仅 test11 有**：7 场无 colour-model outlier 特征，role reject 该路证据缺失。
3. **首版 stratum 粗**：只有 small_box / standard / team_missing，未隔离 accepted/outlier/
   transition/number-conflict（这些更细 strata 需 GMM/number 证据，尚未全 7 场物化）。
4. **大框未被抽样命中**：当前 7 场 dry-run 无 large_box stratum 触发，说明分层阈值或样本数
   需在批次2调整，或大框球员在 Gold assigned obs 中本就稀少。

### 7.5 尚未完成（下一批次）

- named-number review package（受 6/7 场 jersey votes 缺失硬约束，需先决策是否补 OCR 物化）。
- role review 的 component 级 feature 聚合（需 simultaneous manifest 绑定）。
- role review 的 video crop 物化（首版只核格式，未抽帧图；批次2再决定 cv2 路径）。
- 真正 owner 标注大批量：本 dry-run 只核格式，**未让用户标任何题**。

### 7.6 安全声明

- `test10_opened=false`，全程未读 test10。
- 不改 production 默认行为（新建文件，无既有文件被改）。
- 未 commit（按指令待用户批准）。

---

## 8. crop 物化（2026-08-07，让包可标注）

§7 的首版 dry-run 只核格式无视觉素材，owner 无法标注。本节加 crop 物化。

### 8.1 复用 simultaneous 物化帧（路 A，不重新解码视频）

role review 不重新解码视频，而是复用每场已冻结的
`simultaneous-component-benchmark-gold-v1/samples.jsonl`：其 `bbox` 取自 Gold 观察原值，
`(frame_idx, bbox)` 可靠地把 Gold 观察关联到物化源帧 `frame_path` + `frame_sha256`。
只有物化帧上的观察能成为可标注 review item；未物化的观察如实记入 coverage 缺口，
不猜测、不静默丢弃。源帧 SHA 篡改时 builder fail-closed。

### 8.2 结果（`outputs/role-review-dryrun-v1/`，per_stratum=3）

- review_cases=39，**39/39 题含 crop_path**，每题一个绿框 + S1 标记 crop（360px 高）。
- manifest SHA256=`7ea5bf8e40edf700c5431d8098c7f8e03a83bb90cba369133011f4e6f4336adf`
- crop 物化覆盖（obs 中有物化帧的比例）：test3=612/1083、test4=614/1057、
  test5=640/1063、test6=491/1017、test7=439/1132、test8=368/1313、test9=456/1231。
- private manifest 每行绑 `crop_sha256` + `source_frame_sha256` + `bbox`。
- byte-for-byte 复现一致；全量 `pytest -q courtstate` **518 passed /9 warnings**（含
  `test_build_materializes_crops_with_checksum_bound_frames` 与
  `test_build_rejects_tampered_source_frame`）；防泄漏扫描 review_items.json 无泄漏。

### 8.3 仍存在的真实局限（不掩盖）

1. **分层同质未解决**：39 题仍是 small_box / standard，没抽到裁判/场边/孤立场边等
   role 难点。根因是 simultaneous 物化帧本就是 component 抽样的场上球员密集帧，
   role 难点样本不在其中。要覆盖 role 难点需走路 B（重新解码含场边的视频段做
   materialization），是单独大批量任务，本批次不做。
2. **逐 observation feature 仍 missing**：det feature component-sample 粒度，无逐观察
   join 键；component 级聚合仍待绑 simultaneous sample map（与 §7.4 同）。
3. **owner 尚未实际标注**：本包已可标注（有 crop、有 HTML、有三态选择、有导出），
   但按 SESSION_HANDOFF §13 纪律，dry-run 阶段不批量标注。

### 8.4 下一步分支（待用户决策）

- 路线 A+：在现有 simultaneous 覆盖内，先让 owner 试标这 39 题验证 schema/交互，
  再决定是否扩。
- 路线 B：新建视频解码 materialization，把 role 难点帧（场边/裁判）物化进 role 包。
- 转 named-number：受 6/7 场 jersey votes 缺失约束，先 test9。

---

## 9. 标注前自检（2026-08-07，annotation gate）

### 9.1 自检器 `verify_role_review_package.py`

标注前不依赖任何人工答案，自动核对 builder 自身产物：

- 声明的 output checksum 全部匹配；
- public review_items 与 private manifest 按 review_id 1:1；
- 每个 crop 可解码、高度=360、`crop_sha256` 匹配；
- 源帧存在、可解码、`source_frame_sha256` 匹配、bbox 在帧内；
- crop 宽度与 `write_evidence_crop` 的 pad+resize 几何一致（±1px 容差）；
- public 页对 game/raw/component/team值/frame/path/number 的泄漏扫描为空。

### 9.2 dryrun-v1 准出证

`outputs/role-review-dryrun-v1-verification/verification.json`
SHA256=`07f717bdf2c39f6703d5a841490d15f5f2dafb061f5088b601f0211b13b7d69e`

- `annotation_ready=true`、`crops_verified=39`、`review_cases=39`、`test10_opened=false`。
- 自检器单元测试 `test_verify_role_review_package.py`（6 用例）：通过路径 + crop篡改、
  源帧 SHA 漂移、非 1:1、泄漏、几何一致性 5 类 fail-closed。
- 全量 `pytest -q courtstate` **524 passed /9 warnings**（518+6），0 回归。

### 9.3 几何正确 ≠ 语义正确（重要边界）

自检器只能证明"绿框框住了 Gold 记录的 bbox 坐标 + crop 可看"，**不能证明 bbox 里的人
清晰可辨、是否真的是球员/裁判**——后者只有 owner 目检能判。已挑 3 题代表性 crop
（test3 小框 h=148、test3 标准 h=181、test9 小框 h=120）请 owner 做最小视觉确认：
绿框位置对不对、crop 清不够清晰、能否据此刻意区分 role。owner 视觉 OK 后再扩到全量。

### 9.4 仍待 owner 决策

- owner 视觉确认这 3 题（或要求换抽样/调 padding/补场边帧）。
- 视觉 OK 后：是否进入全量 39 题试标（路 A+），还是先走路 B 补 role 难点帧。
- named-number 仍待 6/7 场 jersey votes 缺失的补 OCR 决策。

---

## 10. owner 试标结果（2026-08-07，39 题全量 dry-run）

owner 已打开标注页、标注全部 39 题、导出答案。validator 校验导入：

- `outputs/role-review-dryrun-v1-validation/role_review_validation.json` + `submitted_decisions.json`
- review_cases=39、answered=39、unanswered=0、binding/checksum 全匹配、提交 byte-for-byte 归档。
- `test10_opened=false`、`gold_eligible=false`、`review_tier=owner_single_review`。

### 10.1 标注分布

- **全部 39 题 = `player_candidate`，0 非球员、0 unknown。**
- 每场均为 player：test3/5/6/7/8/9 各 6、test4 3（team_missing stratum）。
- stratum：small_box=18、standard=18、team_missing=3，全 player。

### 10.2 两条结论

1. **流程链路验证通过**：schema / crop 渲染（修复 `<img>` bug 后）/ 三态交互 / 导出 /
   validator 导入 / checksum 绑定 / byte-for-byte 归档全部跑通，owner 能据 crop 产出可机读
   role Gold 格式。这条链路可用。
2. **覆盖缺口坐实**：simultaneous 物化帧是场上球员密集帧，**无法产生非球员样本**。
   owner 明确反馈"全部都是球员，没有裁判"。要标裁判/场边/工作人员必须走路 B（重新解码
   含场边帧的视频段做 materialization），路 A（复用 simultaneous frames）走不通。

### 10.3 该 dry-run Gold 的可用性边界

- 这 39 条 owner-single-review 记录可作为"场上球员 role = player_candidate"的正样本 Gold，
  但**不能作为 role 拒识门的有效评估**——因为没有负样本（非球员），non-player promotion=0
  这类门无法验证。
- 要建成真正可校准 role 拒识的 Gold，必须有非球员样本，因此路 B 是 role 模块的硬依赖。
- 未改变 production 默认行为；未读 test10；未 commit。
