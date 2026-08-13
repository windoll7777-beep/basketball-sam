# 商用效果提升总路线（2026-08-13 固化版）

## 目的

将此前关于商用差距、拥挤检测、遮挡复位、身份连接和 court advisory 的多轮讨论收敛成
单一可执行路线。本文记录未来要尝试的方向、先后依赖和晋升门，不代表所有能力已经实现。
所有身份层默认 fail-closed：证据不足保持 `unknown/pending/uncertain/no_assignment`。

## 总体结构

```text
篮球检测/跟踪观测
  -> 拥挤错误分类（merged / NMS suppressed / contaminated dual box / fully hidden）
  -> 高分辨率局部 detector + multi-person pose
  -> SAM2 visible-instance masks + front/back/unknown occlusion graph
  -> clean memory freeze / dormant state / top-K reacquisition hypotheses
  -> SAM2 short-window forward-reverse consistency
  -> mask-guided visible-part ReID
  -> team / role / number / motion / overlap hard constraints
  -> deterministic one-to-one or min-cost-flow global solver
  -> anonymous continuous identity
  -> strong number + roster named identity
  -> advisory court coordinates and downstream tactics
```

## 路线与状态

| 层 | 要尝试/实现的技术 | 当前状态 | 晋升条件 |
|---|---|---|---|
| 1. Detection audit | raw pre/post-NMS audit；四类拥挤失败分层；crowded recall、merged-box、missed-person 指标 | 部分完成，已有26事件诊断和box-inflation新矿 | 独立CBA拥挤Gold，不能只看overall mAP |
| 2. Visible instances | 局部RF-DETR、multi-person pose、SAM2正负点逐人mask、role gate | advisory小样本可用：7 atoms/93 observations | game-disjoint逐实例visible mask/box Gold |
| 3. Occlusion graph | front/back/unknown图；完全遮挡轨保持dormant；遮挡期冻结memory | 局部图和冻结合同已实现/验证 | takeover=0且dirty memory update=0 |
| 4. Multi-hypothesis reacquisition | SAM2Long式top-K路径；LOMM式reappearance/new/non-player分流；永久保留no_assignment | test11已物化20节点/110边 | 独立视频wrong merge=0且覆盖高于all-pending |
| 5. SAM2 bidirectional | clean seed前向传播 + candidate反向闭环；传播不等于身份 | test11可用正节点5/5正确、none 0/5误接，label-seen | 冻结门在独立视频复验；缺失继续pending |
| 6. Mask-guided ReID | 只比较共同可见头肩/上衣/裤子/腿部；pose可见性；KPR/part embedding；background suppression | 未完成；目前只有mask HSV诊断 | 对bidir难例增加拒识/覆盖且wrong merge=0 |
| 7. Hard constraints | same-frame、role、可靠team/number、duplicate-track equivalence、component cannot-link；court缺失不判负 | 分散证据已存在，尚未统一进节点求解 | constraint closure零冲突、可回滚 |
| 8. Global solver | deterministic one-to-one/min-cost-flow；new anonymous、non-player、pending槽；后续证据重求解 | 未完成 | 全局collision=0、wrong merge=0、输出correction latency |
| 9. Anonymous -> Named | 强号码anchor、roster、team定向；未命名不等于未追踪 | t27自动A#22已验证，其余覆盖不足 | game-disjoint named Gold和拒识校准 |
| 10. Court | v46位置只作soft/advisory；bad H/outside/unknown不能hard reject | 已接入并证实边际有限 | 新标注/新检测器提高H后再重新评估 |
| 11. Detector training | 仅当审计证明上游recall/localization为主瓶颈；CBA touching-player visible bbox/mask/role/order hard examples | 数据种子存在，training关闭 | game-disjoint数据量、泄漏审计、用户批准 |

## 外部方案的工程映射

- **SAM2Long**：固定宽度多路径，不把单帧错误写成唯一历史；映射为 B/C/D + no_assignment。
- **Cutie/object memory**：只用subject-safe clean foreground更新memory；遮挡和污染帧冻结。
- **LOMM**：显式区分existing reappearance、new anonymous、non-player和pending。
- **Bayesian/RFS MOT**：birth/death/occlusion/reacquisition统一为可重算状态，不采用不可逆union。
- **Semantic SLAM loop closure**：视觉相似只提边，必须经语义、几何和全图cannot-link验证。
- **Occluded person ReID**：比较共同可见部位，缺失部位为unavailable，不补造整人外观。

## 固定评估口径

每层都必须同时报告：

- wrong merge / identity takeover；
- wrong split / successful reacquisition；
- automatic observation/node/identity coverage；
- pending/manual ratio；
- dirty memory update；
- same-frame collision；
- confirmation/correction latency；
- availability分层，而不是把缺失当负例；
- label-seen development、game-disjoint、unseen身份；
- checksum和`test10_opened=false`。

## 当前执行顺序

1. 在test11节点上加入pose single-person containment，拒绝一个mask罩多人；
2. 加入mask-guided visible-part ReID，与bidir-only、mask-color做同输入消融；
3. 把duplicate successor建为等价候选组，加入role/team/number/cannot-link；
4. 实现含no_assignment的deterministic one-to-one求解，只产advisory；
5. 冻结配置，在新的独立CBA视频首考；
6. 只有上游检测召回被Gold证明为主要瓶颈后，才申请CBA detector训练。
