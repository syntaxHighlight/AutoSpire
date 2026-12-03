---
id: bridge-010
title: 交付桥接修复的决策链与回归证据
status: done
category: enhancement
triage: ready-for-agent
depends_on: [bridge-001, bridge-002, bridge-003, bridge-004, bridge-005, bridge-006]
---

本文引用的旧 Node 源码和用例可按[历史提交与文件回查方法](../reports/rebuild-evidence.md#node-诊断与历史用例)查阅。

把前六票的桥接证据整理成 schema 实现者可使用的联调样本，用于定位接线差异和防止回归。桥接的覆盖范围来自原生规则。下游独立从 CLI 发布配置推导其接口范围。历史证据绑定原版本。优先复用修复后在同一发布配置上产生的样本，只有来源或关键分支缺失时才补跑。[总规格](../specs/sts2-cli-bridge-20261118.md) · [原生来源清单](schema-011.md) · [CLI 发布清单](schema-016.md)

- [x] 在同一修复版本上记录游戏 build、原始与补丁版 DLL 的哈希、fork 提交、运行时、发布模式、场景及复现入口。把普通出牌、出牌触发嵌套选择、含放弃权的非战斗奖励分别整理成“决策前公开事实与合法域 → 实际提交的一次完整选择 → 原生后继”。强制结算中公开的内容能关联到所属动作。另有确认终局、提交前拒绝、提交后无法确认和主动弃局的对照，以对应操作实际取得的证据为准。
- [x] 用此前的遮蔽血量或部分揭示格样本说明哪些数据在决策时可见、可免费查阅、隐藏或尚未读到。为样本中的观察、动作参数与回执逐项给出 CLI 来源、目标 schema 位置和验证依据。遇到表达缺口时，能指明是原生公开性未证、CLI 漏读、schema 缺字段还是仅缺采集接线。候选包括死态 Osty、附魔启用状态、A10 双 Boss 的逐节点身份。对队列可撤销输入及图鉴等其余覆盖项，保留来源与未验证范围。[覆盖核对表](../specs/scene-action-schema-20261117/coverage.md) · [类型声明](../specs/scene-action-schema-20261117/schema.d.ts)
- [x] 对照现行 CLI 与目标协议，注明 v4 revision 的实际用途、普通 `action` 接受的参数、如何从原生结果区分终局和中断。把 `before`、同局唯一的 `request_id`、重复请求不产生第二次副作用、异载荷冲突和 stale revision 等列入下游执行器待接线验证。v4 帧中的随机 revision 不能直接充作目标契约的连续 revision。源值和执行证据可追溯。[CLI 分派](../vendor/sts2-cli/src/Sts2Headless/Program.cs) · [执行契约](../specs/scene-action-schema-20261117/reference.md#7-动作合法性与执行)
- [x] 标出可用于 schema 联调的发布模式、已验证场景、仍须补查或中断采集的分支，以及 schema 需决定的字段。将这些案例及适用范围交给分层验收。原生规则推导、观察存取和动作编码设计可与本票并行。动作前缀探针检验已构造的编码样例，发布和执行保留各自的证据。[分层覆盖验收](schema-014.md) · 动作前缀探针（`tests/schema/action-prefix.mjs`）

### 单写会话接线

`createCliSession` 绑定当前发布帧、采集局 ID、发布和目录身份以及独占的 JSON 行命令通道。会话用连续的本地 revision 提交真实后继，在回执证据中保留原 CLI revision。它按本局 `request_id` 缓存首次请求和回执，等候同载荷重试，拒绝异载荷和过期决策。原生故障或响应丢失会结束会话。胜负需要受信生产者发布对应的 `outcome_source`。Trial 则需要同次确认所返回的原生弃局结果。生产入口（`src/schema/cli-session.mjs`）

会话内串行和去重只覆盖当前进程的单写通道。普通 v4 `action` 仍缺引擎侧请求 ID、revision 校验和进程级重试凭据。Hidden Gem 的已展示牌面可在所属回执读回，披露证据为 `partial`。缺少披露的回执与尚未提供的实例连续性分别记为 `not_provided`，进度为未知。[披露的真实回读](schema-013.md)

定向 Node 回归通过 17 项。真实 CLI 在默认与协商模式验到普通出牌、Discovery 子选择、放弃非战斗奖励、Trial 取消与确认弃局、原生败北及 Architect 胜利。一次结束回合的实际响应由测试通道丢弃，会话返回 `result_unconfirmed` 并拒绝再次写入。战斗与事件使用定点夹具，验收对应的提交和后继。会话回归（`tests/schema/cli-session.mjs`） · 真实协议回归（`tests/schema/cli-session-native.mjs`）

## 可重现的决策链

- 普通出牌和奖励。`ADVANCE-PROBE` 的地图发布 `select_map_node` 后进入战斗。按当步 `autospire.legal_actions[].command` 提交出牌，再读同一原生响应。领取金币、获得并丢弃药水、打开并领取卡奖后，原生空奖励表列出唯一 `leave_rewards`。两步 v2 回执各保存一个真实后继，以调用方持有的起点还原整条链。多项奖励存在时仍保留放弃权。采集工具（`tests/schema/tools/collect-bridge-evidence.mjs`） · [003](bridge-003.md)
- 原生嵌套。Silent 的 Survivor 在实战打出后出现待决弃牌；原生测试在选牌后注入异常、取消或永久等待，均不可作为已确认后继。Wood Carvings 实际先发 `card_select`，在选择期间 `advance` 返回零步 pending，提交卡牌后返回地图。[原生出牌续行](../vendor/sts2-cli/tests/Operations.Checks/NativeOperationChecks.cs) · [004](bridge-004.md)
- 公开与遮蔽。Byrdpip 的隐藏 HP、Waterfall Giant 的无穷血条、死态 Osty、A10 的两个 Boss、晶球部分外观各自有分支条件。对应当前 `pets`/`enemies`、地图节点、`crystal_context` 的映射与缺口在[原生规则](../specs/scene-action-schema-20261117/coverage.md)、[发布清单](../specs/scene-action-schema-20261117/cli-publication-v4.md)和[005](bridge-005.md)登记。
- 拒绝、终局及弃局。`advance` 的旧 revision 和无效预算均经实际拒绝，v2 请求附带旧 `version` 时仍走同一条新路径，`get_state` 回读原 revision。Trial 原生确认后单独 `abandon_result`，回合挂起、死亡回调待决或故障均缺少已确认终局。两种胜败信号与来源映射见[001](bridge-001.md)及[002](bridge-002.md)。

桥接联调以固定 build 上代表链和反例作交付。自然短局中 11 次实质提交均获得唯一可信后继。无法证明完整的中途披露和有序实例连续性在会话 evidence 中标作缺席。[自然短局与边界](schema-015.md)
