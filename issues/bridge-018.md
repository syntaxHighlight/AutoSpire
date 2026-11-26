---
id: bridge-018
title: 由 C# 直接发布可组批的公开场景列
status: done
category: enhancement
triage: ready-for-agent
depends_on: []
parent: perf-006
---

已发布 · 2026-11-24

**直接实施。** 以一次稳定原生读数发布领域列和合法动作 IR。先接普通战斗及战斗内选择跑通 C#、Python 和冻结策略，然后补齐其他上线场景。定义和静态地图按身份复用。人读展示按需使用相同事实。 [规格 B2、A2](../specs/engine-model-throughput-20261124.md#b2-c-直接发布公开场景列) · [领域消息草案](../specs/scene-action-schema-20261117/protobuf.md)

- [x] 切片可由 Python 通过正常引擎会话消费，针对固定战斗、空提交、取消、有序和无序多选对照公开场景、动作路由、原生回执与 logP。检查未知值、非法引用、隐藏事实和不支持的场景。
- [x] 补齐现行训练所需场景，验证地图更新、终局、进度、特殊事件披露和诊断归档。人读及迁移对照使用同一语义。采集路径能直接组批，省去完整展示和通用树构造。
- [x] 留存同输入的 C# 分配、场景字节数、IPC、Python 输入就绪及小组采集数据。说明迁移期间和正式接替的入口。下游续行复用本票定出的场景与回执契约。

已接入原生牌面参数列。诊断入口为 `autospire collect … --card-parameter-columns`，在线训练配置为 `cardParameterColumns: true`，冷暖启动均校验格式。固定战斗、Purity 选择及空提交后的后继观察、动作路由和冻结权重 logP 对照一致。三处线帧减少 27–28%，原生观察线程分配减少 12–23%，Python 组装时间有升有降。两局均到可信终局，113 个可信后继中包含 5 个原生自动步，暖局归档冷读通过。 [原生与模型回归](../tests/autospire/test_card_parameters_native.py) · [两局摘要](/private/tmp/autospire-card-columns-01/sample-checkout/terminal-samples/summary.json)

普通战斗和已知 hand/grid、顺序语义明确的战斗选牌已接入 Protobuf 动作 IR。Python 直接绑定动作与路线，复用现有的修订、实体和后继验证。用 `combatActionIr: true` 或 `--combat-action-ir` 开启。三处固定回复在牌面列基础上继续减少 1,515、494、1,338 B。原生观察线程分配依次为 91,056→115,320、217,152→233,904、88,536→81,248 B。双选项的正常采集达到可信终局，54 个可信后继、2 个自动步，冷读归档成功。 [领域消息](../vendor/sts2-cli/src/Sts2Headless/Protocol/combat_action.proto) · [动作 IR 回归](../tests/autospire/test_combat_action_ir.py) · [采集摘要](/private/tmp/autospire-card-columns-01/sample-checkout/action-ir-terminal/summary.json)

上述两段记录本轮前的切片入口。当前 Python 正常会话总是使用 `--protobuf --public-decisions`，牌面列和战斗 IR 随该契约发布，不再提供两个独立产品开关；裸 `--protobuf` 仍服务当前 Swift 和显式诊断对照调用者，不为 Python 做旧格式探测或降级。

本轮已实现完整修订的命名领域消息、非战斗合法动作、有序回执和静态地图内容身份。普通战斗与 hand/grid 共用稳定原生投影读取，选择器不再先构造整套战斗展示再取部分键。卡牌参数、敌人、Power、pet/orb、地图、商店/休息/事件选择、奖励/宝箱及水晶球格子直接写入类型化读出；少数特殊披露使用共享的窄 helper，同一公开事实不额外重跑原生规则。typed 续行持有脱离游戏对象的决策消息，替代 JSON 深快照。

Python 校验 typed section/row 后在同一投影 visitor 发出 `SceneRecords`，将只读 sidecar 交给策略、历史及局后准备；必要的规范模型事实只为证据保留，完整原生展示不进入模型准备。牌面参数直接读取原始 bytes、CombatActionIr 直接读生成消息，不经过嵌套 base64。静态地图验证身份后复用，动态访问状态另行持有。

定向证据包括：固定战斗、Purity 空提交、暖启动与冻结策略路由/logP 对照；商店→地图、休息→升级选择、木雕事件→嵌套选择、宝箱、水晶球 121 格、1HP 原生死亡终局和进度的双通道公开场景对照。Python CPU/原生小范围 100 项通过，原生模型对照另通过；`Observation.Checks public` 复验公开变量、两次投影、live preview/RNG/HP/能量未变。字段未知状态、精确值、非法引用和四组选择顺序/空提交/取消边界由 typed 单测覆盖。诊断采集的暖局复用与冷读已通过。

同输入 A/B/B/A 的命令/序列化/IPC/解码原始测量保存在 `.local/model-input-pipeline-20261124/fixed-wire.json`：固定战斗 38,985→9,642 B，商店 52,708→17,366 B，休息 30,854→7,373 B，宝箱 29,061→6,518 B。命令线程分配在这些样本下降；首次事件包含生成描述符和启动成本，分配反而增加，不能由局部字节数外推整体训练加速。Python 输入就绪与本轮正常 48 局由上层统一记录。

独立审阅发现的完整回执 commit、空地图和单卡附魔边界已修复：每步完整 typed `DecisionStep` 在 commit 前校验；第二个真实地图动作执行后故意注入无法解释的披露，仍保留第一步可信回执并中断，且禁止故障进程查询/重放/暖开复用。合法空地图按身份缓存并投影为 `not_provided`，动态索引仍严格校验、地图选择仍要求有效地图。单卡附魔使用专门原始牌面消息，原生 Slither/Clone 双通道对照通过。Python 最新协议与观察回归 22 项、原生与协议联合回归 20 项通过。

同修订升级预览以 `CardModel` 身份和预览参数复用，并仅在权威卡牌表发送一次：PAEL'S GROWTH 的 8 个展示面对应 4 张真实牌，`GetUpgradedInfo` 调用 4 次、只发送 4 份预览，8 个展示面都仅引用权威卡牌行。Python 严格核对 deck/picker 中的实例位置和定义，冷诊断按引用恢复旧展示形状。商店保持先升级预览再价格/库存的原读序，Defect overlay 恢复在 Osty 之前读取 Orb；定向检查确认 passive/evoke 各 1 次、窗口外 0 次。

去重后的最终 A/B/B/A 原始证据在 `.local/model-input-pipeline-20261124/fixed-wire-final.json`，保留早期测量作为阶段记录。最终固定帧为事件 32,189→9,274 B、战斗 38,985→8,372 B、休息 30,854→6,103 B、商店 52,708→16,095 B、宝箱 29,061→5,248 B。所有引擎修改和测量进程已冻结/退出，正常 48 局更新与恢复由上层统一验收后勾选整体条件。

集成验收完成：正常48槽合格组、2796决策，最大行为误差0.002266，已提交并恢复round-1；随后两轮各48的冷暖组均提交并恢复round-2。协议本票已完成。宿主预算预扫的重复列构造与整轮性能回退由pymlx-014–016/perf-011继续收尾，不把帧字节减少等同于整轮加速。[集成报告](../reports/model-input-pipeline-20261124.md)
