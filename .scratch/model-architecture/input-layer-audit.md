# 输入层协议与反编译审计

2026-10-17。只读调查；没有修改 game、vendor、replay 或模型实现。先读取 domain、CONTEXT、ADR 0001–0003 及对象/区块调查。旧 ADR 的 EMA/固定摘要属于正在重开的设计，不应据此强制新输入契约。

## 版本与可用证据

当前 ObservationAdapter 明确锁定 game build `24724944`（`src/autospire/game/observation.py:69`），接受 observation-v1/v2。v2 权威状态来自 autospire.state，不能把顶层 CLI 展示或 replay evidence 整包作为输入。当前 `vendor/sts2-cli/lib/sts2.dll` 实测 SHA256 为 `6e142d54e4abc39298b7f5df292905c4ef4c261d6b51afbde90e61f447c05711`，与既有反编译审计记录一致。

**已找到真实反编译源码，因此先前“未找到反编译源码”需要更正。** 本轮实际读取 `.local/diagnostics/effective-ir-2026-10-17/Player.cs` 和 `.local/diagnostics/crystal-source-2026-10-16/CrystalSphereMinigame.cs`。还有 unlock-impact/unlock-dag 等定向反编译目录；未发现/未声称完整游戏源码树。既有 ilspy 工具在 `.local/diagnostics/equal-upfront/decompiler/`。没有重新执行反编译或原生游戏。

## 新发现：药水位置不能称物理槽位

Player 反编译定义：`PotionSlots` 是可含空值的实际槽列表，`Potions` 是过滤空值后的实例枚举（Player.cs:241–245）；`MaxPotionCount` 取列表长度。原生观察却使用 `player.Potions.Select((p,i)...)`（AutoSpireObservation.cs:158），动作同样使用压紧后的序号。Python 将 index 编码为 position。因此目前 potion.position 是当前命令枚举索引，**不是物理槽号**；不能用它推理空槽位置。上轮报告称“保留槽位信息”过强。

反编译初始槽数为 3，但 AddToMaxPotionCount/SetMaxPotionCountInternal（Player.cs:974–1016）动态增加列表；这段代码没有通用最大值检查。该事实不证明游戏无上限，但足以拒绝把 3 写死。当前观察未提供最大药水容量，不能根据非空数量补造容量；若需要完整可见容量，应另列原生协议缺口。

## 确定性结构层必须保留的语义

- 归属递归：attribute -> power -> player/enemy/pet，而不是只有 attribute -> 根对象。折叠时保留子对象类型、字段及父子结构；拒绝多父/环/悬空引用，避免悄悄丢失。
- 源域：instance/preview/visible/keyword 是不同来源，同名 damage 不可合并。
- Decimal：属性接受精确十进制字符串或整数，拒绝 float/nonfinite；结构缓存应保持精度，之后张量化再显式转换。
- 身份：GUID 仅用于当前寻址；排序仅规范序列化，不能变成持久对象位置。抽牌堆在 native 导出前按不透明 ref 排序，不可重建引擎顺序。
- 关系：旧 adapter 将 offer card 也连接 owned_by player，不能把该关系解读成实际拥有。安全适配可以忠实保留并说明语义，不应在未经决策时改上游。
- 固定字段：optional_integer 缺键=UNKNOWN，显式 null=NOT_APPLICABLE，0 为 KNOWN。某些列表已被旧 adapter 默认成 []，只从 Observation 构建无法恢复“缺失/空”的差别；新层不能伪称已经具备所有区块的四态证据。
- 字段缺口：enemy.slot、card.can_play 原生导出但当前记录未编码；后者可由合法动作约束使用。选择是否加入是显式 schema 演进，不在纯重组层凭空补造。

## Catalog 能保证什么

`AutoSpireCatalog.cs` 使用注册 ModelDb 与本地化声明枚举类别；`data/catalog-24724944.json` 是版本化类别词表，不是完整的对象机制描述库。它枚举 card/relic/potion/power 的 DynamicVars 名称、类型 ID、事件选项来源等，但不提供每张牌完整行为、规则文本或所有动态实例属性值。不能把 catalog 中存在 ID 等同于已完整覆盖机制。

首版结构层应保留未识别的类别字符串并在数值化时明确词表策略，不可通过丢弃字段获得“兼容”。模型张量层应固定已保存词表/版本，不能每个 batch 动态改编号。现有测试中的原生 catalog 重复性检查需要引擎环境，本轮未执行，不能宣称完整 catalog 更新已验证。

## 水晶球边界与未来接口

反编译 CrystalSphereMinigame 构造函数直接建立 11×11 cells（:624），工具枚举为 None/Small/Big，实际操作 Small/Big 两种。Big 通过邻域操作，不能认为与 Small 的转移相同。该 build 可证明 121 格，但输入协议仍应提供 width/height 并验证记录坐标，不让模板常量假装通用机制。

当前原生仍然为每格构造两条工具选项，固定 Choices[242]；本轮没有改协议。所有格子可作为未来独立格子记录，工具单独记录，但当前模型层不能声称新协议已落地。原生只在 !cell.IsHidden 后读取 Item，未揭格不得因反编译可读 Item 而补全。当前可见 stats 还区分奖励类别、大金币、稀有度；未来协议不可只保留 hidden 这一位。

## 首版验收建议

1. 所有 10 类交互模式均能构造场景模板；嵌套 card_select 仍保留战斗对象。
2. 折叠后可解释每个原实体去向，每条原关系要么内部归属、要么显式关系，不静默丢弃。
3. 修改顶层展示/诊断 evidence 不影响模型输入；修改实际权威字段影响对应记录。
4. 重排无序集合不改变字段意义；ref 与动作可寻址目标完整对应。
5. 超过建议桶容量不截断，列表缺失语义不凭空升级。
6. 地图保留独立快照，按 Act/拓扑变化只发一次属于轨迹装配职责；首版单场景转换不能宣称已经完成历史去重。

不需要在线 Wiki 才能完成上述结构层。Wiki 可补查特殊机制和名称，但容量、槽位与隐藏边界应优先使用当前 DLL/实际导出证据。
