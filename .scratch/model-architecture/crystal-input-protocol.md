# 水晶球输入与动作协议迁移草案

日期：2026-10-17。仅规格，不修改 vendor、游戏执行器、IR 或现有缓存。当前仍是每格两条 choose_option；不得宣称下述新协议已接入。

## 2026-10-23：本轮模型 token 输入设计（未实现）

用户已确认轻量专用分支：接受水晶球策略能力下降，以单个压缩 Scene 向量和工具／坐标输出替代逐格交互 token。下文原有 v3 wire／`crystal_use` 是历史协议草案，不是本轮方案的前置条件。本轮沿用原观察及缓存，并把内部动作映射回原 `choose_option(old_ref)`；不修改 vendor、执行器或 replay IR。这里只更新设计，尚未实施。

本轮已发布的统一实施规格和任务见[模型输入与计算路径改造](../model-input-compute/spec.md)。参数在实现后由用户调整；本稿保留协议调查背景，不作为要求升级wire或恢复121格全局token方案的依据。

### 布局

- 输入为 width×height 的二维公开状态数组，加 width、height、divinations_remaining 等公共字段。包含所有已揭格；隐藏未知、揭开为空、揭开有内容保持区别，禁止补造隐藏布局或奖励范围。
- 使用轻量编码器压成一个 Trace 维度的 Scene 向量，不生成121个全局格子 token，也不调用普通 Scene 的全实体 Transformer。应保留坐标排列信息；若使用全局池化，应明确其空间信息损失。
- 小游戏每步不重新编码整副牌、遗物与地图。仍可能成为合法动作目标的非棋盘对象（当前样本为药水）保留轻量公开字段/候选表示，并把必要状态提供给专用编码器；不能因专用分支删掉其它合法操作。
- 网格数组按实际 width/height 组织并做容量分桶，不把11写成容量上限。Small／Big、已选x/y具有各自嵌入；数字嵌入用来编码坐标候选与历史，坐标输出为合法整数分类而不是浮点回归取整。

确定性输入模块从旧观察或旧缓存中提取棋盘、按坐标合并 Small/Big 记录，校验尺寸、remaining、所有公开字段（包含字段集合、值、来源、availability）一致，每格工具配对与坐标完整；不一致在输入处报错，不择一覆盖。保留 `old_ref ↔ (tool,x,y)` 及原始合法集合；不只凭 hidden 重建合法性。折叠的 stats 是字段，不再独立充当场景对象；必须验证合法动作和示范动作没有引用被折叠属性。只有上下文精确匹配 `EVENT.CRYSTAL_SPHERE:minigame` 且场景结构满足约定时启用分支，普通事件与后续奖励/选牌继续使用普通Scene。

### 读取与动作

先根据原始合法操作选operation：点击时输出tool→x→y；其它合法操作保留相应目标分支。已核实最大样本operation集合为 `('choose_option','discard_potion')`，故不能将整个水晶球场景写死为点击。工具mask要求至少一个合法格子，x mask要求该工具在该列至少一个合法y，y mask使用给定工具和x后的真实合法格子；坐标分类以实际尺寸限制。完成后由观察内映射还原旧option ref，一次提交，内部选择之间不产生环境新观察。

点击联合log-prob为operation、tool、x|tool、y|tool,x四项之和；强制阶段贡献零。监督、采样、`score`、`log_prob` 与完整动作准确率使用同一条件分解与旧引用映射，不能继续拿单次242候选softmax当作新模型的概率。完整动作历史由operation/tool/x/y及角色嵌入组合成一个Action向量，不把三个内部选择变成三个Trace位置；构造不能依赖当前待预测Trace输出。其它操作的动作历史保留其实际参数。动作损失仍按含实际选择的完整动作计一次，避免因内部拆分改变分母；当前示范标签和未来状态不能进入预测它的Scene表示。

### 容量证据与实施影响

同一最大样本 `bef25c255a63112c` 零基step529：242个choice附带1528个直接属性；旧普通Scene实际为1919位置。曾评估“121格token＋公共状态”的中间方案，约288位置，其预算留在[字段证据](../scene-graph-attention/crystal-token-budget.json)，**该方案已被用户否决，不能当成本轮目标**。当前专用分支直接绕过这块Scene全实体attention，内部二维编码器、其它合法目标与前后向成本仍需实施后测量，不能把输入压成一个向量理解为零计算成本。

专用分支不再按原1950观察记录进入普通Scene分桶/attention预算，单独记录网格编码与目标候选预算；每个真实决策仍产生一个Scene和一个完整Action历史位置，cu_seqlens及因果顺序保持一致。旧缓存读取后在确定性准备阶段生成布局，避免每层处理Python对象。编码器、条件坐标头及动作历史表示改变，需要模型输入/权重版本更新，不能承诺旧checkpoint数值兼容。该设计改变ADR0006中水晶球附件进入统一Scene的选择，实现时应更新该ADR；外部观察schema不因内部布局改变而自动升级。

验收包含：公开输入字段与完整合法动作集合守恒；隐藏物品/evidence扰动不影响输入；重排原始记录/替换不透明引用后仍正确映射坐标；强制阶段、网格边缘及全部masked分支正确；丢弃药水等非点击操作仍可选择；监督/采样/概率重算/动作历史映射一致且梯度贯通；混合场景路由与普通奖励/选牌恢复；旧真实观察下两种工具点击及后续奖励流的执行验证。无需与旧架构logits数值等价；接受该事件策略质量折衷，仍应报告执行合法性、成本及实际收益。

## 目标与证据

同一格的公开信息保存一次，工具与格子分别寻址；一次完整游戏动作仍原子地选择工具并点击格子。不要新增“只换工具”的模型决策，否则会形成空操作循环。

当前 `AutoSpireCrystalSphere.cs` 遍历格子后再遍历 Small/Big，`index=2*(y*width+x)+tool`；执行端却写死 `/11` 和 `%11`。迁移应使用运行时 width，不能继续传播硬编码。当前 build 的真实反编译构造11×11格，故此版本121格、2工具有依据，不代表未来版本永远不变。详见 [审计](input-layer-audit.md)。

## 拟议 wire 结构

新增字段必须通过明确 observation schema 版本或 capability 协商；现有 adapter 对未知字段严格拒绝，不能往 v2 随意塞字段并称兼容。以下版本号是拟议名称，未发布。普通场景仍沿用现有记录。

```json
{
  "schema": "autospire-observation-v3",
  "state": {"decision": "event_choice", "scene_subtype": "crystal_sphere"},
  "special_scene": {
    "kind": "crystal_sphere",
    "board": {"width": 11, "height": 11, "divinations_remaining": 5, "finished": false},
    "cells": [
      {"ref": "cell-opaque-ref", "x": 0, "y": 0, "hidden": true, "content": {"availability": "unknown"}},
      {"ref": "another-cell-ref", "x": 1, "y": 0, "hidden": false, "content": {"availability": "known", "kind": "empty"}}
    ],
    "tools": [
      {"kind": "small", "enabled": true},
      {"kind": "big", "enabled": true}
    ],
    "legal_targets": [
      {"tool": "small", "cells": ["cell-opaque-ref"]},
      {"tool": "big", "cells": ["cell-opaque-ref"]}
    ]
  }
}
```

示例仅展示两格，真实 cells 必须包含 width×height 个唯一坐标，不是可截断列表；remaining=5 是结构示例，不代表初始机制。合法性来自引擎当前状态，工具 enabled 是该工具至少一个合法目标等显式约定的结果，不由模型猜测。legal_targets 可使用稀疏引用列表；它是动作约束，不是复制格子内容。

content 状态必须区分隐藏未知和揭开空格。揭开后允许类别 gold/potion/card/relic/curse；只提供真实公开的 rarity、big_gold 等属性，未适用字段标记或按精确 schema 省略。当前旧 stats 的 visible_* 信息应全部有对应字段。不能从私有 replay evidence 读取奖励模型、隐藏物品范围、RNG 或未来奖励。

工具公共机制如范围只有经当前游戏公开规则确认后才可加入；此稿不凭空编造半径、消耗或将 Big 当成单格效果。board.finished 若完成后已无该场景观察，不要求额外制造一次终局小游戏帧。

## 新动作语义

拟议模型动作：`crystal_use(tool_kind, cell_ref)`。工具是固定符号，格子是对象指针。先选择工具，再用合法目标掩码选择格子，完整命令一次提交。两个动作子单元之间不采样环境新观察。

拟议原生命令参数可以使用 `{tool: "small", x: 0, y: 0}`；适配器必须以当前观察 ref 映射坐标，拒绝过期/未知引用。执行器再次校验棋盘存在、操作完成状态、坐标边界、工具枚举和目标合法性，再调用 native SetTool/CellClicked；不把已经揭开的目标静默改成相邻格。

## 旧数据确定性迁移

仅当 choice.context 精确等于 `EVENT.CRYSTAL_SPHERE:minigame` 且字段验证通过时启用迁移；普通事件不能按 kind 模糊匹配。

1. 根据可见 stats 的 grid_x/y 聚合，检查同格两条记录的尺寸、remaining、hidden、公开内容完全一致。每格恰好 Small/Big 各一条，坐标完整且唯一。冲突、缺项直接报告迁移失败，不择一覆盖。
2. 将公共尺寸与资源提升到 board；同格内容合并为一条 cell。工具身份保持 small/big；每条原 choice.ref 保留到 `(tool, cell_ref)` 的迁移映射。
3. 以原 legal_actions 建立每工具合法目标集合，保留 disabled 差异；不得仅用 hidden 推导所有版本的合法性。
4. 示范动作按原 choice 引用查映射。只有验证原 index 与 `2*(y*width+x)+tool_index` 一致后才可用算术映射；不盲用固定11。
5. 发往旧执行器时仍转换为现有 choose_option/option_index，并校验当前观察 revision；发往新执行器使用新命令。旧引擎只接受11宽时，不伪造对其他宽度的兼容。

合并后 cell_ref 可以是当前观察命名空间内确定性的坐标引用，但不是可跨重建永远稳定的实体身份。轨迹级身份需要小游戏实例标识；不能用未来信息推断实例编号。

## 迁移验证与发布顺序

- 同一旧观察转换前后，完整合法 `(tool,x,y)` 集合一致；所有公开内容、资源和坐标一致。
- 对每个合法旧动作做新旧映射往返；禁用动作仍禁用。边界格、已揭开格、资源耗尽和动作进行中状态必须覆盖。
- 变化隐藏物品、RNG 和私有 evidence 不改变模型记录；只改变实际公开内容才改变相应输入。
- 真实 native 运行比较 Small/Big 点击结果、资源变化、结束后的奖励流；结构单测不能替代这些集成验证。
- 更新协议版本、适配器、动作转换、fixture 与缓存版本；旧缓存显式迁移或拒绝，不混用 schema。
- 先兼容读旧/新数据，再切换新导出，最后移除旧读路径。训练中同一场景只能有一种表达，不能同时输入旧242选项和新121格造成双份信息。

当前结构输入层可原样保留旧水晶球 choice，不实施本迁移。本轮模型组件与 vendor 正在独立修改，迁移需要后续专门变更并验证。
