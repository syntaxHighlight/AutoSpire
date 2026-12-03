# 原生事件选项的可见边界

本文中的 `src/schema/` 和 `tests/schema/` 指向历史实现与用例，可从退役前的提交定位。 [历史证据与提交](../../../../reports/rebuild-evidence.md#node-诊断与历史用例)

审核的是 Steam 构建 24724944 的原版程序集，SHA-256 为 `9cb4f1ad8c9f284aa8fec3122ffd6d780bbf543d875c817abdd12ff63fbf12b4`。[`construction.tsv`](construction.tsv) 按 64 个外层类型归并 IL 调用点，包含闭包和异步状态机。共有 176 个按键构造、4 个带继续或重入标志的构造、7 个显式传入两个 `LocString` 的构造、1 个复制构造，以及 102 个 `EventModel.RelicOption` 调用。通用工厂、测试和目录入口仍按源码归在各自类型中。这些是构造调用点数。实际可用按钮始终由当前原生实例的 `CurrentOptions` 和其页面决定。

## 原生消费入口

- `NEventRoom.SetOptions → Layout.AddOptions` 读取当前 `EventOption` 实例。按钮 `_Ready` 在独立的标题与说明变量上覆写当前事件的 `DynamicVars` 后格式化。普通房间说明另有角色与多人称呼变量。锁定按钮依然绘制自己的标题和说明，但不会执行选项，也不会在 `OnFocus` 打开提示。绑定遗物的 Ancient 按钮可以显示当前遗物图标。
- `NEventOptionButton._Ready` 与后续按钮刷新，在选项未锁定时调用 `Option.WillKillPlayer(Owner)` 决定持续红光。[`warning-sites.tsv`](warning-sites.tsv) 有 24 个伤害、3 个最大生命减少、3 个直接设置回调的外部调用点，另有前两种各一条内部委托封装。原生伤害与最大生命回调只比较实际生命值和闭包内的损失。Tablet of Truth 的两处直接回调读取当前最大生命及当前阶的 `DecipherMaxHpLoss`。Trial 拒绝后 Double Down 的直接回调恒真。单人 `OnRelease` 仍执行按钮，多人死亡保护另有拒绝分支。
- `EventOption.FromRelic` 优先按事件本身提供的标题、说明。否则使用实际绑定遗物的 `Title` 与 `DynamicEventDescription`。后者先找 `<relic>.eventDescription`，再回退到 `<relic>.description`。固定引擎的 headless `LocString.Exists` 容许不存在的键，读出按实际语言文件恢复这一步回退。
- 当前页状态由 `SetEventState` 决定。正在选择哪一分支只使用同页实际实例和序号，不从 `AllPossibleOptions`、选项历史字段、闭包目标、随机流、未来页面模板或未选结果对象补充。

## 对照样本

| 事件 | 选择前可见与提交后的边界 |
| --- | --- |
| The Future of Potions | 每瓶药水产生独立的标题和说明，却使用同一语义键。原生主动显示当前药水名、交换后卡牌稀有度和已确定的卡牌类型。两行的 `ref` 和索引不同。具体升级牌在实际 `Trade` 创建奖励时才生成。普通先前把药水、稀有度和类型拼成内部本地化键。现在按每行来源翻译，标题和说明里的 Rarity 各自绑定，普通可直接读已渲染文本。 |
| Welcome to Wongo’s | 入场预抽 Featured Item。金币足够时，当前 Featured 的说明和提示公开该名。金币不足时，另一个锁定实例只显示所需金币，其他按钮的说明也不引用预抽奖品。Bargain Bin 的具体遗物在提交后才抽，Mystery Box 提供延后生效的票券。实际英文样本显示 Tungsten Rod，中文锁定样本没有该名字或 `RandomRelic` 参数。 |
| This or That | 相同种子下 This 损失 6 生命，80 HP 时红光为 false，恰好 6 HP 时为 true。按钮仍在单人合法动作域。That 公开 Clumsy 和随机遗物承诺，实际遗物在选择后产生。 |
| Orobas 的 Glass Eye、Sand Castle、Touch of Orobas | 前两件当前按钮恢复标准遗物说明。后者按实际分支显示已确定的原遗物和替换遗物标题，未激活的分支不吐原始变量。用真实 Touch 按钮的原生条件格式器验证，令前件名称为空并写入独立替换哨兵后，两种读出均没有哨兵。 |
| Colossal Flower | 当前按钮用当阶 `_prizeDamage` 触发致死提示及文本中的当阶奖品变量。后续 Gold 阶和 Pollinous Core 进入各自页面后才建对应按钮；静态文案存在不构成当前可见。 |
| Doll Room、Amalgamator、Bugslayer、Relic Trader | 前者只有在付出生命后才构造给定结果的单项按钮，初始随机按钮没有该结果。后几项会给已确定的牌或遗物附带原生悬停内容，有些详细效果只存在于独立提示中。 |

成员选择器不直接授权发布底层值，格式器分支内的占位也不授权发布未选分支。例如四种原生遗物事件说明的 `.StringValue:cond` 与嵌套文本，覆盖 Archaic Tooth、Dusty Tome、Pael’s Tooth 和 Touch of Orobas。发布保留这四种当前已渲染的实际文字。结构变量只从实际采用的模板顶层取得，普通 `vars` 也使用实际显示源。选项标签碰撞时保留各自文本，避免把两个不同值压成同一个键。

新增 `lethal_warning` 在当前原生按钮的 `autospire.choices[]` 与普通 `options[]` 中一致发布。锁定行为 false，合成的 Trial 弃局确认与水晶球格子缺席。当前处理没有新增选择后的通用披露；结算页是否仍作为一步或成为提交回执，继续按各路径证据处理。独立悬停提示与 Ancient 遗物图标仍有缺口，不能用静态字典、选项状态或未公开抽取结果补足。

## 复验

`Operations.Checks event_option_boundaries` 固定种子检验同键药水的两个独立按钮和实际交换奖励、锁定的随机线索、恰好等于生命的红光、古神遗物回退和格式器不可见分支。有效 IPC 样本使用相同种子 `event-option-boundaries`，该次 headless SHA-256 为 `ba944ff2bd3ca63cc6108ef85703fb2d875aea5a0fe5b54e670971100ea1cf38`。一条普通英文（200 金币）、一条紧凑中文（150 金币），两条都验证重复读取返回同一决策。独立用例使用调试入口设置起始生命、金币或药水并进入目标房间，覆盖目标事件本身，无需跑完整局。历史用例 `tests/schema/event-options.mjs` 从 `AUTOSPIRE_EVENT_OPTION_FIXTURES` 读取实帧目录，验证消费及共享资产读回。

从仓库根复算以下两个按调用点归并的表。默认目标为 .NET 9，当前本机可使用 `-p:AuditTarget=net11.0`。

```sh
audit=specs/scene-action-schema-20261117/native-audit/event-options
scratch=$(mktemp -d)
dotnet build "$audit/EventOptions.csproj" "-p:CecilDll=$CECIL_DLL" --artifacts-path "$scratch"
for item in warnings construction
do
  file=$item.tsv
  if [ "$item" = warnings ]; then file=warning-sites.tsv; fi
  dotnet "$scratch/bin/EventOptions/debug/EventOptions.dll" \
    vendor/sts2-cli/lib/sts2.dll.original "--$item" | cmp "$audit/$file" -
done
```
