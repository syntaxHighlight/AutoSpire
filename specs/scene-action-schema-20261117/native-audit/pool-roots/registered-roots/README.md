# 五类原生角色、幕和内容池

固定 Steam build `24724944`、MVID `57785517-0b16-42b9-8b36-bad6fb28384b`，原版 `sts2.dll` SHA-256 为 `9cb4f1ad8c9f284aa8fec3122ffd6d780bbf543d875c817abdd12ff63fbf12b4`。从 1,660 个注册模型按五个基类取 46 个确定 ID。43 项已解释其实际来源、访问方式及对玩家公开的粒度，3 项的运行实例限于测试注入。逐项表可按注册 ID 与完整 CLR 类型匹配中央清单。[模型边界、来源和公开面](members.tsv)

| 模型类别 | 数量 | 本轮判定对象 |
| --- | ---: | --- |
| CardPoolModel | 14 | 五个角色池、七个共享池，以及仅供测试的 DeprivedCardPool 与 MockCardPool |
| PotionPoolModel | 10 | 五个角色池，Shared、Event、Token、Deprecated 和会被原版广义目录实际枚举的 MockPotionPool |
| RelicPoolModel | 9 | 五个角色池，Shared、Event、Fallback 和 Deprecated |
| ActModel | 5 | 四个标准幕候选和单独服务旧历史的占位幕 |
| CharacterModel | 8 | 五个可玩身份、主菜单随机选择、旧历史占位、测试用 Deprived |

五个基类均将 `ShouldReceiveCombatHooks` 设为 false。在已核的模型 Hook override 表中，这 46 个具体类型没有实现战斗 Hook 虚槽。其行为由角色选择、创建玩家、候选工厂、地图生成或图鉴直接调用的 getter／方法体现。以“没有战斗 Hook”结案会遗漏这些路径。成员模型上各自的出牌、使用药水、获得遗物等行为由那些模型自己的条目负责。[虚槽归属](../../rule-ledger/activation/overrides.tsv)

## 角色及幕如何进入一次运行

原生角色菜单通过 `ModelDb.AllCharacters` 与档案 `UnlockState.Characters` 建立按钮。五名角色的属性、起始牌组、初始遗物分别进入 `Player.CreateForNewRun` 与随后的实际构造；起始数值仍可受进阶和原生初始化影响。RandomCharacter 虽然 `IsPlayable=false`，却是普通单人确实可用的控制。在五名角色全解锁时显示，`StartRunLobby.BeginRunLocally` 完成选幕后，从同一随机流挑选一名角色并替换它，再应用所选角色的进阶。RandomCharacter 自己定义的铁甲池、示品牌组及 Circlet 不会成为这局的起始物。档案模式 CLI 目前从具名角色开局；原游戏已定位的随机按钮在桥接层仍有缺口。[原生启动与 CLI 范围](../../run-generation/profile-start/README.md) · [各角色起始牌组](../../run-generation/card-sources/README.md)

`ActModel.GetRandomList` 从 `ModelDb.ActsByIndex` 按槽选择解锁模型，生成的各幕房间列表与玩家进入地图时看到的节点是不同层次。固定四幕的遭遇、事件、古神个数见各自模型行。新游首幕的首次发现优先与 Overgrowth 初次局有序房间前缀来自不同方法。四幕还各自实现 `GetMapPointTypes`、Boss 发现顺序、地图配色与场景资源。来源已能解释为何该幕能出现，不能把后台已抽的所有未来房间直接送进观察。原版图鉴只开放已发现幕等符合条件的当前项。[选幕和生成顺序](../../run-generation/profile-acts/README.md) · [各幕完整候选及排除项](../../run-generation/pool-sites/README.md) · [怪物图鉴门槛](../../compendium/bestiary/README.md)

`DeprecatedAct.Index=-1`，即使 `IsUnlocked` 返回 true，普通按幕序号分桶早已跳过它。旧历史的 `NMapPointHistory.LoadHistory` 可以通过 `ActOrDeprecated` 获取该占位幕。`DeprecatedCharacter` 可由历史详情及部分徽章读到，`NRunHistory.SelectPlayer` 还会创建只用于历史展示的玩家。实际继续局的 `ActModel.FromSave` 和 `Player.FromSerializable` 均严格按存档 ID 查找模型。旧记录有占位展示不能推出任意未知幕或角色的继续局成功。三种物品的 `FromSerializable` 则分别存在真实的 `CardOrDeprecated`、`PotionOrDeprecated` 和 `RelicOrDeprecated`。

## 内容池里的对象何时公开

- **卡牌。** 固定牌源表给出 603 个牌定义的原生池归属；五个普通角色池、七个共享池与起始牌合并得到 596 个独立定义。商店和奖励各从实际角色池、无色池或特定效果选取，受档案 epoch、人数、种类与稀有度等条件约束。其余共享池有实际具体来源。四种任务牌分别进入相应效果，状态与衍生牌受创建点控制；Quest、Event 等还会影响变形规则。卡的 `Pool` 和 `VisualCardPool` 各有消费点，颜色相同不能推出同一供应池。固定牌册还按 `ShouldShowInCardLibrary` 排除两个定义，余下 594 个身份按当前视图、是否解锁和是否已见呈现。普通局没有七种由测试牌池构造的 Mock 牌。[逐牌归属和原生调用者](../../run-generation/card-sources/README.md) · [牌册真实分组和遮蔽](../../compendium/cards/README.md)
- **药水。** 五个角色池都由对应的第 4 个 epoch 提供三种专属药水；各池 getter 在该期未揭示时返回空。普通药水工厂将当前角色已解锁药水与 SharedPotionPool 已解锁药水合并，用自身随机流按实际稀有度挑选。战内创建额外检查 `CanBeGeneratedInCombat`。采购、获得和选择在各自场景才显现。`ModelDb.AllSharedPotionPools` 实际含 MockPotionPool，`UnlockState.Potions` 也能枚举其唯一成员。这位成员的稀有度为 None，普通工厂及四个药水册分组都不会选它。故该**池定义的广义目录路径**属于已解释项，测试药水获得另属测试范围。[原生目录消费者](../registry-collections/README.md) · [Mock 药水完整边界](../mock-operands/README.md) · [药水册与遗物册](../../compendium/inventory/README.md)
- **遗物。** `RunManager.InitializeNewRun` 构建共享宝箱袋，并为玩家按需填充个人袋。个人袋合并 SharedRelicPool 与本角色池的已解锁成员，再取 Common、Uncommon、Rare、Shop。出袋还检查当前运行的 `IsAllowed` 及调用者该次过滤。起始遗物直接由角色发放，古神礼物由真实选项产生。EventRelicPool 中的 142 项是定义目录，未选择的特殊遗物不会因此成为当前奖励。抽不到可用遗物时 `RelicFactory` 直接返回 Circlet。它确实能进入持有物，尽管其稀有度 None 不属于通常可查的遗物册分组。[普通奖、宝箱、古神与特殊来源](../../run-generation/README.md) · [遗物册的公开边界](../../compendium/inventory/README.md)

从这五类定义能说明“来源如何参与执行”，但不能给任意成员认证训练可见性。单人看不到的多人专用牌仍在完整池清单内；无模组配置的 `ConcatModelsFromMods` 不会加入类型；旧存档／历史或测试专用入口不成为新游的正常候选。每项的可见性列只描述已核公开边界，不把美术素材、具体成员的全部效果或桥接器未实现的界面计为完整覆盖。

## 复算

按[固定 DLL 提取方法](../../README.md)生成 `native.json`，然后执行：

```sh
node verify.mjs /path/to/native.json
```

校验器比较精确 ID、类型、分母、已核 Hook 归属与现有逐牌池引用；不读取存档或回放。要复核非 Hook 的直接行为，可用 ILSpy 对固定 DLL 逐一反编译 TSV 的 full_type 及 evidence 中的实际调用者。此次使用原版程序集、已有来源清单与已归档专项，没有新开局。
