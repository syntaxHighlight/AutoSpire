# 原版注册表集合的 31 个消费者

固定 Steam build `24724944` 的原版 SHA-256 为 `9cb4f1ad8c9f284aa8fec3122ffd6d780bbf543d875c817abdd12ff63fbf12b4`，MVID 为 `57785517-0b16-42b9-8b36-bad6fb28384b`。从 `extras.modelDb` 的 71 个调用取目标类型为 `Models.ModelDb`、返回指定 `IEnumerable` 的七个 getter，得到 31 个完整调用者、偏移和目标签名。这里的 `explained` 只说明这一集合在该调用点的用法以及已核的权限边界。 [逐项用途](sites.tsv) · [总账成员](../../rule-ledger/members.tsv)

| 用途 | 调用点 |
| --- | ---: |
| 普通玩法查池 | 1 |
| 卡牌册与药水册 | 4 |
| 账户统计 | 2 |
| 开发命令的实际局内写入 | 3 |
| 开发命令的账户已见写入 | 2 |
| 开发 ID 补全与校验 | 7 |
| 开发美术检查 | 4 |
| 预加载 | 6 |
| 静态目录聚合 | 1 |
| 序列化初始化 | 1 |

## 普通玩法中的实际查池

`CardModel.get_Pool@0010` 只在没有缓存时，以已实际提供的定义 ID 查找第一个含该 ID 的牌池，缓存后直接复用。无匹配时要在 MockCardPool 找到同一 ID 才回退，否则抛错。卡面会使用该归属。`CardFactory.GetDefaultTransformationOptions` 对 Quest 类型或 Event、Ancient、Token 稀有度的原牌用 Colorless，其余用现有原牌的这一实际池。调用者结合持有者解锁、人数、允许稀有度、原牌 ID 和战斗约束筛选，再实际抽取和创建。联合目录在这里只用于查一张现有牌的归属。源牌与可见替换候选仍由各自窗口的原生条件决定。 [真实卡牌生成与变形](../../run-generation/card-sources/README.md)

`ModelDb.get_AllCards@0009` 把五个角色池、七个共享池和各角色起始牌去重聚合为目录。注册存在、目录入选、实际可抽和当前可见分别有自己的原生输入。Deprived 及其卡牌在常规目录之外。药水目录反而包含 MockPotionPool，这使普通查询某些目录值与真实生成池不同。 [Mock 的实际边界](../mock-operands/README.md)

## 可以查到的内容

- 卡牌册在 `NCardLibraryGrid._Ready` 用所有牌池为 `InitialSorter` 建排序输入，并将 `ShouldShowInCardLibrary` 为真的目录实例编入列表。打开时 `RefreshVisibility` 另读账户已见 ID，并用账户解锁状态和 `CardMultiplayerConstraint.None` 得可解锁候选。卡牌册能包含普通单人奖励排除的多人牌定义。遮蔽牌面和已见文本仍依实际册的可见性判定。
- `NPotionLabCategory.LoadPotions` 从广义药水集合筛本组稀有度，按共享／角色池排序，并依据档案解锁与已发现决定 Locked、NotSeen 或 Visible。四组为 Common、Uncommon、Rare、Event 加 Token。即使曾显式发现测试药水，None 没有药水册组。
- `NGeneralStatsGrid.LoadStats` 从 Stats 菜单调用。卡牌底行把档案 `DiscoveredCards.Count` 与 `AllCards.Count()` 分别作为已发现数和总数交给 `RatioFormat`。药水底行直接显示 `AllPotions.Count()`，包括 MockPotionPool 的 None 药水。英文和简中文案都带格式化参数。数字属于账户统计，可以在册菜单授权范围内找到。

从局内进这些页面，仍需原生暂停入口、稳定可输入状态及 Compendium 权限。局中能打开菜单与每行可查内容由不同调用决定。 [暂停权限](../../compendium/entry/README.md) · [原版卡牌册](../../compendium/cards/README.md) · [原版药水册](../../compendium/inventory/README.md)

## 局内加载、目录与开发工具

- `OneTimeInitialization.ExecuteEssential@0074` 调 `ModelIdSerializationCache.Init`，按注册类型确定模型 ID 的类别、条目数字映射、可保存字段和校验。此处会读取广义注册表。身份进入序列化表不构成普通取得或查阅证据。
- `ExecuteDeferred@005b` 调 `ModelDb.Preload`。首次取 AllCards 和 AllPotions 建缓存枚举，随后再进 AllCards 枚举解析卡池和头像路径，AllPowers 枚举解析普通及大图标路径。`LoadRunAssets` 在非 TestMode 用 `GetRunAssetPaths` 构建当局资源集合。它从所有牌池取能量图标，也沿名为 `DebugEnchantments` 的全定义枚举取非缺省的附魔图标。两条资源链在普通启动可执行，作用是加载资源。
- 开发控制台有实际改变：显式卡牌 ID 用原生 scope 创建并加入指定牌堆，删牌按实际 Hand／Deck 中首个匹配实例处理，药水 ID 经原生许可与药槽尝试进入腰带。对应的补全方法只输出可输入的 ID。删牌补全没有当前候选时才退回全部目录。附魔和负面效果的集合调用同样只作补全，实际施加是另一路调用。
- `UnlockConsoleCmd` 的两个静态委托输出 ID 并用于补全和验证。省略明确 ID 列表时，两个执行方法遍历对应目录并写入账户已见，外层才保存进度。它们与标记时间线 epoch 的分支分开。美术诊断的四处枚举检查卡头像、能力图标、附魔图标或负面效果 overlay，输出缺失图案的路径和原说明，不施加模型的玩法效果。

## 复算

用[现有 NativeExtra 提取器](../../README.md#重建)重建同一原版的 `extras.json`。约束取 `Models.ModelDb` 且 getter 命名为 `get_AllCards`、`get_AllCardPools`、`get_AllPotions`、`get_AllPowers`、`get_DebugAfflictions`、`get_DebugEnchantments` 或 `get_All` 的指定集合返回。下面从总账与本地用途表双向核对完整键和目标。未展开其余 40 个注册表调用。此次只读取原版元数据与局部方法，未运行游戏。

```sh
diff -u \
  <(awk -F '\t' '$1 == "registry-callsite" && $5 ~ /^scg[.]IEnumerable`1<Models[.](CardModel|CardPoolModel|PotionModel|PowerModel|AfflictionModel|EnchantmentModel|AbstractModel)> Models[.]ModelDb::(get_AllCards|get_AllCardPools|get_AllPotions|get_AllPowers|get_DebugAfflictions|get_DebugEnchantments|get_All)\(\)$/ { print $2 "\t" $5 }' ../../rule-ledger/members.tsv | sort) \
  <(tail -n +2 sites.tsv | cut -f1,2 | sort)
```
