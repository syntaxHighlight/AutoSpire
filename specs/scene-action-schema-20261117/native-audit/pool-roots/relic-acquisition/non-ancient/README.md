# 非 Ancient 遗物的原版取得根

固定 Steam build `24724944` 的 299 个注册遗物中，197 个原生稀有度非 Ancient。196 个有正常单人取得路径，余下的 Deprecated Relic 属旧数据恢复。120 个可从普通稀有度供给取得，30 个属于普通商店专档，5 个是角色起始遗物，6 个由现有遗物替换产生，34 个来自具体事件或任务交互，1 个是普通供给耗尽时的 Circlet。此处的可取得指可满足的原版实际来源，逐种子抽中、提交后效果及展示另有证据边界。[197 项 ModelId、完整类型、实参来源与发放锚](sites.tsv) · [Ancient 取得根](../README.md)

## 普通供给

`RelicGrabBag.Populate(Player, Rng)` 在 `06000b8f@001e` 和 `06000b8f@003b` 取 SharedRelicPool 和该玩家角色池的已解锁成员，留下 Common、Uncommon、Rare、Shop 并逐档洗牌。共享随机供给共有 115 个，包含 90 个 Common、Uncommon、Rare 和 25 个 Shop。每个角色池另外贡献 6 个常规稀有度和 1 个 Shop。每个角色的 Starter 可在同一池的广义目录出现，实际由 `Player.PopulateStartingRelics` 发放。随机角色按钮会在正常 Embark 前解析成五个角色之一。[角色与原生解锁](../../../run-generation/profile-start/README.md)

SharedRelicPool 的 `GetUnlockedRelics` 应用 Relic1Epoch 到 Relic5Epoch，各去掉三件该档案尚未揭示的指定遗物。一个角色池的对应 3、6 号 epoch 各约束三件。197 项表中的 `epochs` 来自各 `get_Relics` 的具体 IL 成员匹配。目录归属见 `pool_ids`，某次抽取还取决于角色、档案、当前累计楼层、已消费的袋、稀有度与调用端过滤器。Lasting Candy、Razor Tooth、Sparkling Rouge 同时出现在 Shared 与 Event 的广义列表，仍可通过 Shared 随机供给。Fresnel Lens 列在 Shared，稀有度是 Event，实际由 Drowning Beacon 的 Climb 发放。

| 来源 | 供给和实际的取得 |
| --- | --- |
| 战后、普通随机事件与其他个人袋抽取 | `RelicFactory.RollRarity(Rng)` 在无测试覆盖时根据随机数的 0.5 与 0.83 分界返回 Common、Uncommon、Rare。`06004f21@0017` 从个人袋前端取，`06000b99@002a` 先移除本局 `IsAllowed` 为假的成员，再应用当次过滤。普通精英战默认生成常规遗物奖励，普通怪物和 Boss 默认奖励不带它。特定效果可以增减这些实际奖励。领取才走 `0600998b@007f`。 |
| 普通商人 | `MerchantInventory.PopulateRelicEntries` 在 `06005179@000e` 和 `06005179@001c` 掷两档，第三槽请求 Shop。`0600518d@0021` 从个人袋后端取，补货用新的正常档及当下货架黑名单。库存不足的 fallback 是 Shop → Common → Uncommon → Rare → Circlet，因此商店专槽也可以显示普通档或 Circlet。原生在填货时登记该遗物已见，实际购买在 `0600b0a5@00d4` 取得。 |
| 宝箱 | 共享袋由 `RunManager.InitializeNewRun` 的 `06000c3b@0030` 按 SharedRelicPool 的已解锁清单分桶，选取按当前原生票选结算。普通 `BeginRelicPicking` 的 `0600151e@0077` 只请求 Common、Uncommon、Rare。共享袋还有 Shop、Event 或 Ancient 档位时，普通箱的稀有度链同样跳过它们。首次无完成局的单人首箱在个人袋仍含 Gorget 时可以固定给 Gorget。多人落选备用队列来自已经授予别人的同 ID，单人没有该来源。 |
| 教程与其他明确来源 | 满足首次无 epoch 铁甲的奖励教程时，头两个真正精英地图点分别指定 Vajra 与 Ornamental Fan，若已从个人袋消耗，则教程帮助方法退回普通奖励。黑星、Calling Bell、Wongo 和 Crystal Sphere 各有明确的原生奖励构造或袋抽取，可以给同一正常遗物提供第二来源。 |

17 个随机遗物覆写 `IsAllowed`，都用 `RelicModel.IsBeforeAct3TreasureChest`。其实际谓词是本局累计 `TotalFloor < 41`，多人用 `< 38`。Lasting Candy 另排除存在结束局数为零的 Ironclad。已完成过局的铁甲或其他可选角色满足该附加门。资格在出袋时检查，已产生的报价仍用原先绑定的实物。五个非 Ancient 遗物的 `IsAllowedInShops` 原生常量为假，分别是 Amethyst Aubergine、Bowler Hat、Lucky Fysh、Old Coin、The Courier。它们不上普通随机商店及使用同一过滤的 Wongo 摊位，仍可从相应稀有度的非商店来源取得。30 个 Shop 遗物都通过该商店门，Dragon Fruit 还受累计楼层门约束。

## 固定来源、替换和恢复

| 实际来源 | 判定 |
| --- | --- |
| 角色起始与 Touch of Orobas | 五个已解锁角色各按原版起始清单克隆一件。Orobas 的 Touch 把实际持有的起始遗物换成对应五件之一。表的 `offset` 定位映射，`grant_key=06009dd8@0089` 指向实际 Replace。两者稀有度均为 Starter。 |
| Sword of Jade 与 Byrdpip | Sunken Statue 的 Grab Sword 取得 Sword of Stone。持有时赢得五场原生 Elite 房间战斗，胜利回调将它置换为 Sword of Jade。Byrdpip 由持有 Byrdonis Egg 后的原生休息点 HATCH 取得。 |
| Doll Room 与 Trash Heap | Doll Room 在第二幕由三件实物集合生成。随机或付血换来的选择发放已确定的实物。Trash Heap 的 DIVE IN 先结算伤害，再从五件确定的遗物随机取得一件。 |
| Fake Merchant | 第二幕或以后、单人，携带至少 100 金或 Foul Potion 时才入事件抽取。货架从九件仿品选六件，购买走 `MerchantRelicEntry`，掷药进入战斗并获胜也可领取未售库存。Fake Merchant’s Rug 是此战的额外奖励。Potion Courier 的 GRAB POTIONS 是正常 Foul Potion 来源，可跨事件携带。 |
| History Course | War Historian Repy 的 `IsAllowed` 恒假。Hive 的 The Lantern Key 战斗奖励可给实际 Lantern Key 任务牌。保留到第三幕时，该牌的两个 Hook 把问号限制为事件，并以 Repy 强制替换已选候选。解锁笼子消费对应钥匙，`0600a720@002d` 取得 History Course。事件队列另有穷尽时的 fallback，本表以已证的普通任务链作主根。[事件原生改选](../../../run-generation/pool-sites/sites.tsv) · [任务牌来源](../../../run-generation/card-sources/witnesses.tsv) |
| Wongo 的箱与徽章 | 第二幕、具备入场所需金币。实际 Mystery Box 支付后直接给 Mystery Ticket。三种购买记下当局的 8、16、32 点之一，徽章门比较账户点数模 2000 加当次购买点数是否达到 2000。普通账户可满足门槛，从零开始的一局无法跨过它。 |
| 其余固定事件 | 用实际选项回调的类型化取得，或当前绑定模型及后继发放作证。包括 Tea Master 的付费和无礼选项、Grave 的可附魔门、Colossal Flower 的两次继续与伤害、Drowning Beacon 的 Climb。表保留逐项键和取得限定，事件准入另取原生幕、解锁与 `IsAllowed`。[事件候选门](../../../run-generation/event-gates.tsv) |
| Circlet | `RelicFactory.get_FallbackRelic` 在 `06004f1d@0000` 指向 Circlet。个人前后出袋和共享宝箱均可回退到这件原生 None 的遗物。Touch of Orobas 在起始遗物无对应映射时另有同物 fallback。RandomCharacter 的未解析模板也列 Circlet，正常 Embark 前已经完成角色解析。 |
| Deprecated Relic | 三个外部直接类型或字面引用分别来自旧 ID 的 SaveUtil 回退、DeprecatedRelicPool 和历史界面。个人袋拒绝 None，普通共享抽签及固定事件无相应发放。按 ID 调试添加、旧或外部构造存档仍可带入，表标 `legacy_restore_only`。 |

旧存档恢复和多人同步可按载入 ID 创建实物。开发控制台、原版无直接设置调用者的 `TestRngInjector`、外部可变模型和模组均可跳过普通随机池和事件条件。图鉴、静态目录和历史界面接触更广的定义集合，具体取得仍要追实际发放调用的值来源。[公共入口的适用范围](../README.md#不同的供应和恢复入口)

## 对 CLI 的实际含义

- `native_profile` 从真实复制档构建 UnlockState。旧 `legacy_default` 和 `standard_unlocked` 使用全解锁输入。首箱 Gorget 教学、Lasting Candy 的新人排除和遗物 epoch 可区分两类局的实际候选。[启动与档案来源](../../../run-generation/profile-start/README.md)
- Wongo 的单次事件仍按该局真实基线的 `Progress.WongoPoints` 计算。正常游戏由 `ProgressSaveManager.UpdateProgressWithRunData` 把当局 `ExtraFields.WongoPoints` 累加至账户，CLI 的 `SetUpNewSingleplayer(..., shouldSave:false)` 跳过正常结束时的账户累加。从已近阈值的档案启动可满足原公式，重复从同一隔离基线采集不会模拟真实账户积分积累。[CLI 的档案与结算边界](../../../run-generation/profile-start/README.md)
- CLI 从 `TreasureRoomRelicSynchronizer.CurrentRelics` 发布已揭露的宝箱奖励并消费真实投票结果。Calling Bell 的原生 TestMode 分支使用固定遗物，CLI 对其局部增加 Harmony 恢复原生随机供给。Fake Merchant 的 Foul Potion 从原版 GUI 的条件接回同一事件战斗入口。表的正常取得标签仅说明取得来源。[运行时替代与边界](../../../runtime-patches/README.md)

## 复算

先按上一层生成原版 Ancient 审计 `trace.json`，其中已有全部 299 个注册遗物。以下从仓库根运行，`$parent_trace` 指该 JSON，`$original_dll` 是 SHA-256 `9cb4f1ad8c9f284aa8fec3122ffd6d780bbf543d875c817abdd12ff63fbf12b4` 的固定原版，`$cecil_dll` 为 Mono.Cecil 0.11.6。构建和执行使用 .NET 9。[父提取器的命令](../README.md#复算)

```sh
audit=specs/scene-action-schema-20261117/native-audit/pool-roots/relic-acquisition/non-ancient
work=$(mktemp -d)
cp "$audit/../../NativePoolRoots.csproj" "$work/Trace.csproj"
cp "$audit/trace.csx" "$work/Program.cs"
dotnet build "$work/Trace.csproj" -c Release "-p:CecilDll=$cecil_dll" -o "$work/out"
dotnet "$work/out/Trace.dll" "$original_dll" "$parent_trace" > "$work/source.json"
node "$audit/recompute.mjs" "$work/source.json" "$parent_trace" data/static/definition-inventory.json --verify
```

提取器补出 473 个外部具体类型或字面 ID 命中和 97 个供给调用锚。校验同时读取父层的确切发放调用，按 ModelId、完整类型、稀有度、所有池归属和原版 IL 偏移复算 197 行，要求来源和既有库存双向一致。`offset` 指当前 `caller` 的方法 token 与 IL 偏移，`grant_key` 指实际发放或进入随机袋的下一处来源。未启动游戏或读取 PCK。
