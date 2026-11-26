# 固定原版 TestMode 的配置和读点

源为 Steam build 24724944 的 `sts2.dll.original`，SHA-256 为 `9cb4f1ad8c9f284aa8fec3122ffd6d780bbf543d875c817abdd12ff63fbf12b4`，MVID 为 `57785517-0b16-42b9-8b36-bad6fb28384b`。下文的十六进制方法 token 和 IL 偏移只在这份原版程序集内定位。与 [磁盘 IL 比较](../assembly-diff/README.md) 和 [启动后 Harmony 注册](../runtime-patches/README.md) 一起读。后者的探针结果只证明其记录的具体构建。

## 配置与覆盖边界

原版类有 10 个成员声明。静态布尔值 `IsOn` 由默认零值开始，`IsOff` 取反。原版程序集内唯一直接有意开启入口是 `TurnOnInternal` 写入 true，该方法在本程序集内没有直接调用者。CLI 则在第一次初始化主动写入 `TestMode.IsOn = true`。原版 `IsTestRunFromCmdline` 单独查询进程参数里的 `RiderTestRunner/` 子串。它的两个消费点分别修改编辑器日志判定及 Sentry 初始化，且无布尔值写入。原版类有两个检查方法，直接调用只命中 `AssertOn` 的四个测试能量覆盖设置器。能量数值还取决于设置器实际被调用。 [初始化源](../../../../vendor/sts2-cli/src/Sts2Headless/Runtime/RunSimulator.Initialization.cs#L14)

[逐站点清单](sites.tsv) 有 **396 个直接引用，分布在 388 个方法**。其中 322 个 `get_IsOn`、65 个 `get_IsOff`、4 个断言调用、2 个命令行检测调用、1 个 setter 调用、1 个字段读和 1 个字段写。异步方法按实际编译的 `MoveNext` 定位。一并列出 31 个间接读点，它们调用 `NonInteractiveMode.get_IsActive`，原版此 getter 在 TestMode 直接返回 true，平常调用 `AutoSlayerCheck`。这 31 个单列为 `derived`，保持直接引用计数可比较。扫描覆盖该 DLL 方法体中的直接成员操作数、直接类型操作数和精确类型名字符串；外部程序集、动态拼接反射和间接调用链需要各自证明。

## 策略相关读点

[逐点判断](review.tsv) 记录已复核的具体分支。它按 token 和偏移关联原索引。下表涉及的现行补偿可从 fork 源查看，恢复执行的行为等价还需各自的探针或回归证据。

| 族 | 原版 TestMode 差异与当前单人 CLI 边界 |
| --- | --- |
| 真实选包和奖励选择 | `0600b2b2@IL_0063` 直接拿第一个包，`0600999e@IL_014d` 有 delegate 时交给 `testSelector`，否则对奖励逐项调用 `SelectLocalReward`，跳过正常本地面板。CLI 有同局 owner 时接管选包、挂起任务等待命令，奖励则绑定 `ShowNativeRewards`。选包 prefix 的无 owner 分支仍取第一包。另有 `060055ac@IL_0000` 跳过原生的两个选择器栈清理，CLI 绑定需保持独占并释放。 [选包](../../../../vendor/sts2-cli/src/Sts2Headless/Localization/RunSimulator.Localization.cs#L291) · [选择器与奖励](../../../../vendor/sts2-cli/src/Sts2Headless/AutoSpireSimulatorLifetime.cs) |
| 奖励内容与价格 | `06001d0d@IL_0000` 用 Anchor、Gremlin Horn、Mummified Hand 代替正常按稀有度生成的奖励。`06001d1d@IL_001c` 用 Flex、Weak、Vulnerable、Strength、Dexterity 五种固定药水替代正常生成。两者源已有窄 transpiler 将这一个 getter 的结果置为 false。`06005184@IL_0029` 跳过商店药水定价的 Shops RNG 0.95–1.05 浮动及取整，源有对应窄恢复。 [遗物奖励](../../../../vendor/sts2-cli/src/Sts2Headless/Headless/Compatibility/RelicRewards.cs) · [药水价格](../../../../vendor/sts2-cli/src/Sts2Headless/AutoSpireCompatibility.cs#L281) |
| 地图历史中的公开数据 | `06000c69@IL_0000` 跳过记录当时生命、生命上限和金钱，`06000e42@IL_0000` 跳过商店退出时记录仍有库存的角色及无色卡、遗物和药水为未买。训练保持原生 TestMode 行为，地图进度仍基于原生访问记录。 [标记与存取](../../cli-observation-fields.md#地图历史原生记录来源) |
| 幕池、初次进入和教程 | `060017d2@IL_0068` 影响已解锁、非默认且尚未发现幕的优先选择。当前 `standard_unlocked` 传 `UnlockState.all` 和 `false`，依赖 TestMode 把这些幕加入 seeded RNG 候选。默认 `legacy_default` 使用 `GetDefaultList`。另有 `ShouldApplyTutorialModifications`、`TryGetRoomTypeForTutorial` 及地图、奖励面板的初用判断，共享的只是测试模式旁路，分别影响地图生成、点击门或提示显示。`native_profile` 用档案候选逐幕选择，以原生发现顺序生成房间；已复核不同完成局数下首个问号的房型和随机消耗。首用面板及瞬时输入条件仍待核。[档案生成](../run-generation/profile-acts/README.md) · [首次问号](../run-generation/profile-discovery/README.md) [开局选幕](../../../../vendor/sts2-cli/src/Sts2Headless/RunSimulator.cs#L39) |
| 样本注入和角色专用 | `06005020@IL_0000` 还要求非空 `generateForTests` 才改变营火选项。ScrollBoxes 与 LargeCapsule 的三个原版替代分支都还要求角色为 `Deprived`，才改用铁甲的卡池或基础卡。Slither 和 Snecko 相关显式测试设置器也依赖另外调用。该组不能用全局开启一项推断正常样本已有替换。 [逐点判断](review.tsv) |
| 终局与战斗通知 | `0600b30b@IL_018e` 已调用 `LoseCombat`，随后跳过含 `OnEnded(false)`、Game Over UI、声音及多人处理的路径。CLI 在原生死亡任务成功后记录单人公开结局。除此之外，`06005736@IL_0000` 跳过推迟的 `CombatStateChanged`，检测到监听器还会抛错。`06004ed5@IL_0038` 跳过初始化网络战斗牌 ID 及牌堆变动订阅。单人公开终局的代接、客户端订阅和多人一致性是不同证据。 [死亡与结束观察](../../../../vendor/sts2-cli/src/Sts2Headless/AutoSpireRunReuse.cs) |
| 展示与过渡 | 如 `060055ef@IL_000c` 更新 boss 模型后跳过图标和地图刷新，`0600afc8@IL_0020` 用直接房间过渡代替原生地图面板的旅行调用，`0600c359@IL_008d` 跳过已拾取药水/遗物飞入库存的展示。Crystal Sphere 的格与物件、牌选择及某些公告/对话辅助构造器进入 TestMode 立即返回空，可用相同 IL 形状归因。载体消失后，仍要单独判断其中是否有可见牌面、图案、文本、选项或临时披露。 [逐站点清单](sites.tsv) |

## 可以合并的证据及待评估项

- 机械标记只合并相同的入口级控制流。226 个立即返回 null，29 个立即返回 void，1 个立即返回 true。它验证 getter、分支方向、返回形状和首个正常指令的位置。节点名、调用名或路径本身不决定策略价值。
- 逐点审阅的 144 条包含原表 50 条、[其他玩法](remaining-gameplay.tsv) 36 条、[怪物和 Power](combat-models.md) 33 条、[基础设施与配置](support.md) 25 条。与机械控制流重合的 4 条各算一次，396 个直接读取点都有归属。经 `NonInteractiveMode.IsActive` 的 [31 个间接调用](noninteractive.md) 也与原生清单逐项相符。能够解释某个原版展示入口直接返回空，仍须单独追它是否原本提供了决策事实。已查出批量变形的公开配对和 Rolling Boulder 多目标伤害顺序两个具体差异。
- 此处静态证明只覆盖指定原版二进制和被检验的源码补偿。未运行游戏或展开资源。新手档状态、剧情或动画的不平凡顺序、有无监听器的时序以及补丁版实际收益仍需要对应行为证据。

## 重算

用本机已有 Mono.Cecil 路径；默认目标是 .NET 9。实际验证也可用本机安装的 .NET 11，通过 `-p:AuditTarget=net11.0` 指定。

```sh
audit=specs/scene-action-schema-20261117/native-audit/test-mode
original=vendor/sts2-cli/lib/sts2.dll.original
scratch=$(mktemp -d)
dotnet build "$audit/TestModeSites.csproj" "-p:CecilDll=$CECIL_DLL" --artifacts-path "$scratch"
probe="$scratch/bin/TestModeSites/debug/TestModeSites.dll"
dotnet "$probe" "$original" > "$scratch/sites.tsv"
diff -u "$audit/sites.tsv" "$scratch/sites.tsv"
node "$audit/verify.mjs"
dotnet "$probe" "$original" --il 06000c69 06000e42 06001d1d 0600b2b2 0600999e
```

比较有任一方向差分时，应先确认文件身份，再复核新增、被删或改变的指令站点。探针在读取非固定 SHA-256 的程序集时终止，旧偏移不会沿用到其他原版版本。
