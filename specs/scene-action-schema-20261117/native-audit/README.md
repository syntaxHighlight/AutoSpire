# Steam build 24724944 的原生来源索引

原版单人常规局，public-beta `v0.111.0+41cef1ea`，arm64。Steam 的 `sts2.dll` 与 fork 保留的 `lib/sts2.dll.original` SHA-256 均为 `9cb4f1ad8c9f284aa8fec3122ffd6d780bbf543d875c817abdd12ff63fbf12b4`。迁移前使用的补丁 DLL 为 `6e142d54e4abc39298b7f5df292905c4ef4c261d6b51afbde90e61f447c05711`。`sts2_v0111_reference_pack` v1.0.0 的 30 项校验和已核对，包内参考程序集身份与本机原版有差异。生成清单时分别读取两者。

## 可复验的集合

- 原版程序集注册 709 个 Godot 脚本，逐类型脚本路径可独立复核。计入节点命名空间中的辅助类型后，界面候选共 757 项。实际顶栏控件分布在两种大小写的命名空间中。[界面候选的来源和差集](rule-ledger/RULES.md#从原版注册补足界面类型)
- [程序集与资源差集](comparison.json) 记录按模型类别、Hook 名称、选择器调用者和场景脚本求出的双向差。`patchedMatchesMetadata` 的比较范围仅为本工具读取的元数据。1,660 个注册 ID 与项目 catalog 完全相同。原版 148 个公共静态 Hook 中有 67 个未列于参考清单。按方法名检出的 800 条模型 override 还需要按签名及实际触发条件核实。
- [幕和遭遇差集](native-pool-comparison.json) 核对四幕与显式共享池、六个事件战斗入口和终章。得到 58 个事件、8 个古神、88 个遭遇。该结果适用于已列出的生成入口。抽中条件、连续效果、玩家能知道什么仍需查实际调用。
- PCK 目录 12,450 项，1,037 个场景，目录摘要 `5f3b15c4d01f6574ee4c450053ab29b3f4632f3868b214f321b7fe77dd7bfafe`。首批定点读取 26 个场景、92 份中英文文本，46 对源文件在两个语言目录均逐字节匹配 fork。首批 47 个不同 C# 脚本在原版程序集均有对应完整资源路径。计入已保存的两批实例依赖后，88 个场景的 195 条 C# 声明和 255 个节点绑定共涉及 125 个不同的已注册 URI。另有一份 GDScript。[各批次结果和缓存复验](scene-closure/README.md)

## 重建

1. 用 .NET SDK 构建本目录的 `model-index/NativeIndex.csproj`，传入 `-p:CecilDll=/本机路径/Mono.Cecil.dll`（0.11.6）。用 .NET 9 运行生成的 `NativeIndex.dll <游戏程序集>`，原版和补丁版的 stdout 分别保存到工作目录的 `native.json` 和 `patched.json`。此步骤只读 IL 元数据。
2. 复用固定 PCK 的 `pck.json`。需要重建时运行 `node pck.mjs <游戏的PCK> <fork根>`，stdout 写入同一工作目录的 `pck.json`。
3. `node compare.mjs <工作目录> <参考包的reference目录> <项目的data/catalog-24724944.json>` 输出 `comparison.json`。先核对本地场景所用 C# 脚本的完整注册 URI，再将首批场景对应的原生类短名与外部参考包给出的类短名比较。`nativeOnly` 与 `referenceOnly` 标明差值方向。
4. 同样构建 `pool-roots/NativePoolRoots.csproj`，运行 `NativePoolRoots.dll <原版DLL>` 得 `native-pool-roots.json`。该工具从原版 `ModelDb.ActsByIndex`、所有 `Encounter<T>` 及事件战斗调用枚举入口。随后 `node pool-roots/compare-pool-roots.mjs <native-pool-roots.json> <参考包的content_census.json>` 得幕与事件求差结果。原生分母可以单独重建。
5. 构建 `extras/NativeExtra.csproj`，运行 `NativeExtra.dll <原版DLL> <comparison.json>`。按方法及 IL offset 可复查余下 67 个 Hook 的 102 个直接调用位置，和额外 47 个 Mock 的 70 条具体类型引用。MockPotionPool 是广义目录成员，但其药水的 Rarity.None 不会进入常规随机发药与图鉴药水页。六个额外引用来源与原版调用者见[附加索引](extra-index.json)。

从 148 个 Hook 的原生虚调用、异步状态机、私有辅助方法及虚槽追到 949 个候选 override。只按同名可得 800 个，遗漏范围包括经 ModifyDamageInternal 调度的 38 项。26 个实际读取的场景内定位了 115 个节点脚本绑定和 79 个实例绑定。原生规则总账列出各集合的成员、来源及审核状态。[规则、最新计数与求差命令](rule-ledger/RULES.md) · [成员表](rule-ledger/members.tsv)

新 build 的比较需重新确认提取条件和生成器的实际入口。注册集合相等仅支持该集合的计数。玩家公开性与动作后继按[分层覆盖](../coverage.md)逐条裁定。

从上述 79 个实例绑定继续递归读取了 52 个子场景，共 204,498 字节。与根场景合计 78 个，另有 959 个场景正文未经本次读取。商店查阅、牌堆、图鉴等运行时打开窗口也需要沿方法调用追查。该批 354 项资源与节点身份另表保存。[静态场景依赖和运行时入口](scene-closure/README.md)

选择器专项把 210 个引用按完整调用签名和 IL 偏移与原表逐项对照，并读取 122 个外部选取调用的实际参数。证据涵盖必选与可跳过、可取消、零候选直接完成、选择后作用和返回次序。Claws 的变形预览以及可以影响最后一个手牌空位的多选网格都能定位到各自的调用者。[选择器、参数与原生后继](selectors/README.md)

按具体调用点复查时，给 `NativeIndex.dll <原版DLL>` 追加 `类型.方法` 参数即可改为输出调用方 TSV。例如传 `CardCmd.Preview CardCmd.PreviewCardPileAdd CardCmd.PreviewInternal GameAction.Cancel ActionQueueSet.CancelNonExecutingActionsForPlayer`。同一原版的前三个预览入口分别有 13、70、4 条直接调用；`GameAction.Cancel` 有 12 条，最后一项无直接调用。实际是否向玩家显示仍取决于方法体、游戏阶段、所有者和遮蔽条件。[规则和反例](../../../issues/schema-011.md)

## 从成员追到决策

- [幕、事件与遭遇](run-generation/README.md) 给出生成时的许可、进房及后继，含 88 个遭遇入口及当前幕古神图标的公开条件。
- [单人动作许可](action-permissions/README.md) 逐一对应手动出牌的 veto、卡牌自身许可、费用和原生执行重验。
- [队列成员](rule-ledger/RULES.md#玩家请求和原生动作队列) 与 [非战斗药水窗口](potion-windows.md) 对照队首等待和房间任务等待两条路径。前者的动作不能越过正在等待的玩家选择，后者允许真正改变本次后继。

从另一端也可审核 fork 的作用范围。先逐方法比较[磁盘程序集](assembly-diff/README.md)，再列出实际安装的[运行时补丁](runtime-patches/README.md)，最后核对[原版 TestMode 分支](test-mode/README.md)。相同的方法体可能因为运行模式或调用方输入而执行不同分支。原版被抑制的 TalkCmd 即有 17 个直接调用，其中部分台词可能提供选项出现前的线索。[对白调用与可见条件](talk-disclosures/README.md)
