# 原版与旧 headless DLL 的托管方法体差异

固定 Steam build 24724944 的原版与旧 CLI 加载的 `vendor/sts2-cli/lib/sts2.dll` 各声明 51,602 个方法。两侧各有 50,816 个托管方法体，其中 50,815 个的规范化 IL 相同，只有一处方法体变化。没有新增、移除或改变是否具有托管方法体的方法。输入 SHA-256 和完整变化清单见 [changes.tsv](changes.tsv)。加载路径见[项目启动命令](../../../../docs/engine.md)，补丁 DLL 的哈希与[既有运行证据](../../../../reports/rebuild-evidence.md#L7)一致。

| 变化方法 | 原版与补丁行为 |
| --- | --- |
| `CombatManager.WaitUntilQueueIsEmptyOrWaitingOnNonPlayerDrivenAction(CombatTurnState)` | 原版在当前执行玩家驱动动作时注册 `AfterActionExecuted`，等待队列下一动作不再由玩家驱动或队列为空，并在取消或结束时解除监听。补丁把入口从 17 条规范化指令改为 `call Task.get_CompletedTask` 和 `ret`，直接完成等待。原有生成的异步状态机体仍在，两侧相同。 |

这是实际游戏回合调度差异。原版 `CombatManager` 在第一阶段玩家回合结束结算前 await 此入口。调用仍在，但磁盘补丁令该等待立即完成。变化与 [`setup.sh` 的队列等待补丁](../../../../vendor/sts2-cli/setup.sh) 一致。没有检测到 `Hook`、牌、遗物或怪物规则方法体的更改。新 `get_CompletedTask` 引用的签名 scope 是 `System.Private.CoreLib` 10.0.0.0，本次没有另测符号绑定。

单独复核旧 `setup.sh` 的 YieldAwaiter 规则。它从模块顶层类型精确下钻两次 `NestedTypes`，只接受名称包含 `YieldAwaiter` 或等于 `<>c`、且具有 `get_IsCompleted` 方法体的第二层嵌套类型。固定原版输入命中 **0** 个方法，因此没有发生这类写入。

## 复查

在仓库根构建 [AssemblyDiff.csproj](AssemblyDiff.csproj)，用现有 Mono.Cecil 0.11.6 和 .NET 9。可将产物放入临时目录。

```sh
base=specs/scene-action-schema-20261117/native-audit/assembly-diff
scratch=$(mktemp -d)
dotnet build "$base/AssemblyDiff.csproj" -o "$scratch/bin" \
  -p:BaseIntermediateOutputPath="$scratch/obj/" \
  -p:CecilDll=/path/to/Mono.Cecil.dll
.local/runtime/dotnet/dotnet "$scratch/bin/AssemblyDiff.dll" \
  vendor/sts2-cli/lib/sts2.dll.original vendor/sts2-cli/lib/sts2.dll |
  cmp "$base/changes.tsv" -
.local/runtime/dotnet/dotnet "$scratch/bin/AssemblyDiff.dll" \
  --setup-yield-matches vendor/sts2-cli/lib/sts2.dll.original
```

[比较器](Program.cs) 扫描所有模块和嵌套类型。方法配对使用模块、类型和完整方法签名，包括调用约定、泛型参数数量、参数和返回类型。比较操作码、常量、带作用域与泛型实例的引用签名、分支目标、局部类型、`InitLocals` 与有序异常处理条目。分支与异常处理边界转换为去除 `nop` 后的位置。长短等价操作码合并。token、IL 字节偏移、布局和 `MaxStack` 不参与比较。

结论限于此两份本地 DLL 的磁盘托管 IL。工具没有穷举自定义特性、P/Invoke 声明、资源、方法以外的元数据、文件布局或外部依赖。运行时 Harmony、Godot stub、headless 调度及其与游戏效果的组合需要单独证据。本次未启动游戏或解包 PCK。
