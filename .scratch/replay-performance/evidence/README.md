# 重放器性能探索证据

2026-10-16。数据用于优化方案和正式基准选例，不替代被冻结的回放会话复用验收。单原生进程，`DOTNET_PROCESSOR_COUNT=1`，游戏 build 和 .NET 运行时沿用项目配置；未运行新的 40 条或 399 条全量。

## 数据范围

- `exploratory-timings.jsonl`：相邻状态缓存的两轮局部对照、正常构建及限制为 8 次额外尝试的困难构建。计时包含嵌套项目，不能把各项全部相加。`canonical_state` 是 `observe` 的子项。
- `wire-volume.jsonl`：同一 858 命令路径的协议字节及少量帧大小抽样。index 是 stdout 行位置，不是游戏动作编号。
- `warm-full-paths.jsonl`：两轮 fresh/reuse，每组两条相同完整胜利路径，共八局。使用普通 action 和既有健康终局复用；去掉回放检查点、私有证据和空 locked_epochs，保持全解锁配置。比较每一帧规范化公开状态，未比较回放完成回执或隐藏存档，不能当成回放检查点复用验收。
- `.local/diagnostics/commit-cleanup/replay-performance/session-probe/capture-failures.jsonl`：用当前构建器、search_limit=0 捕获两个来源的首个真实 BindingError。`*-actual-failure.json` 保存该尝试实际执行的全部命令，不是发布包中最佳前缀。
- `.local/diagnostics/commit-cleanup/replay-performance/session-probe/actual-failure-results.jsonl`：以只读反射诊断重走上述命令，检查原生任务和两种现有生命周期检查的结果。历史字段名 `end_of_prefix` 在这组数据中指输入命令尾部，即捕获的实际失败位置；不能把早先发布前缀的尾部当作这个位置。
- `summary.json`：汇总及探索完成后的有效文件 SHA。源码没有在这些计时运行前冻结，不能据事后 SHA 宣称存在完整的测量时源码快照。

热局观察到的开局和路径收益包含 JIT、静态模型初始化、Harmony 及其他缓存，不单独归因于 JIT。第一轮 fresh 的首次 launch 较慢，报告保留原值，不把两轮均值当成统计显著性。

## 复现入口

三份一次性计时脚本因包含固定本机路径已移至 `.local/diagnostics/commit-cleanup/replay-performance/`，未纳入版本控制。

只读原生诊断源码和项目文件保存在 `.local/diagnostics/commit-cleanup/replay-performance/session-probe/`，其中包含本机绝对路径与本地 DLL 引用，未纳入版本控制。实际使用 Homebrew .NET SDK 10.0.401 编译 net9.0，执行使用项目 .NET 9 运行时；引用现有有效引擎 DLL，没有改动生产 C#。本地编译配置指定 `RuntimeFrameworkVersion=9.0.20`、`NetCoreTargetingPackVersion=9.0.20`、`UseAppHost=false`，并使用项目 `.local/runtime/nuget` 缓存。`DOTNET_CLI_HOME` 指向临时目录，避免修改用户 SDK 配置。

诊断在独立 harness 中直接调用 RunSimulator 重走命令，不经过 Program 的全部协议回执及动作 bookkeeping，不替代原生协议验收。诊断仅查询 task 状态和现有检查方法，不释放选择器、不清空任务、不执行会话 reset。两条普通奖励视图通过现有允许 legacy reward view 的检查，但 native turn loop 仍等待；这证明值得设计新会话结束流程，不证明该流程已经实现。普通奖励等待与真实选牌等待应分别测试。
