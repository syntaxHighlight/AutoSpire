# 2026-10-16 实施基线

源码修改前冻结在 `.local/data/replay/process-reuse-baseline-2026-10-16`。
`identity.json` 记录冻结清单摘要、初始 HEAD、固定 40/24 来源和原始预算。
本地快照包含 dirty 主仓库、dirty 子仓库、有效 DLL、游戏依赖、.NET、来源压缩文件、历史包及困难集逐来源 job.json（含各自排序历史）。
历史包仅用作固定指令输入，未把读取历史包计作构建性能。

`normal-serial-measurements.jsonl` 是 858 动作胜利路径的三轮交错计量开/关对照。
六次独立复播摘要均为 `edc34de83ca6caded144d0b4a9f254ce9a6e1a396edda1371d1e3b918d678356`。
未计量墙钟为 8.665、8.426、8.432 秒；计量墙钟为 8.484、8.411、8.339 秒。
差异处于本次噪声范围，不能声称计量具有负开销。
每次计量捕获 278,383,635 字节、1,716 次规范化调用。

`restore-measurements.jsonl` 对含 5 次恢复、985 动作的路径做同样六次独立复播。
每条记录保留命令数、完成战斗数、终局及摘要；request 时间包含传输和 JSON 解析，observe 包含 canonical_state，不可相加。
ready 包含进程创建与握手，start_run 单列；fresh 基线没有后续热开局或会话交接，process_close 是进程结束耗时。
每次独立调用墙钟就是单 worker 累计耗时；不将其称为 3-worker 批次墙钟。

`capture-failures.jsonl` 重新捕获两个困难来源首个 BindingError，使用 search_limit=0 隔离首次尝试；这不是完整预算的性能对照。
对应 `*-actual-failure.json` 保存实际失败命令，`native-boundaries.jsonl` 重新运行只读原生诊断。
两者均仅有普通奖励视图，没有 native action、selector task 或真实 Offer，但 turn-loop 尚未完成。
第一条来源的选牌中间状态有真实 native action 与 selector task，即使 dispatcher 空闲也不能复用。
基线回放会话复用命中为零，原因是既有协议禁止第二会话；这些诊断不证明清理或复用已经安全。

复现计量：设置 `PYTHONPATH=src`、`AUTOSPIRE_DOTNET=$PWD/.local/runtime/dotnet/dotnet`、`DOTNET_PROCESSOR_COUNT=1`，运行
`scripts/maintenance/benchmark_replay_sessions.py <冻结包> --engine vendor/sts2-cli`。
不同测量必须串行，单路径仅运行一个原生进程。后续变体使用同一入口、同一输入及期望摘要。
初次 normal-measurements.jsonl 曾与失败捕获有运行重叠，已排除，正式数据仅使用文件名含 serial 的重新测量。

初始全量 mypy 为 229 errors in 20 files，后续类型检查与此基线比较。
