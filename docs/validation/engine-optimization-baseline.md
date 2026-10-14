# 引擎优化固定基线

> 历史验收记录：其中旧运行时已删除，产物仅留作历史证据，旧基准脚本已退役。当前入口及删除范围见[清理记录](replay-runtime-cleanup.md)。以下命令仅记录当时运行条件。

2026-10-13。固定集合为 40 条来源：28 条历史实际原生胜利、12 条失败或中断路径。
历史结果仅用于选例；本页结果全部来自当前 dirty 工作区的冻结副本，未运行正式训练。

## 固定输入与实现

- 清单：[regression-set.json](../../.scratch/engine-optimization/regression-set.json)。每条记录保留来源 ID、解压内容 SHA256、角色、选择理由、来源机制计数及历史停止点。清单 SHA256 为 `205207eb2d88ea1532a0a36f50e418282a83be97f148edf6bcf5879c2e0cec4f`。失败路径不移出集合。
- 来源原文副本位于 `.local/data/engine-optimization/sources/`；运行前逐条核对解压内容 SHA256。历史证据来自 `victories-post07-full/status.json`，其文件身份记在清单 provenance 中，不用它代替新基线。
- 角色分布为 IRONCLAD 10、SILENT 10、DEFECT 9、NECROBINDER 6、REGENT 5。28 条胜利按角色分别取 6、6、6、5、5 条，涵盖最长合法命令路径、最多来源事件、恢复、选牌、购物及中等长度对照。
- 整个来源集合包含 167 次 resume、3,666 次 pick、360 次 buy、357 次 event_proceed；这是来源覆盖，含废弃尝试，不等于实际已验证动作量。
- 40 条来源有 40 个独立种子、22 个玩家、62 个事件 ID；角色与机制分层避免把同一条长局变体当作主要覆盖。
- 完整 C#/Python 源码冻结于 `.local/data/engine-optimization/baseline-input/{engine,python/src}`。`freeze.json` 保存主仓库、子仓库 HEAD、porcelain dirty 状态、binary diff 与冻结文件 SHA256，包含未跟踪源码。副本重建成功：15 个已有警告，0 错误；工作区源码未改动。
- 实际 worker/audit 快照为 `.local/data/engine-optimization/baseline/snapshots/99a73567bfb21a05afd810bb96b1e251cb12a667e82df82aa7ce1b799c8a6bd7/`；其中 `snapshot.json` 对所有冻结运行文件逐条定址。完整副本支持基线 review，worker 快照支持旧包独立复播。
- 游戏固定 Steam build 24724944 / `v0.111.0+41cef1ea`，执行运行时为本地 arm64 .NET 9.0.20。游戏 DLL、有效构建输出和 Python/compiler/executor/policy 身份见 `baseline/run.json` 与 `baseline-environment.json`，不分发游戏 DLL。
- 主仓库 HEAD `d31ee9faa6b83de01cdb476ecf89f927c36369d7`、引擎 HEAD `d11eba1b7a7ef92b5c61f511a8880bac2439fc38` 均含 dirty 内容；有效 `lib/sts2.dll` SHA256 为 `6e142d54e4abc39298b7f5df292905c4ef4c261d6b51afbde90e61f447c05711`。282 个冻结源码/配置文件核验未变，构建产物以实际 worker 快照身份为准。
- 配置：[engine-optimization.yaml](../../configs/replays/engine-optimization.yaml)。固定 workers=3、search_limit=64、reload_limit=40、worker_timeout/time_budget=240s、单请求 timeout=30s、recovery=auto、reuse=false、diagnostics=failures。
- 冻结副本构建后开始首次来源编译；没有已有 IR 包缓存，未清理 OS 文件缓存。每个来源 worker、新包内置验证与 audit 均使用独立进程；无完整 trace。相同机器对照时保留预算、并发与缓存条件。

## 当前新基线结果

40 条全部完成编译及内置验证：27 条原生完整胜利、13 条已验证前缀、0 条无产物、0 条内置验证失败，覆盖 851 场已完成战斗。来源胜利标签仍为 40，不能用标签替代原生结果。

`3891613a483b75cd` 在历史报告中为胜利，但当前冻结实现停止于
`generated source card sequence is not aligned at use`（attempt=7、index/sequence=4153），仅发布已验证前缀。
这一差异发生在本轮优化前，不算作优化导致的回归，也不从清单删除。
其余失败路径保留具体停止点和原因；当前没有把来源 EOF、来源缺失或预算耗尽当作胜利。

首次批次墙钟 561.350s，其中 batch 报告墙钟 560.949s。
40 个来源 worker 累计 1,604.705s；编译累计 993.751s，内置独立验证累计 605.757s。
累计值是并发工作量，不能作为批次墙钟或宣称提速的分母。
首次批次父进程高水位 RSS 76,234,752 bytes，OS 报告子进程最大高水位 RSS 249,528,320 bytes；后者不是并发 RSS 总和。

额外独立 audit 为 40/40 passed、0 error；墙钟 215.610s，独立复播累计 613.508s、
隔离进程累计 624.141s。每包使用绑定版本的冻结 Python/引擎，并拒绝来源文件读取及编译/搜索模块导入。
原始逐来源结果为 `.local/data/engine-optimization/baseline/{status,regression}.json`，
阶段计时为 `baseline-run-timing.json`、`baseline-audit-timing.json`。

指令与动作计数见 `.local/data/engine-optimization/baseline-counts.json`：

| 口径 | 数量 |
| --- | ---: |
| 已发布 IR 总指令 | 38,578 |
| 独立复播成功的完整合法命令 / 外部显式 action 提交 | 36,205 |
| accepted / supervised 命令 | 32,419 |
| 非 supervised 命令 | 3,786 |
| 本轮新政策自动完整游戏动作 | 0 |
| capture / restore / checkpoint 指令 | 174 / 283 / 1,916 |
| 已完成战斗 | 851 |

非 supervised 包含恢复后废弃记录和非 canonical 操作，不能据此推算精确废弃命令数。
包 compilation 的 `discarded_attempts` 元数据为 0，不表示原生路径没有恢复/废弃尝试；
编译过程中未保留进 IR 的失败提交和搜索尝试不能从现有报告可靠重建。
保留编译累计耗时、search_attempts、停止点及已验证前缀，避免用漏计动作量宣称提速。
外部显式命令数是基线请求口径，其中含无选项流程确认；新自动推进下的策略外部决策须另列。

## 固定包重复测量

固定子集按原始选例规则取各角色第一条最长成功命令路径：
`47dd89c69061c173`、`eac0a9b9ef5496f5`、`e7bf60e773297572`、
`3bff2bb368d03067`、`228dae00568cacb1`。不是按本次运行结果重新筛选。
每轮 5 包、3 workers，每包全路径真实独立复播；15/15 passed，0 replay error。

| 轮次 | 批次墙钟（s） | 复播累计（s） | 隔离进程累计（s） |
| --- | ---: | ---: | ---: |
| 首次观察 | 45.662 | 115.110 | 116.761 |
| OS 缓存已热第 2 轮 | 46.301 | 115.525 | 117.212 |
| OS 缓存已热第 3 轮 | 45.928 | 113.276 | 114.948 |

三轮墙钟均值 45.964s，样本标准差 0.321s；第 2/3 轮均值 46.115s。
全部重复轮次都启动新 native 进程，不能视为同一进程的 JIT 稳态。
每轮原生路径工作量为 6,799 次完整合法命令，三轮共 20,397 次；没有减少路径或提前停止。
结果为 `.local/data/engine-optimization/baseline-repeat-timing.json`，
固定包及实际 argv 位于 `performance-subset.json`、`performance-commands.json`。

## 启动、健康终局与重新开局

固定 `6f7d841fbdf0bb23` 的无 restore 路径，单个 native 进程串行重复 3 轮。
移除私人回放启动旗标，使用原生正常开局与已验证的合法动作路径；每轮 590 次
完整命令成功响应、18 场已验证包战斗覆盖，动作前逐条核对 guard，最终为原生胜利/game_over。
此处只测最小健康终局路径与开局请求，不启动训练。

| 轮次 | 新进程 ready（s） | 首次 start_run（s） | 路径墙钟（s） | 请求往返累计（s） | Python guard/循环（s） |
| --- | ---: | ---: | ---: | ---: | ---: |
| 首次观察 | 0.124 | 1.284 | 5.947 | 3.911 | 2.036 |
| 第 2 轮新进程 | 0.051 | 0.985 | 5.975 | 3.957 | 2.018 |
| 第 3 轮新进程 | 0.052 | 1.000 | 6.006 | 3.992 | 2.014 |

路径墙钟均值 5.976s、样本标准差 0.030s；请求往返均值 3.953s，Python guard/循环均值 2.023s。
新进程 ready 均值 0.075s、样本标准差 0.042s；首次 start_run 均值 1.090s、样本标准差 0.169s。

**当前健康终局后复用失败：** 3/3 次第二次 start_run 被拒绝为
`StartRun failed: InvalidOperationException: State is already set.`。
拒绝请求耗时分别 0.019/0.013/0.013s，这是失败响应延迟，不能当作成功重新开局耗时。
成功重新开局/同进程稳态计时为缺失（JSON null），不填写推测值。
本轮 01 记录此真实基线，04 负责进程复用修改及成功行为对照。

记录位于 `.local/data/engine-optimization/baseline-protocol-timing.json`。
工具对失败仍保存已完成的启动、合法路径及终局证据，返回 1；当前基线的非零返回值是
健康终局后重启失败的证据，不是 40 集包复播失败。候选成功时必须返回 0 并通过初始 guard 核对。

## 复现与比较方法

从项目根运行，使用项目现有 uv 环境。基线必须通过冻结 PYTHONPATH 使用旧实现；
后续候选运行使用对应候选 Python 与构建后的引擎、独立输出目录。
工具仅调用现有 batch/audit/IR 回放入口：`engine_optimization_benchmark.py`（已退役）。

```sh
export PYTHONPATH="$PWD/.local/data/engine-optimization/baseline-input/python/src"
UV_CACHE_DIR=.local/cache/uv uv run --project . python scripts/maintenance/engine_optimization_benchmark.py run \
  --engine .local/data/engine-optimization/baseline-input/engine \
  --run .local/data/engine-optimization/repeated-fresh-baseline \
  --output .local/data/engine-optimization/repeated-fresh-baseline-timing.json
UV_CACHE_DIR=.local/cache/uv uv run --project . python scripts/maintenance/engine_optimization_benchmark.py audit \
  --engine .local/data/engine-optimization/baseline-input/engine \
  --run .local/data/engine-optimization/repeated-fresh-baseline \
  --output .local/data/engine-optimization/repeated-fresh-baseline-audit-timing.json
```

首次实际命令使用 `.venv/bin/python`（即 uv 管理的项目 Python），输出目录为 `baseline`。
新输出目录必须为空；`reuse=false` 防止把缓存命中当作编译性能。
已有包重复测量使用 `repeat --run baseline --package <固定包> ... --repeats 3`，
每轮固定并发，每次实际独立复播，逐次验证结果并报告轮次墙钟、均值和样本标准差。
`protocol --engine <冻结引擎> --package <无 restore 的健康终局包> --repeats 3`
执行确定 IR 的合法动作到健康 game_over，再在同一非回放进程重新开局并核对初始合法动作 guard。
它不读取来源、不搜索、不调用策略训练，也不允许回放恢复会话复用。

已测固定子集的简化命令（实际绝对 argv 另有记录）：

```sh
UV_CACHE_DIR=.local/cache/uv uv run --project . python scripts/maintenance/engine_optimization_benchmark.py repeat \
  --engine .local/data/engine-optimization/baseline-input/engine \
  --package .local/data/engine-optimization/baseline/packages/47dd89c69061c173/*.json \
  --package .local/data/engine-optimization/baseline/packages/eac0a9b9ef5496f5/*.json \
  --package .local/data/engine-optimization/baseline/packages/e7bf60e773297572/*.json \
  --package .local/data/engine-optimization/baseline/packages/3bff2bb368d03067/*.json \
  --package .local/data/engine-optimization/baseline/packages/228dae00568cacb1/*.json \
  --repeats 3 --output .local/data/engine-optimization/baseline-repeat-timing.json
UV_CACHE_DIR=.local/cache/uv uv run --project . python scripts/maintenance/engine_optimization_benchmark.py protocol \
  --engine .local/data/engine-optimization/baseline-input/engine \
  --package .local/data/engine-optimization/baseline/packages/6f7d841fbdf0bb23/*.json \
  --repeats 3 --output .local/data/engine-optimization/baseline-protocol-timing.json
```

冻结源码构建、自检和静态检查实际通过：
`dotnet build .../Sts2Headless.csproj --no-restore`（隔离 DOTNET_CLI_HOME/NUGET_PACKAGES）；
固定输入 preflight=40；CLI `--help`；项目 Ruff check/format；
`MYPYPATH=src uv run --project . mypy --strict --follow-imports=silent scripts/maintenance/engine_optimization_benchmark.py`。
类型检查只报告该新增脚本，未把存量依赖静默检查当作全项目严格检查。
最终 396 个 worker 运行文件 SHA256 全部与 snapshot.json 一致。

## 可观测范围与限制

- 首次新进程 ready 握手、第一次 start_run、健康终局后 start_run 可单独计时。这里的“冷启动”指新 native 进程及其 JIT 状态，并非经过清空 OS 文件缓存的磁盘冷启动。
- 协议 sidecar 将一次请求往返的累计耗时与 Python guard/循环成本分开。请求往返包含原生推进/等待、原生快照构建/序列化、管道传输及 Python 解析/验证；没有足够现成计时将这些环节可靠拆分，因此不填推测值。
- batch 的编译、内置验证和 audit 分开测量；startup/path sidecar 包含逐动作 guard 开销，不能直接把其路径耗时当作纯引擎耗时。
- IR action 是一次完整合法命令提交，play_card、select_cards 各计一次；动作 token 不另计。仅在原生复播成功后统计成功响应数。恢复前废弃路径、编译搜索尝试与保留的可监督动作分别记录，不能用总 actions 代替训练样本数。
- 基线尚无本轮新的自动推进策略；相应自动完整游戏动作计为 0。已有游戏内部自动结算不按外部命令另计。
- 完整 40 集只跑一次新编译与独立 audit，重复测量使用固定有效包子集；没有由此推算全量 399 条结果，也没有声称性能收益。未来候选须用相同路径、结果及覆盖做对照。
- RSS 是必要的低侵入进程高水位指标，不是逐阶段内存或并发峰值。未采集完整 trace。
